"""Train-gradient-only first-step calibration and actual update checks; no model/data reads."""
import hashlib
import math
import time
import torch

ARMS={'sgd_matched':'sgd','adam_small':'adamw'}
REFERENCE_LR=1e-6


def require(ok,message):
    if not ok:raise ValueError(message)


def tensor_sha(tensor):
    t=tensor.detach().cpu().contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def unwrap(optimizer):
    return getattr(optimizer,'optimizer',optimizer)


def unwrap_scheduler(scheduler):
    """Mutate the real LambdaLR, never shadow AcceleratedScheduler attributes."""
    if hasattr(scheduler,'scheduler'):scheduler=scheduler.scheduler
    require(isinstance(scheduler,torch.optim.lr_scheduler.LambdaLR),'Expected actual LambdaLR or one AcceleratedScheduler wrapper')
    return scheduler


def validate_layout(optimizer,named,arm):
    optimizer=unwrap(optimizer);named=list(named)
    require(arm in ARMS and len({n for n,p in named})==len(named)>0,'Invalid arm or duplicate/empty names')
    lookup={id(p):n for n,p in named}
    require(len(lookup)==len(named),'Duplicate parameters')
    groups=optimizer.param_groups
    require(len(groups)==2 and len(groups[0]['params'])==len(named) and not groups[1]['params'],'Expected learned group plus empty decay group')
    ids=[id(p) for g in groups for p in g['params']]
    require(len(ids)==len(set(ids)) and set(ids)==set(lookup),'Optimizer parameter coverage differs')
    require(all(p.dtype==torch.float32 and p.requires_grad for n,p in named),'Only FP32 trainable parameters allowed')
    for group in groups:
        require(group['weight_decay']==0 and not group.get('maximize',False) and not group.get('differentiable',False),'Wrong decay/maximize/differentiable contract')
        if arm=='sgd_matched':
            require(isinstance(optimizer,torch.optim.SGD) and group['momentum']==group['dampening']==0
                    and group['nesterov'] is False and group['foreach'] is False and not group.get('fused',False),'Pure single-tensor SGD required')
        else:
            require(isinstance(optimizer,torch.optim.AdamW) and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
                    and not any(group.get(k,False) for k in ('amsgrad','capturable','fused')),'Fresh unfused AdamW recipe differs')
    return optimizer,named,[[lookup[id(p)] for p in group['params']] for group in groups]


def fresh_optimizer(parent_optimizer,named,arm):
    parent,named,groups=validate_layout(parent_optimizer,named,'adam_small')
    require(not parent.state and all(g['lr']==REFERENCE_LR for g in parent.param_groups),'Expected fresh AdamW1e-6 allocation')
    if arm=='adam_small':return parent
    require(arm=='sgd_matched','Unknown optimizer arm')
    optimizer=torch.optim.SGD([{'params':list(g['params'])} for g in parent.param_groups],lr=REFERENCE_LR,
                              momentum=0.,dampening=0.,weight_decay=0.,nesterov=False,maximize=False,
                              foreach=False,differentiable=False,fused=False)
    validate_layout(optimizer,named,arm)
    require(not optimizer.state,'SGD must begin empty')
    return optimizer


def optimizer_receipt(optimizer,named,arm,step,full=False):
    optimizer,named,groups=validate_layout(optimizer,named,arm)
    require(type(step) is int and 0<=step<=64,'Invalid completed update count')
    record={'optimizer':ARMS[arm],'completed_steps':step,'named_tensors':len(named),'parameter_elements':sum(p.numel() for _,p in named),
            'parameter_groups':groups,'learning_rates':[float(g['lr']) for g in optimizer.param_groups],
            'state_entries':len(optimizer.state),'state_inherited':False}
    if arm=='sgd_matched':
        require(not optimizer.state,'Momentum-free SGD state must remain empty')
        record.update(state_empty=True,momentum=0.,dampening=0.,weight_decay=0.,foreach=False)
    elif step==0:
        require(not optimizer.state,'Adam initial state must be empty')
        record['state_empty']=True
    else:
        require(set(optimizer.state)=={p for _,p in named},'Adam named state coverage differs')
        counts={};states=[]
        for name,p in named:
            state=optimizer.state[p];counter=state.get('step')
            require(set(state)=={'step','exp_avg','exp_avg_sq'} and isinstance(counter,torch.Tensor)
                    and counter.dtype==torch.float32 and counter.ndim==0
                    and (counter.device.type=='cpu' or counter.device==p.device) and float(counter)==step,'Adam step fields/device/value differ')
            require(all(state[k].shape==p.shape and state[k].dtype==torch.float32 and state[k].device==p.device for k in ('exp_avg','exp_avg_sq')),'Adam moment shape/dtype/device differs')
            require(all(bool(torch.isfinite(state[k]).all()) for k in ('exp_avg','exp_avg_sq')) and bool((state['exp_avg_sq']>=0).all()),'Nonfinite or negative Adam state')
            key=str(counter.device);counts[key]=counts.get(key,0)+1
            if full:states.append({'name':name,'shape':list(p.shape),'step':step,**{k+'_sha256':tensor_sha(state[k]) for k in ('step','exp_avg','exp_avg_sq')}})
        record.update(adam_step=step,adam_step_device_counts=counts)
        if full:record['states']=states
    return record


def save_first_inputs(named,path):
    from safetensors.torch import save_file
    values={}
    for name,p in named:
        require(p.grad is not None and p.grad.dtype==torch.float32 and p.grad.shape==p.shape,'All clipped FP32 gradients required')
        values['before::'+name]=p.detach().cpu().contiguous().clone()
        values['gradient::'+name]=p.grad.detach().cpu().contiguous().clone()
    save_file(values,str(path))
    return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tensors':len(values),'named_parameters':[n for n,p in named],
            'meaning':'Actual first pre-optimizer parameter values and clipped training gradients; no model forward, label or optimizer-state load.'}


def calibrate_from_cpu(values,gradients):
    """One genuine fresh AdamW step on isolated FP32 CPU tensors; no RNG calls."""
    started=time.perf_counter()
    require(len(values)==len(gradients)>0,'Empty calibration')
    require(all(v.device.type==g.device.type=='cpu' and v.dtype==g.dtype==torch.float32 and v.shape==g.shape
                and bool(torch.isfinite(v).all()) and bool(torch.isfinite(g).all()) for v,g in zip(values,gradients)),'Calibration requires finite FP32 CPU clones')
    g2=sum(float(g.double().square().sum()) for g in gradients)
    require(math.isfinite(g2) and g2>0,'Zero or nonfinite first gradient; no fallback learning rate')
    params=[torch.nn.Parameter(v.detach().clone()) for v in values]
    optimizer=torch.optim.AdamW(params,lr=REFERENCE_LR,betas=(.9,.999),eps=1e-8,weight_decay=0.,
                               amsgrad=False,maximize=False,foreach=False,capturable=False,differentiable=False,fused=False)
    require(not optimizer.state,'Counterfactual Adam must start empty')
    for p,g in zip(params,gradients):p.grad=g.detach().clone()
    optimizer.step()
    delta2=sum(float((p.detach().double()-v.double()).square().sum()) for p,v in zip(params,values))
    delta_norm=math.sqrt(delta2);grad_norm=math.sqrt(g2)
    require(math.isfinite(delta_norm) and delta_norm>0,'Zero/nonfinite rounded Adam displacement; no fallback')
    eta=delta_norm/grad_norm;require(math.isfinite(eta) and eta>0,'Invalid calibrated rate')
    require(all(float(s['step'])==1 for s in optimizer.state.values()),'CPU clone must execute one step')
    return {'calibrated_initial_lr':eta,'reference_lr':REFERENCE_LR,'gradient_l2':grad_norm,
            'reference_actual_delta_l2':delta_norm,'reference_after_sha256':[tensor_sha(p) for p in params],
            'reference_steps':1,'reference_optimizer':'torch.optim.AdamW CPU FP32 foreachFalse fusedFalse',
            'reference_betas':[.9,.999],'reference_eps':1e-8,'reference_weight_decay':0.,
            'calibration_cpu_seconds':time.perf_counter()-started,'calibration_is_live_training':False,
            'formula':'actual rounded fresh-AdamW1e-6 parameter displacement L2 / actual clipped-gradient L2'}


def set_calibrated_lr(optimizer,scheduler,eta):
    optimizer=unwrap(optimizer)
    scheduler=unwrap_scheduler(scheduler)
    require(scheduler.last_epoch==0 and all(x==REFERENCE_LR for x in scheduler.base_lrs)
            and all(g['lr']==REFERENCE_LR for g in optimizer.param_groups),'Calibration requires untouched step0 scheduler')
    require(math.isfinite(eta) and eta>0,'Invalid initial eta')
    for group in optimizer.param_groups:group['lr']=group['initial_lr']=eta
    scheduler.base_lrs=[eta]*len(optimizer.param_groups)
    scheduler._last_lr=[eta]*len(optimizer.param_groups)


class UpdateMonitor:
    """Runtime per-update SGD equality; only first vectors are saved for independent replay."""
    def __init__(self,arm):
        require(arm in ARMS,'Unknown arm');self.arm=arm;self.initial_lr=None;self.pending=None;self.initial=None
        self.calibration=None;self.completed=0

    def before(self,optimizer,scheduler,named,step,output):
        require(self.pending is None and step==self.completed,'Unexpected optimizer callback sequence')
        scheduler=unwrap_scheduler(scheduler)
        raw,named,_=validate_layout(optimizer,named,self.arm)
        optimizer_receipt(raw,named,self.arm,step)
        require(scheduler.last_epoch==step and len(named)>0,'Fresh scheduler step differs')
        require(all(p.grad is not None and p.grad.dtype==torch.float32 and bool(torch.isfinite(p.grad).all()) for _,p in named),'Missing/nonfinite FP32 gradient')
        receipt=None
        if step==0:
            require(self.initial_lr is None and self.initial is None,'Calibration/first capture may occur only once')
            first=save_first_inputs(named,output/'first_step_inputs.safetensors')
            if self.arm=='sgd_matched':
                values=[p.detach().cpu().clone() for _,p in named];grads=[p.grad.detach().cpu().clone() for _,p in named]
                self.calibration=calibrate_from_cpu(values,grads)
                self.initial_lr=self.calibration['calibrated_initial_lr']
                set_calibrated_lr(raw,scheduler,self.initial_lr)
            else:self.initial_lr=REFERENCE_LR
            self.initial=[p.detach().clone() for _,p in named]
            receipt={'arm':self.arm,'optimizer_step_before_update':0,'first_step_inputs':first,
                     'initial_lr':self.initial_lr,'calibration':self.calibration,'scheduler_state_dict_after_calibration':scheduler.state_dict(),
                     'optimizer_state_inherited':False,'extra_model_forwards':0,'extra_native_generations':0}
        rate=self.initial_lr*(1-step/64)
        require(all(math.isclose(g['lr'],rate,rel_tol=1e-14,abs_tol=0.) for g in raw.param_groups),'Live rate differs from fixed-initial linear64')
        before=[p.detach().clone() for _,p in named]
        expected=[torch.add(p.detach(),p.grad.detach(),alpha=-rate) for _,p in named] if self.arm=='sgd_matched' else None
        grad_norm=float(torch.stack([p.grad.detach().double().square().sum() for _,p in named]).sum().sqrt())
        self.pending={'step':step,'names':[n for n,p in named],'before':before,'expected':expected,'gradient_l2':grad_norm,'lr':rate}
        return receipt

    def after(self,optimizer,scheduler,named,completed):
        item=self.pending;require(item is not None and item['step']+1==completed==self.completed+1,'Missing pre-step or duplicate update')
        scheduler=unwrap_scheduler(scheduler)
        named=list(named);require(item['names']==[n for n,p in named],'Parameter order changed')
        raw=unwrap(optimizer);receipt=optimizer_receipt(raw,named,self.arm,completed)
        require(scheduler.last_epoch==completed and all(math.isclose(g['lr'],self.initial_lr*(1-completed/64),rel_tol=1e-14,abs_tol=0.) for g in raw.param_groups),'Post-update scheduler differs')
        parameters=[p.detach() for _,p in named]
        require(all(bool(torch.isfinite(p).all()) for p in parameters),'Nonfinite updated parameters')
        delta=torch.stack([(p.double()-b.double()).square().sum() for p,b in zip(parameters,item['before'])]).sum().sqrt()
        drift=torch.stack([(p.double()-b.double()).square().sum() for p,b in zip(parameters,self.initial)]).sum().sqrt()
        changed=[int(x) for x in torch.stack([(p!=b).sum() for p,b in zip(parameters,item['before'])]).cpu().tolist()]
        error=None
        if self.arm=='sgd_matched':
            error=float(torch.stack([(p-e).abs().max() for p,e in zip(parameters,item['expected'])]).max())
            require(error==0.,'Actual SGD update differs from same-device same-dtype torch.add reference')
        result={'optimizer_step':completed,'arm':self.arm,'initial_lr':self.initial_lr,'used_lr':item['lr'],
                'gradient_l2':item['gradient_l2'],'actual_parameter_delta_l2':float(delta),'drift_from_initial_l2':float(drift),
                'changed_coordinates':sum(changed),'changed_tensors':sum(n>0 for n in changed),'changed_coordinates_by_tensor':changed,
                'named_parameters':item['names'],'sgd_expected_add_max_abs_error':error,'scheduler_last_epoch':scheduler.last_epoch,
                'optimizer_receipt':receipt,'per_step_full_gradient_vectors_saved':completed==1,
                'verification_scope':'Runtime actual SGD equality to torch.add at matching parameter dtype/device; only step1 input vectors saved for independent CPU replay.'}
        if completed==1 and self.calibration:
            result['calibration_reference_delta_l2']=self.calibration['reference_actual_delta_l2']
            result['actual_minus_reference_delta_l2']=float(delta)-self.calibration['reference_actual_delta_l2']
            result['actual_over_reference_delta_l2']=float(delta)/self.calibration['reference_actual_delta_l2']
        self.pending=None;self.completed=completed
        return result
