"""Targeted CPU gate tests. No model forward, training, or test-data access."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_contract as c
import reproduce_training as runner

R = Path(__file__).resolve().parents[1]


class ReplayContractTests(unittest.TestCase):
    def test_only_historical_activation_function_changed(self):
        def nodes(path):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        original = nodes(R / 'training/round17/project/train_optimizer_grpo.py')
        portable = nodes(R / 'training/portable_grpo/project/train_optimizer_grpo.py')
        self.assertEqual(set(original), set(portable))
        self.assertEqual([n for n in original if original[n] != portable[n]], ['verify_activation'])

    def test_original_inference_sources_and_fixed_initializers_are_pinned(self):
        self.assertEqual(c.sha(R / 'project/infer.py'), '185cba26d2f4d89056702e0186232ae1ff1923e7b211cb4806a7553ee8e2d9fd')
        self.assertEqual(c.sha(R / 'project/common.py'), '506b313f5fdd64fb826e0869b3814cc1304dfff27bd09197ca7ea508f7fb30d8')
        c.verify_bundle(R)

    def test_relocated_spec_keeps_exact_lineage_not_absolute_original_path(self):
        value = c.grpo_spec(R)
        self.assertEqual(Path(value['sft_lineage']['manifest_path']).parent, R / 'initializers/privileged_sft')
        self.assertEqual(value['sft_lineage']['manifest_sha256'], c.SFT_MANIFEST_SHA)
        self.assertEqual(value['sft_lineage']['selected_step'], 56)
        self.assertEqual(value['optimizer'], 'adamw')
        self.assertNotIn('optimizer_handoff', value)

    def test_bundle_tamper_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root / 'data.txt'; p.write_bytes(b'original')
            lock = {'schema': 1, 'purpose': 'portable replay input/source identity',
                    'files_sha256': {'data.txt': c.sha(p)}}
            (root / 'REPLAY_INPUT_SHA256.json').write_text(json.dumps(lock))
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Bundled input/source changed'):
                c.verify_bundle(root)
            lock['files_sha256'] = {'../escape': 'no'}
            (root / 'REPLAY_INPUT_SHA256.json').write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, 'Bundled input/source changed'):
                c.verify_bundle(root)

    def test_commands_preserve_recipe_and_never_reference_test(self):
        arguments = runner.command('grpo', Path('model'), Path('official'), Path('new/run'), Path('spec.json'))
        for flag, value in [('--arm', 'adam_small'), ('--steps', '64'), ('--lr', '1e-6'),
                            ('--seed', '2102'), ('--group-size', '8'), ('--temperature', '1.2'), ('--beta', '0.02')]:
            self.assertEqual(arguments[arguments.index(flag) + 1], value)
        self.assertNotIn('test.csv', str(arguments))
        self.assertNotIn('submission', str(arguments))

    def test_execution_plan_rejects_wrong_arm_and_arguments_before_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'execution_plan.json'
            plan = {'schema': 1, 'stage': 'grpo', 'execution_requested': True, 'repo': str(R),
                    'original_history_audit_reexecuted': False, 'model_directory': 'model',
                    'data_directory': 'data', 'training_output': 'run', 'adapter_spec_path': 'spec'}
            p.write_text(json.dumps(plan))
            argv = ['driver', '--model', 'model', '--train', 'data/train.csv', '--output', 'run',
                    '--init-adapter', str(R / c.INITIALIZERS['grpo'][0]), '--adapter-spec', 'spec', '--arm', 'sgd_matched']
            with patch.object(c.sys, 'argv', argv), patch.object(c, 'verify_inputs', side_effect=AssertionError('must reject before IO')):
                with self.assertRaisesRegex(ValueError, 'selected fresh-AdamW'):
                    c.verify_execution_plan(R, p)
            argv[-1] = 'adam_small'; argv[argv.index('--output') + 1] = 'different'
            with patch.object(c.sys, 'argv', argv), patch.object(c, 'verify_inputs', side_effect=AssertionError('must reject before IO')):
                with self.assertRaisesRegex(ValueError, 'arguments differ'):
                    c.verify_execution_plan(R, p)


if __name__ == '__main__':
    unittest.main()
