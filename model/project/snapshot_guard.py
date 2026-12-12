"""Validate the complete prescribed base snapshot before model/tokenizer loading.

The bundled manifest locks observed bytes, including tokenizer/configuration.
Its provenance is local Hugging Face download metadata, not a signed publisher
attestation. See base_snapshot_manifest.json for the online verification limit.
This module imports no model libraries and does not execute checkpoint code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MANIFEST_PATH = Path(__file__).with_name("base_snapshot_manifest.json")
REQUIRED_FILES = frozenset({
    "model.safetensors", "config.json", "generation_config.json",
    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_snapshot_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1
            or manifest.get("model_id") != MODEL_ID
            or manifest.get("revision") != MODEL_REVISION
            or set(manifest.get("files", {})) != REQUIRED_FILES):
        raise ValueError("Unexpected base snapshot manifest identity or file set")
    return manifest


def _verify_files(root: Path, manifest: dict) -> dict:
    """Hash every required file; private helper also permits tiny test fixtures."""
    if not root.is_dir():
        raise ValueError(f"Base snapshot directory does not exist: {root}")
    checked = {}
    for name, expected in manifest["files"].items():
        # Never permit a manifest entry to leave its snapshot directory.
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid snapshot manifest filename: {name!r}")
        path = root / name
        if not path.is_file():
            raise ValueError(f"Base snapshot is missing required file: {name}")
        if path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"Base snapshot size mismatch: {name}")
        actual = sha256_file(path)
        if actual != expected["sha256"]:
            raise ValueError(f"Base snapshot SHA256 mismatch: {name}")
        checked[name] = actual
    # These optional local files can override loading despite matching core files.
    # HF's ordinary .cache directory, README and LICENSE do not affect loading.
    optional_loader_files = {
        "added_tokens.json", "special_tokens_map.json", "tokenizer.model",
        "spiece.model", "sentencepiece.bpe.model", "chat_template.jinja",
        "adapter_config.json",
    }
    for path in root.iterdir():
        if path.name in manifest["files"] or not path.is_file():
            continue
        if (path.name in optional_loader_files
                or path.suffix in {".safetensors", ".bin", ".py"}
                or path.name.endswith(".index.json")):
            raise ValueError(f"Untracked model/tokenizer loading file: {path.name}")
    return {
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "files_sha256": checked,
        "verification": "all_required_file_bytes_match_bundled_manifest",
        "publisher_signature_verified": False,
    }


def verify_snapshot(model_path: str | Path) -> dict:
    """Verify local bytes without downloading or instantiating any model."""
    return _verify_files(Path(model_path), load_snapshot_manifest())


def resolve_verified_model(model_path: str | Path, *, cache_dir: str | Path | None = None,
                           local_files_only: bool = False) -> str:
    """Return a checked local snapshot, optionally resolving the one allowed ID.

    Downloading is only used for the exact official ID and pinned revision, with
    an explicit seven-file allowlist. A nonexistent local path is never treated
    as an arbitrary Hub repository. Authentication tokens are not accepted here.
    """
    candidate = Path(model_path)
    if candidate.is_dir():
        root = candidate.resolve()
    elif str(model_path) == MODEL_ID:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=sorted(REQUIRED_FILES),
            cache_dir=str(cache_dir if cache_dir is not None else Path(__file__).resolve().parent / "work" / "model_cache"),
            local_files_only=local_files_only,
        )).resolve()
    else:
        raise ValueError("Only the prescribed model ID or an existing verified local snapshot is allowed")
    verify_snapshot(root)
    return str(root)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Prescribed model ID or local snapshot directory")
    parser.add_argument("--local-files-only", action="store_true")
    arguments = parser.parse_args()
    resolved = resolve_verified_model(arguments.model, local_files_only=arguments.local_files_only)
    print(json.dumps({"resolved_path": resolved, **verify_snapshot(resolved)}, indent=2))
