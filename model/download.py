"""Download the seven Qwen files used for training and inference."""

import argparse
from pathlib import Path

from project.snapshot_guard import load_snapshot_manifest, verify_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("base"))
    parser.add_argument("--check", action="store_true", help="Verify an existing local copy")
    args = parser.parse_args()

    manifest = load_snapshot_manifest()
    if not args.check:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=manifest["model_id"],
            revision=manifest["revision"],
            local_dir=args.directory,
            allow_patterns=list(manifest["files"]),
        )

    result = verify_snapshot(args.directory)
    print(f"{result['model_id']}  {result['revision']}")
    print(f"Verified {len(result['files_sha256'])} files in {args.directory}")


if __name__ == "__main__":
    main()
