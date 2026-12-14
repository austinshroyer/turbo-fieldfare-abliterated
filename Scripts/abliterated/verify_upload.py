#!/usr/bin/env python3
"""Compare a local MLX model folder with its Hugging Face upload, shard by shard.

Usage:
    python3 Scripts/abliterated/verify_upload.py <local-mlx-model-dir> <hf-repo-id>

Example:
    python3 Scripts/abliterated/verify_upload.py ~/models/gemma4-26b-abliterated-mlx \
        Baiits/gemma-4-26b-a4b-it-abliterated-mlx-4bit

Uses the token saved by `hf auth login` (or HF_TOKEN) for private repos.
Exits non-zero if any shard is missing or differs in size.
"""
import json
import os
import sys

from huggingface_hub import HfApi


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    local = os.path.expanduser(sys.argv[1])
    repo = sys.argv[2]

    index_path = os.path.join(local, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        print(f"missing {index_path}: the conversion did not finish")
        return 1

    with open(index_path) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))

    info = HfApi().model_info(repo, files_metadata=True)
    remote = {s.rfilename: s.size for s in info.siblings}

    ok = True
    local_total = remote_total = 0
    for shard in shards + ["model.safetensors.index.json", "config.json"]:
        path = os.path.join(local, shard)
        local_size = os.path.getsize(path) if os.path.exists(path) else None
        remote_size = remote.get(shard)
        local_total += local_size or 0
        remote_total += remote_size or 0
        match = local_size is not None and local_size == remote_size
        ok &= match
        print(f"{'OK      ' if match else 'MISMATCH'} {shard}: local={local_size} remote={remote_size}")

    print(f"local {local_total / 1e9:.2f} GB, remote {remote_total / 1e9:.2f} GB, "
          f"{len(shards)} shards, commit {info.sha}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
