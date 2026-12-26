"""Validate a local GUI-Owl folder before starting any window or loading torch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WIDTH = {4: 2560, 8: 4096, 32: 5120}


def check(folder: Path, size: int) -> int:
    if not folder.is_absolute():
        raise ValueError("Use an absolute SKY_MODEL path")
    cfg = json.loads((folder / "config.json").read_bytes())
    if size not in WIDTH or cfg.get("text_config", {}).get("hidden_size") != WIDTH[size]:
        raise ValueError("The local checkpoint does not match the selected model width")
    if "vision_config" not in cfg:
        raise ValueError("Missing vision configuration")
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_bytes()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Missing weight map")
        files = set(mapping.values())
    else:
        files = {"model.safetensors"}
    for name in files:
        if (
            not isinstance(name, str)
            or "/" in name
            or chr(92) in name
            or ":" in name
            or not name.endswith(".safetensors")
        ):
            raise ValueError("Unexpected shard filename")
        shard = folder / name
        if not shard.is_file() or shard.stat().st_size < 9:
            raise ValueError("One or more local model shards are absent or empty")
    return len(files)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", type=int, choices=tuple(WIDTH))
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    try:
        count = check(args.folder, args.size)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(
            "Checkpoint preflight failed. Check the local model path, size, config and all indexed shards.",
            file=sys.stderr,
        )
        if type(error) is ValueError:
            print(error, file=sys.stderr)
        return 2
    print(f"Local {args.size}B model: {count} weight files present. Contents are not authenticated.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
