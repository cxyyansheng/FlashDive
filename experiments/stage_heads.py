"""Check a private four-file bundle against launch.sh. Stage it only on explicit request."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parents[1] / "gpu"
CUTS = {8: 25, 32: 53}


def manifest(size: int) -> dict[str, str]:
    """Accept exactly four known paths. Never execute the shell file."""
    if size not in CUTS:
        raise ValueError("Expected an 8B or 32B bundle")
    required = {
        f"pointer{size}/cut{CUTS[size]}.safetensors",
        f"pointer{size}/heads.json",
        f"new{size}/head128.safetensors",
        f"new{size}/trees.json",
    }
    entries = re.findall(r"^([a-f0-9]{64})  (\S+)$", (GPU / "launch.sh").read_text(encoding="utf-8"), re.MULTILINE)
    checks = [(name, digest) for digest, name in entries if name in required]
    if set(dict(checks)) != required or len(checks) != 4:
        raise ValueError("Incomplete or duplicate checksums in launcher")
    return dict(checks)


def read_bundle(directory: Path, size: int) -> dict[str, bytes]:
    """Verify bytes before creating any destination. Never deserialize the tensors."""
    files = {}
    for name, digest in manifest(size).items():
        src = directory / Path(name).name
        if src.is_symlink() or not src.is_file() or src.stat().st_size > 4 * 1024 * 1024:
            raise ValueError(f"Missing or invalid source for {name}")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unrecognized bundle member {name}")
        files[name] = data
    return files


def stage(directory: Path, size: int, apply: bool = False, *, gpu: Path = GPU) -> int:
    files = read_bundle(directory, size)
    if not apply:
        return 0
    base = gpu / "generated"
    todo = {}
    for name, data in files.items():
        target = base / name
        if any(p.is_symlink() for p in (gpu, base, target.parent, target)) or target.resolve() != target.absolute():
            raise ValueError("Refusing a redirected destination")
        if target.exists():
            if not target.is_file() or target.stat().st_size != len(data) or target.read_bytes() != data:
                raise FileExistsError(f"Will not replace {name}")
        else:
            todo[target] = data
    for target, data in todo.items():
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as stream:
            stream.write(data)
    if any((base / name).read_bytes() != data for name, data in files.items()):
        raise OSError("A staged file did not pass readback")
    return len(todo)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=tuple(CUTS), type=int, required=True)
    p.add_argument("--from-dir", type=Path, required=True, help="Directory containing four original files")
    p.add_argument("--apply", action="store_true", help="Copy into ignored gpu/generated after verification")
    args = p.parse_args()
    try:
        count = stage(args.from_dir, args.size, args.apply)
    except (OSError, ValueError) as error:
        print(f"Bundle rejected ({type(error).__name__}). Check names, ownership and SHA-256.", file=sys.stderr)
        return 2
    print(f"{args.size}B: verified 4 files, staged {count} new files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
