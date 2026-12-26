"""Copy a completed directory and refuse to overwrite a file whose checksum differs."""

import argparse
import hashlib
import shutil
from pathlib import Path

from p2b_common import dumpj, common


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_extends(src, dst):
    """True when dst is a non-empty proper byte prefix of src."""
    src_size, dst_size = src.stat().st_size, dst.stat().st_size
    if dst_size <= 0 or dst_size >= src_size:
        return False
    with open(dst, "rb") as old, open(src, "rb") as new:
        return old.read() == new.read(dst_size)


def sync_tree(src, dst):
    """Copy files and relative symlinks from src to dst.

    An existing destination file or link with different contents/target is a conflict.
    Nothing in a conflict is overwritten. The one exception is eval_sessions.jsonl:
    evaluate.py appends one line per checkpoint, and each completed eval syncs the
    whole results tree. A destination that is a byte prefix of the source is replaced
    with the longer file. Any other difference still stops the run.
    """
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise SystemExit(f"missing sync source {src}")
    copied, unchanged, extended, conflicts = [], [], [], []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        q = dst / rel
        if p.is_symlink():
            target = os_readlink(p)
            if q.exists() or q.is_symlink():
                if q.is_symlink() and os_readlink(q) == target:
                    unchanged.append(str(rel))
                else:
                    conflicts.append(str(rel))
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            q.symlink_to(target)
            copied.append(str(rel))
        elif p.is_file():
            digest = sha256_file(p)
            if q.exists():
                if q.is_symlink() or sha256_file(q) != digest:
                    if p.name == "eval_sessions.jsonl" and not q.is_symlink() and file_extends(p, q):
                        shutil.copy2(p, q)
                        extended.append(str(rel))
                    else:
                        conflicts.append(str(rel))
                else:
                    unchanged.append(str(rel))
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            copied.append(str(rel))
    manifest = {"source": str(src), "dest": str(dst), "n_copied": len(copied),
                "n_unchanged": len(unchanged), "n_extended": len(extended), "extended": extended,
                "conflicts": conflicts, "created_at_utc": common.now_utc()}
    if conflicts:
        manifest["status"] = "conflict"
        return manifest
    manifest["status"] = "ok"
    # Checksums of regular files now at the destination (links excluded).
    files = {}
    for p in sorted(dst.rglob("*")):
        if p.is_file() and not p.is_symlink():
            files[str(p.relative_to(dst))] = sha256_file(p)
    manifest["sha256"] = files
    return manifest


def os_readlink(path):
    return os.readlink(path)


import os  # noqa: E402  (readlink)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    man = sync_tree(a.src, a.dst)
    dumpj(man, a.manifest)
    if man["status"] != "ok":
        raise SystemExit(f"sync conflict ({len(man['conflicts'])} files). Nothing was overwritten.")
    print(f"synced copied={man['n_copied']} unchanged={man['n_unchanged']}")


if __name__ == "__main__":
    main()
