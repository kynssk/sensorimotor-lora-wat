"""CPU checks for path overrides and checksum sync. No model load."""

import os
from pathlib import Path

from p2b_common import P2B, common
from sync_bundle import sync_tree


def main():
    base = P2B / "smoke" / "sync_unit"
    src, dst = base / "src", base / "dst"
    if base.exists():
        for p in sorted(base.rglob("*"), reverse=True):
            if p.is_symlink() or p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
    src.mkdir(parents=True)
    (src / "a.txt").write_text("alpha\n")
    (src / "sub").mkdir()
    (src / "sub" / "b.txt").write_text("beta\n")
    (src / "sub" / "link.txt").symlink_to(Path("..") / "a.txt")
    first = sync_tree(src, dst)
    if first["status"] != "ok" or first["n_copied"] != 3:
        raise SystemExit(first)
    second = sync_tree(src, dst)
    if second["n_copied"] != 0 or second["n_unchanged"] != 3 or second["status"] != "ok":
        raise SystemExit(second)
    (dst / "a.txt").write_text("changed\n")
    third = sync_tree(src, dst)
    if third["status"] != "conflict" or "a.txt" not in third["conflicts"]:
        raise SystemExit(third)
    if (dst / "a.txt").read_text() != "changed\n":
        raise SystemExit("conflict overwrote the destination")
    if (dst / "sub" / "b.txt").read_text() != "beta\n":
        raise SystemExit("unrelated file was touched during a conflict")
    # The conflict returns before writing the manifest's ok path; source file stays.
    if common.sha256_file(src / "a.txt") == common.sha256_file(dst / "a.txt"):
        raise SystemExit("conflict should leave different checksums")
    (dst / "a.txt").write_text("alpha\n")
    (src / "eval_sessions.jsonl").write_text('{"iteration": 100}\n{"iteration": 200}\n')
    (dst / "eval_sessions.jsonl").write_text('{"iteration": 100}\n')
    grown = sync_tree(src, dst)
    if grown["status"] != "ok" or grown["n_extended"] != 1:
        raise SystemExit(grown)
    if (dst / "eval_sessions.jsonl").read_text() != (src / "eval_sessions.jsonl").read_text():
        raise SystemExit("append-only session log was not extended")
    print("sync self-test passed")
    from mlx_lm.tokenizer_utils import SPMStreamingDetokenizer
    import common as repo_common

    class _TinyTok:
        def __len__(self):
            return 2

        def convert_ids_to_tokens(self, ids):
            return ["a", "b"]

    det = SPMStreamingDetokenizer(_TinyTok())
    det._oov_ids = []
    repo_common._guard_oov_detokenizer(type("W", (), {"_detokenizer": det})())
    det.add_token(0)
    in_range = det.text
    det.add_token(99)
    det.finalize()
    if det._oov_ids != [99] or det.text != in_range + "\ufffd":
        raise SystemExit(f"oov guard failed: {det._oov_ids!r} {det.text!r}")
    if not in_range:
        raise SystemExit("in-range token produced empty text")
    print("oov detokenizer self-test passed")
    # Default Phase 2A paths when the override is absent.
    env = {k: v for k, v in os.environ.items() if k not in ("P2A_DATA", "P2A_CONFIG")}
    import subprocess
    import sys
    code = "import sys; sys.path.insert(0,'phase2a/scripts'); import p2a_common; print(p2a_common.DATA.name, p2a_common.CONFIG_PATH.name)"
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
    if out != "data phase2a.yaml":
        raise SystemExit(f"default paths changed: {out}")
    print("default path self-test passed")


if __name__ == "__main__":
    main()
