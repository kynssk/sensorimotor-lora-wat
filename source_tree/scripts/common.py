"""Shared helpers: config, prompts, model loading, generation, response parsing, resumable output."""

import datetime
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- config / provenance

def load_yaml(path):
    return yaml.safe_load((ROOT / path).read_text())


def load_experiment_config(path="configs/experiment.yaml"):
    return load_yaml(path)


def dimension_names(cfg):
    return list(cfg["dimensions"]["perceptual"]) + list(cfg["dimensions"]["action"])


def dimension_columns(cfg):
    return {
        name: spec["column"]
        for group in ("perceptual", "action")
        for name, spec in cfg["dimensions"][group].items()
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": out, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- prompts

def read_prompt(path):
    # Files end with a single newline added by editors; the prompt itself does not.
    return (ROOT / path).read_text(encoding="utf-8").rstrip("\n")


def present_word(word, case):
    if case == "lower":
        return word.lower()
    if case == "upper":
        return word.upper()
    if case == "as_is":
        return word
    raise ValueError(f"Unknown word_case: {case}")


def render_rating_prompt(template, word_shown):
    assert template.count("{word}") == 1
    return template.replace("{word}", word_shown)


def render_wat_prompt(template, words, item_prefix="-", item_separator="\n\n"):
    assert template.count("{words_block}") == 1
    block = item_separator.join(f"{item_prefix}{w}" for w in words)
    return template.replace("{words_block}", block)


def user_messages(prompt):
    return [{"role": "user", "content": prompt}]


def format_rating_answer(values, dims, decimals):
    """values: dict dim -> rating string already rounded to `decimals` places."""
    return "\n".join(f"{d}: {values[d]}" for d in dims)


# ---------------------------------------------------------------- model

def resolve_model_path(repo_id, revision):
    """Local snapshot directory for the pinned revision; never downloads."""
    from huggingface_hub import scan_cache_dir

    for repo in scan_cache_dir().repos:
        if repo.repo_id == repo_id:
            for rev in repo.revisions:
                if rev.commit_hash == revision:
                    path = Path(rev.snapshot_path)
                    for f in ("config.json", "model.safetensors", "tokenizer.json"):
                        if not (path / f).exists():
                            raise SystemExit(f"{f} missing from cached snapshot {path}")
                    return str(path)
    raise SystemExit(f"{repo_id}@{revision} is not in the local Hugging Face cache.")


def load_model(cfg, adapter_path=None):
    from mlx_lm import load

    path = resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"])
    model, tokenizer = load(path, adapter_path=str(ROOT / adapter_path) if adapter_path else None)
    return model, tokenizer, path


def prompt_tokens(tokenizer, messages):
    """Exactly the prefix MLX-LM's ChatDataset uses as the masked prompt during training."""
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)


def _guard_oov_detokenizer(tokenizer):
    """Keep generation going when MLX samples a token id the SPM detokenizer cannot map.

    Gemma's image-token id sits at the edge of the tokenizer map. At temperature 1
    the sampler can emit it, and SPMStreamingDetokenizer.add_token then raises
    IndexError. The BPE detokenizer in the same library already substitutes a
    placeholder for that case. In-range tokens still go through the original method.
    The id is recorded on the detokenizer copy via _oov_ids.
    """
    cls = type(tokenizer._detokenizer)
    if getattr(cls, "_gemma_lora_oov_guard", False):
        return
    orig = cls.add_token

    def add_token(self, token):
        try:
            orig(self, token)
        except IndexError:
            # orig already appended the id before indexing the map.
            self._unflushed += "\ufffd".encode("utf-8")
            self._try_flush()
            box = getattr(self, "_oov_ids", None)
            if box is not None:
                box.append(int(token))

    cls.add_token = add_token
    cls._gemma_lora_oov_guard = True


def generate_one(model, tokenizer, messages, max_tokens, temperature=0.0, top_p=0.0, top_k=0,
                 min_p=0.0, seed=None):
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    if seed is not None:
        mx.random.seed(seed)
    sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    tokens = prompt_tokens(tokenizer, messages)
    pieces, last = [], None
    gen_ids = []
    oov_ids = []
    tokenizer._detokenizer._oov_ids = oov_ids
    _guard_oov_detokenizer(tokenizer)
    t0 = time.perf_counter()
    for resp in stream_generate(model, tokenizer, tokens, max_tokens=max_tokens, sampler=sampler):
        pieces.append(resp.text)
        gen_ids.append(int(resp.token))
        last = resp
    wall = time.perf_counter() - t0
    out = {
        "response": "".join(pieces),
        "finish_reason": last.finish_reason if last else None,
        "prompt_tokens": last.prompt_tokens if last else len(tokens),
        "generation_tokens": last.generation_tokens if last else 0,
        "last_token_id": gen_ids[-1] if gen_ids else None,
        "prompt_tps": last.prompt_tps if last else None,
        "generation_tps": last.generation_tps if last else None,
        "peak_memory_gb": last.peak_memory if last else None,
        "wall_seconds": wall,
    }
    if oov_ids:
        out["invalid_token_ids"] = list(oov_ids)
    return out


# ---------------------------------------------------------------- parsing

NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
STRICT_RATING_LINE = re.compile(rf"^(?P<key>[A-Za-z_]+): (?P<val>{NUM})$")
LOOSE_RATING_LINE = re.compile(
    rf"^\s*(?:[-*•]\s*)?\**\s*(?P<key>[A-Za-z_ /]+?)\s*\**\s*[:=]\s*\**\s*(?P<val>{NUM})\s*\**\s*$"
)


def _norm_key(k):
    return re.sub(r"[\s/]+", "_", k.strip()).casefold()


def parse_rating_response(text, dims, lo, hi):
    """Extract ratings without repairing them. Returns (values, record)."""
    lines = [l for l in text.splitlines() if l.strip()]
    canon = {_norm_key(d): d for d in dims}
    found = {d: [] for d in dims}
    unparsed, unknown_keys = [], []
    strict_keys = [m.group("key") if (m := STRICT_RATING_LINE.match(l)) else None for l in lines]
    for line in lines:
        m = LOOSE_RATING_LINE.match(line)
        if not m:
            unparsed.append(line)
            continue
        key = canon.get(_norm_key(m.group("key")))
        if key is None:
            unknown_keys.append(line)
            continue
        found[key].append(m.group("val"))

    values, issues = {}, {}
    for d in dims:
        vals = found[d]
        if not vals:
            values[d], issues[d] = None, "missing"
        elif len(vals) > 1:
            values[d], issues[d] = None, "duplicate"
        else:
            v = float(vals[0])
            if not (lo <= v <= hi):
                values[d], issues[d] = None, "out_of_range"
            else:
                values[d], issues[d] = v, None
    record = {
        "raw_values": {d: found[d] for d in dims},
        "dimension_issues": {d: i for d, i in issues.items() if i},
        "n_valid_dimensions": sum(v is not None for v in values.values()),
        "unparsed_lines": unparsed,
        "unknown_key_lines": unknown_keys,
        # exactly 11 non-empty lines "Dimension: number" in the instructed order, nothing else
        "strict_format": strict_keys == dims,
    }
    return values, record


WAT_LINE = re.compile(
    rf"^\s*(?:[-*•]\s*)?\**\s*(?P<word>[A-Za-z][A-Za-z '\-]*?)\s*\**\s*:\s*\**\s*"
    rf"\(\s*(?P<x>{NUM})\s*,\s*(?P<y>{NUM})\s*\)\s*\**\s*$"
)
WAT_STRICT_LINE = re.compile(rf"^(?P<word>[A-Za-z][A-Za-z '\-]*): \((?P<x>{NUM}), (?P<y>{NUM})\)$")


def parse_wat_response(text, words, lo, hi):
    """Extract (x, y) per target word without repairing anything."""
    lines = [l for l in text.splitlines() if l.strip()]
    canon = {w.casefold(): w for w in words}
    found = {w: [] for w in words}
    unparsed, unknown = [], []
    strict = 0
    for line in lines:
        m = WAT_LINE.match(line)
        if not m:
            unparsed.append(line)
            continue
        w = canon.get(m.group("word").strip().casefold())
        if w is None:
            unknown.append(line)
            continue
        found[w].append((m.group("x"), m.group("y")))
        sm = WAT_STRICT_LINE.match(line.strip())
        if sm and sm.group("word") == w:
            strict += 1

    coords, issues = {}, {}
    for w in words:
        vals = found[w]
        if not vals:
            coords[w], issues[w] = None, "missing"
        elif len(vals) > 1:
            coords[w], issues[w] = None, "duplicate"
        else:
            x, y = float(vals[0][0]), float(vals[0][1])
            if not (lo <= x <= hi and lo <= y <= hi):
                coords[w], issues[w] = None, "out_of_range"
            else:
                coords[w], issues[w] = (x, y), None
    record = {
        "raw_coordinates": {w: found[w] for w in words},
        "word_issues": {w: i for w, i in issues.items() if i},
        "unparsed_lines": unparsed,
        "unknown_word_lines": unknown,
        "strict_format": strict == len(words) == len(lines),
    }
    return coords, record


# ---------------------------------------------------------------- resumable output

class ResumableJSONL:
    """Append-only JSONL keyed by `key_field`; completed keys are skipped on restart."""

    def __init__(self, path, key_field):
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.done.add(json.loads(line)[key_field])
                    except json.JSONDecodeError:
                        pass  # a line truncated by an interrupted write is re-run

    def write(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        self.done.add(record[self.key_field])

    def read_all(self):
        out = {}
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[r[self.key_field]] = r
        return list(out.values())


def check_or_write_run_meta(path, meta, compare_keys):
    """First run writes meta; a resumed run must match it on `compare_keys`."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        diffs = {k: (old.get(k), meta.get(k)) for k in compare_keys if old.get(k) != meta.get(k)}
        if diffs:
            raise SystemExit(f"Existing run in {path.parent} has different settings: {diffs}\n"
                             "Use a new --run-name instead of resuming.")
        old.setdefault("resumed_at_utc", []).append(meta["started_at_utc"])
        path.write_text(json.dumps(old, indent=2, ensure_ascii=False))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
