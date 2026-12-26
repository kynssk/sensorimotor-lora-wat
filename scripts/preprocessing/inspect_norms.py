"""Read-only inspection of the raw Lancaster Sensorimotor Norms CSV.

Usage: .venv/bin/python scripts/inspect_norms.py [--config configs/experiment.yaml]
Writes analysis/data_inspection/norms_summary.json and prints a human-readable summary.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MISSING_TOKENS = {"", "NA", "N/A", "NaN", "nan", "NULL", "null", "."}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_float(value):
    try:
        x = float(value)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def describe(values):
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values),
        "median": statistics.median(values),
        "n_zero": sum(v == 0 for v in values),
    }


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())

    norms_path = ROOT / cfg["data"]["norms_csv"]
    word_col = cfg["data"]["word_column"]
    columns, rows = read_csv(norms_path)

    dim_cols = {
        name: spec["column"]
        for group in ("perceptual", "action")
        for name, spec in cfg["dimensions"][group].items()
    }
    missing_cols = [c for c in dim_cols.values() if c not in columns]
    if missing_cols:
        raise SystemExit(f"Configured dimension columns not in CSV: {missing_cols}")

    missing_by_col = {
        c: sum((r[c] or "").strip() in MISSING_TOKENS for r in rows) for c in columns
    }
    non_numeric = {}
    for c in columns:
        vals = [(r[c] or "").strip() for r in rows]
        present = [v for v in vals if v not in MISSING_TOKENS]
        n_num = sum(to_float(v) is not None for v in present)
        if 0 < n_num < len(present):
            non_numeric[c] = len(present) - n_num

    dim_stats = {
        name: describe([to_float(r[col]) for r in rows if to_float(r[col]) is not None])
        for name, col in dim_cols.items()
    }
    lo, hi = cfg["dimensions"]["scale"]["min"], cfg["dimensions"]["scale"]["max"]
    out_of_range = {
        name: sum(not (lo <= to_float(r[col]) <= hi) for r in rows if to_float(r[col]) is not None)
        for name, col in dim_cols.items()
    }

    words = [r[word_col] for r in rows]
    exact_dups = {w: n for w, n in Counter(words).items() if n > 1}
    norm_counts = Counter(w.strip().casefold() for w in words)
    casefold_dups = {w: n for w, n in norm_counts.items() if n > 1}
    whitespace_issues = [w for w in words if w != w.strip() or "  " in w]
    multiword = [w for w in words if " " in w.strip()]
    hyphenated = [w for w in words if "-" in w]
    non_alpha = [w for w in words if not w.replace(" ", "").replace("-", "").replace("'", "").isalpha()]
    non_ascii = [w for w in words if not w.isascii()]
    n_upper = sum(w == w.upper() for w in words)

    n_known_stats = {
        c: describe([to_float(r[c]) for r in rows if to_float(r[c]) is not None])
        for c in ("N_known.perceptual", "N_known.action", "Percent_known.perceptual", "Percent_known.action")
        if c in columns
    }

    excl_path = ROOT / cfg["data"]["excluded_low_n_csv"]
    excl_columns, excl_rows = read_csv(excl_path) if excl_path.exists() else ([], [])
    excl_word_col = next((c for c in excl_columns if c.lower() == "word"), None)

    targets = {}
    for t in cfg["wat"]["target_words"]:
        key = t.strip().casefold()
        hits = [r for r in rows if r[word_col].strip().casefold() == key]
        prefix_hits = sorted(
            r[word_col] for r in rows
            if r[word_col].strip().casefold().startswith(key) and r[word_col].strip().casefold() != key
        )
        excl_hits = [r for r in excl_rows if excl_word_col and r[excl_word_col].strip().casefold() == key]
        targets[t] = {
            "n_exact_matches_casefold": len(hits),
            "rows": [
                {"Word": r[word_col], **{n: to_float(r[c]) for n, c in dim_cols.items()},
                 **{c: r[c] for c in ("Dominant.perceptual", "Dominant.action", "N_known.perceptual",
                                      "N_known.action") if c in columns}}
                for r in hits
            ],
            "related_entries_same_prefix": prefix_hits,
            "in_excluded_low_n_file": len(excl_hits),
        }

    summary = {
        "source_file": str(norms_path.relative_to(ROOT)),
        "sha256": sha256(norms_path),
        "n_rows": len(rows),
        "n_columns": len(columns),
        "columns": columns,
        "dimension_columns": dim_cols,
        "dimension_stats": dim_stats,
        "dimension_out_of_range_count": out_of_range,
        "missing_by_column_nonzero": {c: n for c, n in missing_by_col.items() if n},
        "columns_with_non_numeric_values": non_numeric,
        "words": {
            "n_unique_exact": len(set(words)),
            "n_unique_casefold_stripped": len(norm_counts),
            "exact_duplicates": exact_dups,
            "casefold_duplicates": casefold_dups,
            "whitespace_issues": whitespace_issues,
            "n_all_uppercase": n_upper,
            "n_multiword": len(multiword),
            "multiword_examples": multiword[:15],
            "n_hyphenated": len(hyphenated),
            "n_non_alpha": len(non_alpha),
            "non_alpha_examples": non_alpha[:15],
            "n_non_ascii": len(non_ascii),
            "non_ascii_examples": non_ascii[:15],
        },
        "n_known_stats": n_known_stats,
        "excluded_low_n_file": {"n_rows": len(excl_rows), "columns": excl_columns},
        "wat_targets": targets,
    }

    out_dir = ROOT / "analysis" / "data_inspection"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "norms_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
