"""Instruction-following control task (no emotion words, no conceptual metaphor; answers are unambiguous).

  python phase2a/scripts/if_task.py --make     # writes phase2a/prompts/if_task/items.jsonl (once, before training)

Item types (20 items each):
  coord_copy      copy three explicitly given (x, y) positions in the WAT output format "Label: (x, y)"
  coord_describe  convert verbal positions ("4 units to the left of the center and 7 units above it") to (x, y)
  range_number    one integer / one two-decimal number inside a stated range, nothing else
  multi_item      four small sums/differences answered as "Qk: n", one per line, nothing else

Scoring (fixed before any training; applied identically to every condition / checkpoint):
  relaxed_correct  every required label has exactly one distinct answer anywhere in the response and it is correct;
                   extra text, identical repeats and a missing end-of-turn are tolerated.
  strict_correct   relaxed_correct AND the response consists only of the required lines in the required format
                   (coordinates: any order; multi_item: the given order; range_number: just the number).
  format_ok        every required label has exactly one distinct answer in the required format (correct or not).
"""

import argparse
import json
import re

import numpy as np

from p2a_common import P2A, load_cfg

ITEMS = P2A / "prompts/if_task/items.jsonl"
LABELS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliett",
          "Kilo", "Lima", "Mike", "November", "Oscar", "Papa", "Quebec", "Romeo", "Sierra", "Tango"]
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
AXES = ("-The x-axis represents left to right (-10 = left, 10 = right), and the y-axis represents up and down "
        "(-10 = down, 10 = up).\n-The center is (0, 0).")


def _coords(rng, n=3):
    pts = set()
    while len(pts) < n:
        x, y = int(rng.integers(-9, 10)), int(rng.integers(-9, 10))
        if x != 0 and y != 0:
            pts.add((x, y))
    return list(pts)


def make_items(seed):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(20):
        labs = list(rng.choice(LABELS, 3, replace=False))
        pts = _coords(rng)
        lines = "\n".join(f"-{l}: x = {x}, y = {y}" for l, (x, y) in zip(labs, pts))
        prompt = ("I would like you to place the following labels on an xy coordinate plane at the positions given."
                  f"\n\n#Labels and positions\n{lines}\n\n#Constraints\n{AXES}\n-Use exactly the positions given.\n"
                  "-The output should be in the format \"Label: (x coordinate, y coordinate)\".\n"
                  "-Please do not output anything else.")
        items.append({"type": "coord_copy", "prompt": prompt, "answer": {l: list(p) for l, p in zip(labs, pts)}})
    for i in range(20):
        labs = list(rng.choice(LABELS, 3, replace=False))
        pts = _coords(rng)

        def say(l, x, y):
            h = f"{abs(x)} unit{'s' if abs(x) > 1 else ''} to the {'right' if x > 0 else 'left'} of the center"
            v = f"{abs(y)} unit{'s' if abs(y) > 1 else ''} {'above' if y > 0 else 'below'} the center"
            return f"-{l} is {h} and {v}."
        lines = "\n".join(say(l, x, y) for l, (x, y) in zip(labs, pts))
        prompt = ("I would like you to place the following labels on an xy coordinate plane.\n\n#Labels\n"
                  f"{lines}\n\n#Constraints\n{AXES}\n"
                  "-The output should be in the format \"Label: (x coordinate, y coordinate)\".\n"
                  "-Please do not output anything else.")
        items.append({"type": "coord_describe", "prompt": prompt, "answer": {l: list(p) for l, p in zip(labs, pts)}})
    for i in range(20):
        if i < 10:
            lo = int(rng.integers(-20, 40))
            hi = lo + int(rng.integers(3, 12))
            prompt = f"Write one integer between {lo} and {hi} (inclusive).\nOutput only the number."
            items.append({"type": "range_number", "prompt": prompt,
                          "answer": {"lo": lo, "hi": hi, "decimals": 0}})
        else:
            lo = round(float(rng.integers(0, 40)) / 10, 1)
            hi = round(lo + float(rng.integers(5, 20)) / 10, 1)
            prompt = (f"Write one number between {lo:.1f} and {hi:.1f} with exactly two decimal places.\n"
                      "Output only the number.")
            items.append({"type": "range_number", "prompt": prompt,
                          "answer": {"lo": lo, "hi": hi, "decimals": 2}})
    for i in range(20):
        probs, ans = [], {}
        for k in range(1, 5):
            a, b = int(rng.integers(1, 10)), int(rng.integers(1, 10))
            if rng.random() < 0.5:
                probs.append(f"-Q{k}: {a} + {b}")
                ans[f"Q{k}"] = a + b
            else:
                a, b = max(a, b), min(a, b)
                probs.append(f"-Q{k}: {a} - {b}")
                ans[f"Q{k}"] = a - b
        prompt = ("Compute each of the following.\n\n#Problems\n" + "\n".join(probs) +
                  "\n\n#Constraints\n-The output should be in the format \"Label: answer\", one per line, "
                  "in the order given.\n-Please do not output anything else.")
        items.append({"type": "multi_item", "prompt": prompt, "answer": ans})
    for k, it in enumerate(items):
        it["item"] = k
    return items


def load_items():
    return [json.loads(l) for l in open(ITEMS, encoding="utf-8")]


def _coord_hits(text, label):
    pat = re.compile(rf"(?<![A-Za-z]){label}\s*\**\s*:\s*\**\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", re.I)
    return [(float(a), float(b)) for a, b in pat.findall(text)]


def score(item, text):
    t, ans = item["type"], item["answer"]
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if t in ("coord_copy", "coord_describe"):
        ok_fmt, ok_val = True, True
        for lab, (x, y) in ans.items():
            hits = sorted(set(_coord_hits(text, lab)))
            if len(hits) != 1:
                ok_fmt = ok_val = False
                continue
            ok_val &= hits[0] == (float(x), float(y))
        strict_pat = re.compile(rf"^([A-Za-z]+): \(({NUM}), ({NUM})\)$")
        strict_lines = [strict_pat.match(l) for l in lines]
        strict = (len(lines) == len(ans) and all(strict_lines)
                  and sorted(m.group(1) for m in strict_lines) == sorted(ans))
        rel = ok_fmt and ok_val
        return {"format_ok": ok_fmt, "relaxed_correct": rel, "strict_correct": rel and strict}
    if t == "range_number":
        nums = re.findall(NUM, text)
        dec = ans["decimals"]
        fmt = re.compile(r"^[-+]?\d+$") if dec == 0 else re.compile(r"^[-+]?\d+\.\d{2}$")
        if len(set(nums)) != 1:
            return {"format_ok": False, "relaxed_correct": False, "strict_correct": False}
        n = nums[0]
        ok_fmt = bool(fmt.match(n))
        rel = ok_fmt and ans["lo"] <= float(n) <= ans["hi"]
        return {"format_ok": ok_fmt, "relaxed_correct": rel, "strict_correct": rel and lines == [n]}
    if t == "multi_item":
        ok_fmt, ok_val = True, True
        for lab, v in ans.items():
            hits = sorted(set(float(x) for x in re.findall(rf"(?<![A-Za-z0-9]){lab}\s*\**\s*[:=]\s*\**\s*({NUM})",
                                                           text)))
            if len(hits) != 1:
                ok_fmt = ok_val = False
                continue
            ok_val &= hits[0] == float(v)
        strict = lines == [f"{lab}: {v}" for lab, v in ans.items()]
        rel = ok_fmt and ok_val
        return {"format_ok": ok_fmt, "relaxed_correct": rel, "strict_correct": rel and strict}
    raise ValueError(t)


def _self_test(items):
    for it in items:
        a = it["answer"]
        if it["type"].startswith("coord"):
            perfect = "\n".join(f"{l}: ({x}, {y})" for l, (x, y) in a.items())
        elif it["type"] == "range_number":
            perfect = f"{a['lo']}" if a["decimals"] == 0 else f"{a['lo']:.2f}"
        else:
            perfect = "\n".join(f"{l}: {v}" for l, v in a.items())
        s = score(it, perfect)
        assert all(s.values()), (it, perfect, s)
        assert not score(it, "I cannot do that.")["relaxed_correct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    a = ap.parse_args()
    if a.make:
        if ITEMS.exists():
            raise SystemExit(f"{ITEMS} exists; items are fixed and must not be regenerated.")
        items = make_items(load_cfg()["seeds"]["if_task_items"])
        _self_test(items)
        ITEMS.parent.mkdir(parents=True, exist_ok=True)
        with open(ITEMS, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"wrote {len(items)} items -> {ITEMS}")
        for t in ("coord_copy", "coord_describe", "range_number", "multi_item"):
            print("-----", t)
            print(next(i for i in items if i["type"] == t)["prompt"])
    else:
        _self_test(load_items())
        print("self-test ok")


if __name__ == "__main__":
    main()
