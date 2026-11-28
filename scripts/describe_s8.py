"""Only the four S8 descriptive statistics of docs/posthoc_plan.md (2026-11-24).

Run after analyze-posthoc:
    PYTHONPATH=<repo> python scripts/describe_s8.py --work <posthoc_b5>

No tests of significance, verifier, or changes to strict scoring. Reads the validated
phase26/27 sides through posthoc._Reader (last trial, valid only, task sha256 checked).
Writes numeric tables to <work>/analysis/s8_descriptive, never raw prompts or answers.

Post-execution choice (user, 2026-11-26): if a distractor SHA256 occurs on multiple
lines, use the line nearest the target, preceding line on ties. Keep single/multiple
occurrence counts separate. The chosen line need not be the model's actual source.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from memcliff import posthoc
from memcliff.analysis import AnalysisError
from memcliff.config import COMBOS
from memcliff.scoring import score
from memcliff.sysmon import SYSMON_FIELDS, s8_error_kind

SHA256 = re.compile(r"SHA256=([0-9a-f]{64})(?![0-9a-f])", re.I)
FIELD = re.compile(r"(?:^|\s)(" + "|".join(SYSMON_FIELDS) + r")=")
KEYS = ["model_id", "combo", "kv", "length"]
DISTANCES = ("1", "2-5", "6-20", "21+")
RELATIONS = ("same_process", "same_program", "other")
HASH_BINS = ("<=5", "6-20", "21-50", "51+")
POLICY = ("Post-execution choice by the user, 2026-11-26: nearest SHA256 line to the "
          "target; preceding line on equal distance. Single/multiple matches reported "
          "separately. The nearest line is not necessarily the model's actual source.")


def fields(line: str) -> dict[str, str]:
    """Rendered Sysmon fields; preserve spaces in Image and ignore ParentImage as Image."""
    marks = list(FIELD.finditer(line))
    return {m.group(1): line[m.end():marks[i + 1].start() if i + 1 < len(marks)
                            else len(line)].strip() for i, m in enumerate(marks)}


def distance_bin(distance: int) -> str:
    n = abs(distance)
    if not n:
        raise ValueError("distractor and target cannot occupy the same line")
    return "1" if n == 1 else "2-5" if n <= 5 else "6-20" if n <= 20 else "21+"


def hash_bin(n: int) -> str:
    return "<=5" if n <= 5 else "6-20" if n <= 20 else "21-50" if n <= 50 else "51+"


def distractor_details(lines: list[str], answer: str, value: str) -> dict:
    """Statistic 2, with the user's post-execution nearest/preceding choice."""
    targets = [i for i, line in enumerate(lines)
               if answer.lower() in {m.group(1).lower() for m in SHA256.finditer(line)}]
    candidates = [i for i, line in enumerate(lines)
                  if value.lower() in {m.group(1).lower() for m in SHA256.finditer(line)}]
    if len(targets) != 1 or not candidates:
        raise AnalysisError("S8 requires one target SHA256 line and a matching distractor line")
    target = targets[0]
    chosen = min(candidates, key=lambda i: (abs(i - target), i))
    a, b = fields(lines[target]), fields(lines[chosen])
    same_image = bool(a.get("Image") and b.get("Image")
                      and a["Image"].lower() == b["Image"].lower())
    same_pid = bool(a.get("ProcessId") and b.get("ProcessId")
                    and a["ProcessId"] == b["ProcessId"])
    relation = "same_process" if same_image and same_pid else "same_program" if same_image else "other"
    distance = chosen - target
    return {"n_matching_lines": len(candidates),
            "multiplicity": "single" if len(candidates) == 1 else "multiple",
            "relation": relation, "line_distance": distance,
            "direction": "before" if distance < 0 else "after",
            "distance_bin": distance_bin(distance)}


def partial_details(answer: str, value: str) -> dict:
    """Statistic 3: common prefix, literal prefix truncation, 64-character Hamming distance."""
    answer, value = answer.lower(), value.lower()
    prefix = 0
    for a, b in zip(answer, value):
        if a != b:
            break
        prefix += 1
    return {"extracted_length": len(value), "common_prefix": prefix,
            "truncated_prefix": bool(value) and len(value) < len(answer) and answer.startswith(value),
            "hamming": sum(a != b for a, b in zip(answer, value)) if len(value) == 64 else None}


def describe_trial(task, output: str) -> dict:
    s = score("S8", task.answer, output, task.distractors)
    kind = s8_error_kind(task.prompt, task.answer, task.distractors, output)
    lines = task.prompt.splitlines()
    n_hashes = len({m.group(1).lower() for m in SHA256.finditer(task.prompt)})
    row = {"task_key": task.key, "model_id": task.model_id, "length": task.length,
           "depth_idx": task.depth_idx, "rep": task.rep,
           "strict": s.correct, "lenient": task.answer.lower() in output.lower(),
           "error_kind": kind, "n_hashes": n_hashes, "hash_bin": hash_bin(n_hashes)}
    if kind == "matched_distractor":
        row.update(distractor_details(lines, task.answer, s.extracted))
    if kind in ("partial", "fabricated"):
        row.update(partial_details(task.answer, s.extracted))
    return row


def load_trials(work: Path) -> list[dict]:
    reader = posthoc._Reader(work / "results", work)
    rows = []
    for cmp in posthoc.POSTHOC_BATCH5_COMPARISONS:
        if cmp.a.scenarios != ("S8",):
            continue
        for side in (cmp.a, cmp.b):
            data = reader.side(side)
            if data.status != posthoc.OK or data.df.empty:
                raise AnalysisError(f"{side.label}: {data.detail or 'no valid trials'}")
            model = COMBOS[side.combo].model.id
            tasks = reader.tasks(work / side.tasks_dir / model / "S8.jsonl")
            for r in data.df.to_dict("records"):
                if r["task_key"] not in tasks:
                    raise AnalysisError(f"missing S8 task: {r['task_key']}")
                rows.append({**describe_trial(tasks[r["task_key"]], r["output"]),
                             "combo": side.combo, "kv": side.kv})
    return rows


def tables(rows: list[dict]) -> dict[str, pd.DataFrame]:
    """All aggregation stays within model x KV x length; bin rates use strict scoring."""
    df = pd.DataFrame(rows)
    if df.empty:
        raise AnalysisError("no valid S8 trials")
    grading, relations, distances, partial, counts, rates = [], [], [], [], [], []
    for key, group in df.groupby(KEYS, sort=True):
        where = dict(zip(KEYS, key))
        grading.append({**where, "n": len(group), "strict_k": int(group.strict.sum()),
                        "lenient_k": int(group.lenient.sum()), "strict_rate": group.strict.mean(),
                        "lenient_rate": group.lenient.mean()})
        distractors = group[group.error_kind == "matched_distractor"]
        for mult in ("single", "multiple"):
            part = distractors[distractors["multiplicity"] == mult] if len(distractors) else distractors
            rc = Counter(part["relation"]) if len(part) else Counter()
            relations.append({**where, "multiplicity": mult, "n": len(part),
                              **{r: rc[r] for r in RELATIONS}})
            dc = Counter(zip(part["direction"], part["distance_bin"])) if len(part) else Counter()
            for direction in ("before", "after"):
                distances.append({**where, "multiplicity": mult, "direction": direction,
                                  **{b: dc[direction, b] for b in DISTANCES}})
        errors = group[group.error_kind.isin(("partial", "fabricated"))]
        partial.extend({**where, **{c: r[c] for c in ("task_key", "depth_idx", "rep", "error_kind",
                            "extracted_length", "common_prefix", "truncated_prefix", "hamming")}}
                       for r in errors.to_dict("records"))
        counts.append({**where, "n_tasks": len(group), "median": group.n_hashes.median(),
                       "min": int(group.n_hashes.min()), "max": int(group.n_hashes.max())})
        for b in HASH_BINS:
            part = group[group.hash_bin == b]
            rates.append({**where, "hash_bin": b, "n": len(part), "k": int(part.strict.sum()),
                          "rate": part.strict.mean() if len(part) else None})
    partial_cols = [*KEYS, "task_key", "depth_idx", "rep", "error_kind", "extracted_length",
                    "common_prefix", "truncated_prefix", "hamming"]
    match_cols = [*KEYS, "task_key", "depth_idx", "rep", "n_matching_lines", "multiplicity",
                  "relation", "line_distance", "direction", "distance_bin"]
    partial_table = pd.DataFrame(partial, columns=partial_cols)
    for col in ("extracted_length", "common_prefix", "hamming"):
        partial_table[col] = partial_table[col].astype("Int64")
    match_table = df[df.error_kind == "matched_distractor"].reindex(columns=match_cols)
    for col in ("n_matching_lines", "line_distance"):
        match_table[col] = match_table[col].astype("Int64")
    return {"grading": pd.DataFrame(grading),
            "distractor_relations": pd.DataFrame(relations),
            "distractor_distances": pd.DataFrame(distances),
            "distractor_trials": match_table,
            "partial_trials": partial_table,
            "hash_counts": pd.DataFrame(counts), "hash_bin_rates": pd.DataFrame(rates)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.work / "analysis" / "s8_descriptive"
    try:
        result = tables(load_trials(args.work))
    except (AnalysisError, OSError, ValueError) as e:
        parser.exit(1, f"error: {e}\n")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in result.items():
        filename = f"{name}.csv"
        table.to_csv(out / filename, index=False)
        files[name] = filename
    (out / "summary.json").write_text(json.dumps({
        "plan": "docs/posthoc_plan.md, S8 기술 통계 (실행 전 추가, 2026-11-24)",
        "exploratory": True, "tests_of_significance": False,
        "distractor_line_policy": POLICY, "tables": files,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(files)} descriptive tables and summary.json to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
