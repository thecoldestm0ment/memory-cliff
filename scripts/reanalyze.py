"""Post-hoc, descriptive reanalysis of existing outputs (docs/reanalysis_plan.md).

    PYTHONPATH=<repo> python scripts/reanalyze.py --work /root/memcliff-server/posthoc_b3

A1  same-line key-value check on S7 (4 models) and S6 (Llama 3.1 8B) next to the frozen
    verifier (memcliff.verify.check)
A2  confidence AUROC by error type (S1 sentence, S7 distractor value, S6 other in-document
    IP, value not in the document, refusal), f16-f16 / q4_0-q4_0 / both, slot bootstrap
A3  S1 wrong answers by needle depth at 64K and longer, f16-f16 vs q4_0-q4_0, 4 models
A4  S7 distractor answers: distance rank, before/after and key overlap of the winning line,
    observed next to what a random choice among the 7 distractors would give

Only rotation-on runs and the f16-f16 / q4_0-q4_0 conditions are read (SOURCES). Writes
CSV tables and summary.json to --out (default <work>/analysis/reanalysis) and prints a
summary. No tests of significance; every number is post-hoc and descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

F16, Q4 = "f16-f16", "q4_0-q4_0"
KVS = (F16, Q4)
# (run_id, tasks folder, jobs to keep or None for all)
SOURCES = (
    ("run1", "tasks", None),
    ("run_post", "tasks", ("phase15", "phase16")),
    ("run_rep2", "tasks_rep2", None),
    ("run_rep3", "tasks_rep3", None),
    ("run_rep4", "tasks_rep4", None),
    ("run_post3", "tasks", None),
)
# A3: (model label, combo, ((run_id, job), ...)) of the S1 depth tables
DEPTH_MODELS = (
    ("Llama 3.1 8B", "C1", (("run1", "phase1"),)),
    ("Gemma 3 12B", "C3", (("run_rep2", "phase12"), ("run_rep3", "phase19"),
                           ("run_rep4", "phase20"))),
    ("Llama 3.2 3B", "C5", (("run_post3", "phase18"),)),
    ("Gemma 3 4B", "C4", (("run_post3", "phase17"),)),
)
LONG = 65536                     # A3: "64K and longer"
DEPTHS = ("0%", "25%", "50%", "75%", "100%")
BOOT_REPS, BOOT_SEED = 2000, 20261208
UNSTABLE_BELOW = 20              # A2: fewer wrong answers than this -> "unstable"

S7_SENTENCE = re.compile(r"The access code for the (.+?) is (\d{7})\.")
S7_QUESTION = re.compile(r"What is the access code for the (.+?)\?")
S6_QUESTION = re.compile(r"From which IP address did (\S+) log in with a public key\?")
AREAS = ("north", "south", "east", "west", "upper", "lower", "old", "main")   # needles._S2_AREAS

ERROR_TYPES = ("S1 문장 오답", "S7 다른 줄의 값", "S6 문서 속 다른 IP", "문서에 없는 값", "거절")


class ReanalysisError(ValueError):
    """An input the reanalysis needs is missing or malformed."""


# ---------------------------------------------------------------- pure helpers
def question_key(scenario: str, prompt: str) -> str | None:
    """The key the question asks about: S7 the "<area> <room>" place, S6 the user."""
    pattern = {"S7": S7_QUESTION, "S6": S6_QUESTION}.get(scenario)
    if pattern is None:
        return None
    found = pattern.findall(prompt)
    return found[-1] if found else None


def _ip_in(line: str, ip: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(ip)}(?![\d.])", line) is not None


def same_line_ok(scenario: str, document: str, key: str, value: str | None) -> bool | None:
    """A1: True when `value` sits in a sentence (S7) or log line (S6) that also names the asked
    `key`; False otherwise; None without a value (a refusal) or outside S6/S7."""
    if value is None or key is None:
        return None
    if scenario == "S7":
        return any(k == key and v == value for k, v in S7_SENTENCE.findall(document))
    if scenario == "S6":
        marker = f"Accepted publickey for {key} from"
        return any(marker in line and _ip_in(line, value) for line in document.splitlines())
    return None


def split_place(place: str) -> tuple[str, str]:
    """'west archive room' -> ('west', 'archive room')."""
    area, _, room = place.partition(" ")
    if area not in AREAS or not room:
        raise ReanalysisError(f"not an S7 place: {place!r}")
    return area, room


def anatomy(document: str, key: str, value: str) -> dict | None:
    """A4 for one S7 answer `value` that is a distractor's: where the winning sentence lies and
    how its key relates to the asked one, with what a uniform pick among the distractors would
    give. None when `value` is not a distractor value of this document."""
    sentences = [(m.start(), m.group(1), m.group(2)) for m in S7_SENTENCE.finditer(document)]
    targets = [s for s in sentences if s[1] == key]
    if len(targets) != 1:
        raise ReanalysisError(f"S7 document without exactly one target sentence for {key!r}")
    target = targets[0]
    distractors = [s for s in sentences if s is not target]
    winners = [s for s in distractors if s[2] == value]
    if not winners:
        return None
    winner = winners[0]
    dist = lambda s: abs(s[0] - target[0])  # noqa: E731
    area, room = split_place(key)
    shares = lambda s: (split_place(s[1])[0] == area) or (split_place(s[1])[1] == room)  # noqa: E731
    n = len(distractors)
    return {
        "rank": 1 + sum(dist(s) < dist(winner) for s in distractors),
        "nearest": dist(winner) == min(dist(s) for s in distractors),
        "before": winner[0] < target[0],
        "expected_before": sum(s[0] < target[0] for s in distractors) / n,
        "shares_word": shares(winner),
        "expected_shares_word": sum(shares(s) for s in distractors) / n,
        "n_distractors": n,
    }


def weighted_auc(err_conf, err_slot, ok_conf, ok_slot, weights: np.ndarray) -> np.ndarray:
    """AUROC = P(correct confidence > wrong confidence), ties 1/2, for every row of `weights`
    (B x n_slots: how often each slot is drawn); slots index rows into `weights`."""
    err_conf, ok_conf = np.asarray(err_conf, float), np.asarray(ok_conf, float)
    err_slot, ok_slot = np.asarray(err_slot, int), np.asarray(ok_slot, int)
    n_slots = weights.shape[1]
    above = np.zeros((len(err_conf), n_slots))
    for s in range(n_slots):
        ok = ok_conf[ok_slot == s]
        above[:, s] = (ok[None, :] > err_conf[:, None]).sum(1) + 0.5 * (
            ok[None, :] == err_conf[:, None]).sum(1)
    n_ok = np.bincount(ok_slot, minlength=n_slots)
    w_err = weights[:, err_slot]                          # B x E
    num = (w_err * (above @ weights.T).T).sum(1)
    den = w_err.sum(1) * (weights @ n_ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def slot_draws(n_slots: int = 25, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> np.ndarray:
    """reps x n_slots draw counts of a slot bootstrap (row 0 is not special)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_slots, size=(reps, n_slots))
    return np.stack([np.bincount(r, minlength=n_slots) for r in idx]).astype(float)


# ---------------------------------------------------------------- loading
def load_trials(work: Path) -> list[dict]:
    """Every valid f16-f16 / q4_0-q4_0 trial of SOURCES with the frozen verifier's checks,
    the A1 same-line result and (S7 distractor answers) the A4 anatomy."""
    from memcliff.analysis import load_all
    from memcliff.tasks import read_tasks
    from memcliff.verify import check, prompt_document

    rows: list[dict] = []
    for run_id, tasks_dir, jobs in SOURCES:
        run_dir = work / "results" / run_id
        if not run_dir.is_dir():
            raise ReanalysisError(f"{run_dir} not found")
        df = load_all([run_dir], work / tasks_dir).df
        df = df[df["kv"].isin(KVS)]
        if jobs is not None:
            df = df[df["job"].isin(jobs)]
        for (model_id, scenario), part in df.groupby(["model_id", "scenario"], sort=True):
            path = work / tasks_dir / model_id / f"{scenario}.jsonl"
            tasks = {t.key: t for t in read_tasks(path)}
            for r in part.to_dict("records"):
                task = tasks.get(r["task_key"])
                if task is None:
                    raise ReanalysisError(f"task {r['task_key']} is not in {path}")
                doc = prompt_document(task.prompt)
                c = check(scenario=scenario, document=doc, output=r["output"], top2=r["top2"],
                          doc_tokens=int(r["length"]), combo=r["combo"], kv=r["kv"],
                          reliable=None)
                key = question_key(scenario, task.prompt)
                row = {k: r[k] for k in ("run_id", "job", "combo", "model_id", "kv", "scenario",
                                         "length", "depth_idx", "rep")}
                row.update(correct=bool(r["correct"]), refusal=bool(c["refusal"]),
                           extracted=c["extracted"], absent=c["absent"],
                           confidence=c["confidence"], warn=bool(c["warn"]),
                           matched_distractor=bool(r.get("matched_distractor") or False),
                           same_line=same_line_ok(scenario, doc, key, c["extracted"]),
                           anatomy=None)
                if scenario == "S7" and row["matched_distractor"] and c["extracted"]:
                    row["anatomy"] = anatomy(doc, key, c["extracted"])
                rows.append(row)
    return rows


# ---------------------------------------------------------------- the four analyses
def _wrong(r: dict) -> bool:
    return not r["correct"] and not r["refusal"]


def a1_same_line(rows: list[dict]) -> list[dict]:
    out = []
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["scenario"] in ("S6", "S7"):
            groups.setdefault((r["scenario"], r["model_id"], r["kv"]), []).append(r)
    for (scenario, model_id, kv), g in sorted(groups.items()):
        wrong = [r for r in g if _wrong(r)]
        ok = [r for r in g if r["correct"]]
        flagged = lambda r: r["same_line"] is False  # noqa: E731
        out.append({
            "scenario": scenario, "model_id": model_id, "kv": kv, "n": len(g),
            "n_wrong": len(wrong), "n_refusal": sum(r["refusal"] and not r["correct"] for r in g),
            "verifier_caught": sum(r["warn"] for r in wrong),
            "same_line_caught": sum(flagged(r) for r in wrong),
            "either_caught": sum(r["warn"] or flagged(r) for r in wrong),
            "n_correct": len(ok), "verifier_false_alarm": sum(r["warn"] for r in ok),
            "same_line_false_alarm": sum(flagged(r) for r in ok),
        })
    return out


def error_type(r: dict) -> str | None:
    if r["correct"]:
        return None
    if r["refusal"]:
        return "거절"
    if r["scenario"] == "S1":
        return "S1 문장 오답"
    if r["absent"]:
        return "문서에 없는 값"
    if r["scenario"] == "S7" and r["matched_distractor"]:
        return "S7 다른 줄의 값"
    if r["scenario"] == "S6":
        return "S6 문서 속 다른 IP"
    return None                  # an in-document wrong value elsewhere (S2/S3/S3c, S7 other)


def a2_auroc(rows: list[dict], draws: np.ndarray, threshold: float = 0.79) -> tuple[list, list]:
    """(AUROC rows, false-alarm rows). Negatives of a type: correct answers of the scenarios
    where that type occurs, same KV filter."""
    known = [r for r in rows if r["confidence"] is not None]
    for r in known:
        r["slot"] = int(r["depth_idx"]) * 5 + int(r["rep"])
        r["type"] = error_type(r)
    out = []
    for etype in ERROR_TYPES:
        for kv_label, kvs in (("f16", (F16,)), ("q4", (Q4,)), ("둘 다", KVS)):
            errs = [r for r in known if r["type"] == etype and r["kv"] in kvs]
            scen = {r["scenario"] for r in errs}
            oks = [r for r in known if r["correct"] and r["scenario"] in scen and r["kv"] in kvs]
            row = {"type": etype, "kv": kv_label, "n_wrong": len(errs), "n_correct": len(oks),
                   "scenarios": ",".join(sorted(scen)), "auc": None, "ci_low": None,
                   "ci_high": None, "mean_conf_wrong": None, "share_conf_le_thr": None,
                   "unstable": len(errs) < UNSTABLE_BELOW}
            if errs and oks:
                args = ([r["confidence"] for r in errs], [r["slot"] for r in errs],
                        [r["confidence"] for r in oks], [r["slot"] for r in oks])
                point = weighted_auc(*args, np.ones((1, 25)))[0]
                boot = weighted_auc(*args, draws)
                boot = boot[~np.isnan(boot)]
                row.update(auc=float(point), ci_low=float(np.percentile(boot, 2.5)),
                           ci_high=float(np.percentile(boot, 97.5)),
                           mean_conf_wrong=float(np.mean(args[0])),
                           share_conf_le_thr=float(np.mean(np.asarray(args[0]) <= threshold)))
            out.append(row)
    alarms = []
    for kv in KVS:
        ok = [r for r in known if r["correct"] and r["kv"] == kv]
        alarms.append({"kv": kv, "n_correct": len(ok),
                       "share_conf_le_thr": float(np.mean([r["confidence"] <= threshold
                                                           for r in ok])) if ok else None,
                       "median_conf": float(np.median([r["confidence"] for r in ok])) if ok else None})
    return out, alarms


def a3_depth(rows: list[dict]) -> list[dict]:
    out = []
    for label, combo, sources in DEPTH_MODELS:
        keep = {(run, job) for run, job in sources}
        part = [r for r in rows if r["combo"] == combo and r["scenario"] == "S1"
                and (r["run_id"], r["job"]) in keep and int(r["length"]) >= LONG]
        if not part:
            raise ReanalysisError(f"no S1 trials of {combo} at {LONG} tokens or longer")
        for d, depth in enumerate(DEPTHS):
            row = {"model": label, "depth": depth}
            for kv, tag in ((F16, "f16"), (Q4, "q4")):
                cell = [r for r in part if int(r["depth_idx"]) == d and r["kv"] == kv]
                row[f"{tag}_wrong"] = sum(not r["correct"] for r in cell)
                row[f"{tag}_n"] = len(cell)
            out.append(row)
    return out


def a4_anatomy(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(per model x KV summary, f16/q4 same-winner pairs)."""
    out = []
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["anatomy"] is not None:
            groups.setdefault((r["model_id"], r["kv"]), []).append(r["anatomy"])
    for (model_id, kv), g in sorted(groups.items()):
        out.append({
            "model_id": model_id, "kv": kv, "n": len(g),
            "nearest": sum(a["nearest"] for a in g), "expected_nearest": len(g) / 7,
            "mean_rank": float(np.mean([a["rank"] for a in g])),
            "before": sum(a["before"] for a in g),
            "expected_before": sum(a["expected_before"] for a in g),
            "shares_word": sum(a["shares_word"] for a in g),
            "expected_shares_word": sum(a["expected_shares_word"] for a in g),
        })
    by_trial: dict[tuple, dict] = {}
    for r in rows:
        if r["scenario"] == "S7" and r["matched_distractor"]:
            k = (r["model_id"], r["length"], r["depth_idx"], r["rep"])
            by_trial.setdefault(k, {})[r["kv"]] = r["extracted"]
    pairs = []
    for model_id in sorted({k[0] for k in by_trial}):
        both = [v for k, v in by_trial.items() if k[0] == model_id and F16 in v and Q4 in v]
        pairs.append({"model_id": model_id, "both_distractor": len(both),
                      "same_winner": sum(v[F16] == v[Q4] for v in both)})
    return out, pairs


# ---------------------------------------------------------------- output
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run(work: Path, out: Path) -> dict:
    rows = load_trials(work)
    draws = slot_draws()
    result = {"plan": "docs/reanalysis_plan.md", "post_hoc": True, "descriptive": True,
              "n_trials": len(rows)}
    result["a1"] = a1_same_line(rows)
    result["a2"], result["a2_false_alarm"] = a2_auroc(rows, draws)
    result["a3"] = a3_depth(rows)
    result["a4"], result["a4_pairs"] = a4_anatomy(rows)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("a1", "a2", "a2_false_alarm", "a3", "a4", "a4_pairs"):
        _write_csv(out / f"{name}.csv", result[name])
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return result


def report(result: dict) -> list[str]:
    lines = [f"reanalysis (post-hoc, descriptive): {result['n_trials']} trials"]
    lines.append("A1 same-line check: scenario model kv | wrong caught by verifier / same-line / "
                 "either | false alarms on correct (verifier / same-line)")
    for r in result["a1"]:
        lines.append(f"  {r['scenario']} {r['model_id']} {r['kv']}: wrong {r['n_wrong']} | "
                     f"{r['verifier_caught']} / {r['same_line_caught']} / {r['either_caught']} | "
                     f"correct {r['n_correct']}: {r['verifier_false_alarm']} / "
                     f"{r['same_line_false_alarm']}")
    lines.append("A2 AUROC by error type (95 % slot bootstrap), share of wrong with conf <= 0.79")
    for r in result["a2"]:
        if r["auc"] is None:
            lines.append(f"  {r['type']} {r['kv']}: n {r['n_wrong']} (no AUROC)")
            continue
        lines.append(f"  {r['type']} {r['kv']}: n {r['n_wrong']} vs {r['n_correct']}, AUROC "
                     f"{r['auc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], <=0.79 "
                     f"{r['share_conf_le_thr']:.0%}" + (" (unstable)" if r["unstable"] else ""))
    for r in result["a2_false_alarm"]:
        lines.append(f"  correct answers {r['kv']}: {r['n_correct']}, conf <= 0.79 "
                     f"{r['share_conf_le_thr']:.1%}, median {r['median_conf']:.3f}")
    lines.append(f"A3 S1 wrong by depth at >= {LONG} tokens: model depth f16 q4")
    for r in result["a3"]:
        lines.append(f"  {r['model']} {r['depth']}: {r['f16_wrong']}/{r['f16_n']}  "
                     f"{r['q4_wrong']}/{r['q4_n']}")
    lines.append("A4 S7 distractor answers: nearest (expected) | before (expected) | "
                 "shares a key word (expected)")
    for r in result["a4"]:
        lines.append(f"  {r['model_id']} {r['kv']}: n {r['n']} | {r['nearest']} "
                     f"({r['expected_nearest']:.1f}) | {r['before']} ({r['expected_before']:.1f})"
                     f" | {r['shares_word']} ({r['expected_shares_word']:.1f})")
    for r in result["a4_pairs"]:
        lines.append(f"  {r['model_id']}: both KV answered a distractor {r['both_distractor']}, "
                     f"same distractor {r['same_winner']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    try:
        result = run(args.work, args.out or args.work / "analysis" / "reanalysis")
    except (ReanalysisError, OSError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("\n".join(report(result)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
