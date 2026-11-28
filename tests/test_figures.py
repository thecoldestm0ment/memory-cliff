"""scripts/make_figures.py: inputs read, pooled and checked; the ten figures written."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
_spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

POSTHOC_FIELDS = ["run_id", "job", "combo", "kv", "scenario", "length", "k", "n", "rate",
                  "n_matched_distractor"]
BATCH3_RUNS = {"run_rep3", "run_rep4", "run_post3"}
STEMS = ("fig1_memory", "fig2_registered", "fig3_effects", "fig4_sentence", "fig5_depth",
         "fig6_similar", "fig7_speed", "fig8_verifier", "fig10_reallog", "fig11_k8v4")
REALLOG_FILE = {"run_post5": "success_by_length_batch5.csv", "run1": "reference_by_length_batch5.csv",
                "run_post4": "reference_by_length_batch5.csv", "run_post6": "success_by_length_batch6.csv"}
KV_SIZES = {mf.F16: (8192, 480), mf.K8V4: (3328, 195), mf.Q4: (2304, 135)}


def _kv_log(full, swa):
    """The two llama_kv_cache size lines of one Gemma 3 server start (global, sliding window)."""
    return (f"0.01.726 I llama_kv_cache: size = {full:.2f} MiB (131072 cells,   8 layers,  1/1 seqs)\n"
            f"0.01.734 I llama_kv_cache: size = {swa:7.2f} MiB (  1536 cells,  40 layers,  1/1 seqs)\n")


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def _fit(combo, kv, gib, doc, **extra):
    return {"combo": combo, "kv": kv, "gpu_gib": gib, "reserve_gib": 1.0, "doc_length": doc, **extra}


def _effect_names(source):
    keys = list(mf.S1_STATS.values()) + list(mf.S7_STATS.values()) + [
        key for cells in mf.EFFECT_GRID.values() for key in cells.values()]
    return sorted({name for src, name in keys if src == source})


def _point(warn, recall):
    return {"warn": warn, "warn_ci": (warn - 0.02, warn + 0.02), "recall": recall,
            "recall_ci": (recall - 0.1, recall + 0.1), "n_target": 100, "n_caught": int(recall * 100)}


VERIFIER = {"S1": _point(0.245, 0.65), "S7": _point(0.02, 0.08),
            "confidence": {mf.CONFIDENCE_GROUPS[0]: [0.9, 0.95, 0.99],
                           mf.CONFIDENCE_GROUPS[1]: [0.5, 0.7], mf.CONFIDENCE_GROUPS[2]: []}}
DEPTH = {(combo, kv): {(length, d): (d % 2, 5) for length in mf.LENGTHS
                       for d in range(len(mf.DEPTH_LABELS))}
         for _, combo, kv, _ in mf.DEPTH_SOURCES}


def _work(tmp_path, drop=lambda r: False, memory_lines=None):
    """A minimal analysis folder with every input build() reads."""
    w = tmp_path / "work"
    # post-hoc success rates
    rows = []
    for scenario, sources in (("S1", mf.S1_SOURCES), ("S7", mf.S7_SOURCES)):
        for combo, sets in sources.items():
            for run_id, job in sets:
                for kv in (mf.F16, mf.Q4):
                    rows += [{"run_id": run_id, "job": job, "combo": combo, "kv": kv,
                              "scenario": scenario, "length": length, "k": 20, "n": 25,
                              "rate": 0.8, "n_matched_distractor": 3} for length in mf.LENGTHS]
    rows = [r for r in rows if not drop(r)]
    ph = w / "analysis" / "posthoc"
    _write_csv(ph / "success_by_length.csv", POSTHOC_FIELDS,
               [r for r in rows if r["run_id"] not in BATCH3_RUNS])
    _write_csv(ph / "success_by_length_batch3.csv", POSTHOC_FIELDS,
               [r for r in rows if r["run_id"] in BATCH3_RUNS])
    names = _effect_names("posthoc")
    comp = ["id", "status", "diff", "diff_ci_low", "diff_ci_high", "holm_p"]
    _write_csv(ph / "comparisons.csv", comp, [
        {"id": i, "status": "ok", "diff": -0.065, "diff_ci_low": -0.105, "diff_ci_high": -0.03,
         "holm_p": 0.0176} for i in names[:3]])
    _write_csv(ph / "comparisons_batch3.csv", comp, [
        {"id": i, "status": "ok", "diff": -0.01, "diff_ci_low": -0.03, "diff_ci_high": 0.01,
         "holm_p": ""} for i in names[3:]])
    post3 = {"run_id": "run_post3"}
    (ph / "summary.json").write_text(json.dumps({"memory_curves": {"fit_lengths": [
        _fit("C4", mf.F16, 12, 129024, **post3), _fit("C4", mf.Q4, 12, 129024, **post3),
        _fit("C5", mf.F16, 8, 40960, **post3), _fit("C5", mf.F16, 12, 77824, **post3),
        _fit("C5", mf.Q4, 12, 129024, **post3)]}}), encoding="utf-8")
    # batches 5-6: the success tables, K8V4's comparisons and the servers' KV buffers
    sides = {(run_id, job, combo, mf.F16, task)
             for _, combo, tasks in mf.REALLOG_PANELS for task, run_id, job in tasks}
    sides |= {(run_id, job, "C3", kv, scenario)
              for _, scenario, sources, _ in mf.K8V4_PANELS for kv, (run_id, job) in sources.items()}
    real = [{"run_id": r, "job": j, "combo": c, "kv": kv, "scenario": s, "length": length,
             "k": 20, "n": 25, "rate": 0.8, "n_matched_distractor": 4 if s == "S8" else 0}
            for r, j, c, kv, s in sorted(sides) for length in mf.LENGTHS]
    real = [r for r in real if not drop(r)]
    for name in mf.REALLOG_COUNT_FILES:
        _write_csv(ph / name, POSTHOC_FIELDS, [r for r in real if REALLOG_FILE[r["run_id"]] == name])
    _write_csv(ph / "comparisons_batch6.csv", comp, [
        {"id": i, "status": "ok", "diff": 0.075, "diff_ci_low": 0.03, "diff_ci_high": 0.13,
         "holm_p": 0.0195} if "_q4_" in i else
        {"id": i, "status": "ok", "diff": -0.02, "diff_ci_low": -0.04, "diff_ci_high": -0.005,
         "holm_p": 0.25} for *_, ids in mf.K8V4_PANELS for i in ids])
    for kv, (run_id, job) in mf.KV_BUFFER_LOGS.items():
        log = w / "results" / run_id / job / "server_logs" / f"C3_{kv}_ctx131072.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("I llama_context: n_ctx_seq = 131072\n" + _kv_log(*KV_SIZES[kv]),
                       encoding="utf-8")
    # run1
    r1 = w / "analysis" / "run1"
    r1.mkdir(parents=True)
    tests = [{"name": n, "diff": 0.005, "diff_ci_low": 0.0, "diff_ci_high": 0.015}
             for n in _effect_names("run1")]
    speed = [{"combo": c, "kv": kv, "predicted_per_second": 50.0 - 10 * j,
              "prompt_per_second": 3900.0} for c, _ in mf.SPEED_COMBOS
             for j, kv in enumerate((mf.F16, mf.Q8, mf.Q4))]
    (r1 / "summary.json").write_text(json.dumps({
        "fit_lengths": [_fit("C1", mf.F16, 16, 79872), _fit("C1", mf.F16, 12, 47104),
                        _fit("C1", mf.Q4, 12, 129024), _fit("C3", mf.F16, 12, 48128),
                        _fit("C3", mf.Q4, 12, 129024)],
        "confirmatory": {"tests": [{"name": "H2", "diff": 0.0, "diff_ci_low": -0.008,
                                    "diff_ci_high": 0.008, "p_holm": 1.0}]},
        "exploratory_tests": tests, "speed": {"overall": speed}}), encoding="utf-8")
    kvs = {mf.F16, mf.Q8, mf.Q4, mf.KONLY, mf.VONLY, mf.K8V4}
    _write_csv(r1 / "success_by_length.csv",
               ["combo", "kv", "scenario", "length", "k", "n", "rate", "ci_low", "ci_high"],
               [{"combo": "C1", "kv": kv, "scenario": sc, "length": length, "k": 24, "n": 25,
                 "rate": 0.96, "ci_low": 0.8, "ci_high": 0.99}
                for kv in kvs for sc in ("S1", "S2", "S3", "S3c", "S6") for length in mf.LENGTHS])
    # verifier
    vfields = ["data", "group_by", "group", "role", "warn_rate", "warn_rate_lo", "warn_rate_hi",
               "recall", "recall_lo", "recall_hi", "n_target", "n_caught"]
    vrow = {"warn_rate": 0.13, "warn_rate_lo": 0.11, "warn_rate_hi": 0.15, "recall": 0.39,
            "recall_lo": 0.32, "recall_hi": 0.47, "n_target": 282, "n_caught": 111}
    _write_csv(w / "analysis" / "verify" / "metrics.csv", vfields, [
        {"data": d, "group_by": gb, "group": g, "role": role, **vrow}
        for d, gb, g in (("test", "all", "all"), ("test", "model", "llama31-8b-q4km"),
                         ("test", "model", "gemma3-12b-q4km"), ("reference", "all", "all"))
        for role in ("primary", "secondary")])
    # memory curves
    for combo, run_id in mf.MEMORY_RUN.items():
        path = w / "results" / run_id / "memory" / f"{combo}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = memory_lines or [
            {"kv": kv, "ctx": ctx, "status": "ok", "long_status": "ok",
             "peak_mib": 4000 + ctx / 20, "idle_mib": 2} for kv in (mf.F16, mf.Q4)
            for ctx in (4096, 34816, 131072)]
        path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return w


def test_gemma_12b_sentence_curve_sums_the_three_replication_sets(tmp_path):
    w = _work(tmp_path)
    counts = mf.read_counts(w / "analysis" / "posthoc")
    pooled = mf.pooled(counts, mf.S1_SOURCES["C3"], "C3", mf.F16, "S1")
    assert pooled[129024] == (60, 75, 9)
    assert set(pooled) == set(mf.LENGTHS)


def test_fit_lengths_are_the_12_gib_ones(tmp_path):
    w = _work(tmp_path)
    fits = mf.fit_lengths(json.loads((w / "analysis/run1/summary.json").read_text()),
                          json.loads((w / "analysis/posthoc/summary.json").read_text()))
    assert fits["C1"] == {mf.F16: 47104, mf.Q4: 129024}
    assert fits["C5"] == {mf.F16: 77824, mf.Q4: 129024}


def test_memory_curves_keep_out_of_memory_points_and_drop_failed_ones(tmp_path):
    lines = [{"kv": mf.F16, "ctx": 4096, "status": "ok", "long_status": "ok", "peak_mib": 5122,
              "idle_mib": 2},
             {"kv": mf.F16, "ctx": 131072, "status": "oom", "peak_mib": None, "idle_mib": 2},
             {"kv": mf.Q4, "ctx": 4096, "status": "ok", "long_status": "ok", "peak_mib": 4098,
              "idle_mib": 2},
             {"kv": mf.Q4, "ctx": 65536, "status": "error", "peak_mib": 1, "idle_mib": 0},
             {"kv": mf.Q8, "ctx": 4096, "status": "ok", "peak_mib": 1, "idle_mib": 0}]
    w = _work(tmp_path, memory_lines=lines)
    memory = mf.read_memory(w / "results")
    assert memory["C1"][mf.F16] == [(4096, 5.0), (131072, None)]
    assert memory["C1"][mf.Q4] == [(4096, 4.0)]


def test_stats_carry_the_corrected_p_only_where_there_is_one(tmp_path):
    w = _work(tmp_path)
    stats = mf.read_stats(json.loads((w / "analysis/run1/summary.json").read_text()),
                          w / "analysis" / "posthoc")
    assert stats[("confirmatory", "H2")][3] == 1.0
    assert all(stats[("run1", n)][3] is None for n in _effect_names("run1"))
    first = _effect_names("posthoc")[0]
    assert stats[("posthoc", first)] == (-0.065, -0.105, -0.03, 0.0176)


def test_verify_points_are_the_primary_rows(tmp_path):
    w = _work(tmp_path)
    points = mf.read_verify_points(w / "analysis" / "verify")
    assert set(points) == {"test_all", "test_C1", "test_C3", "reference_all"}
    assert points["test_all"]["n_caught"] == 111
    assert points["test_all"]["recall_ci"] == (0.32, 0.47)


def test_a_missing_length_is_named_and_main_exits_2(tmp_path, capsys, monkeypatch):
    w = _work(tmp_path, drop=lambda r: (r["run_id"], r["kv"], r["length"]) ==
              ("run_rep4", mf.Q4, 98304))
    with pytest.raises(mf.FigureInputError, match="run_rep4 phase20 C3 q4_0-q4_0 S1 at length"):
        mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)
    monkeypatch.setattr(mf, "verifier_details", lambda work: VERIFIER)
    monkeypatch.setattr(mf, "depth_grids", lambda work: DEPTH)
    assert mf.main(["--work", str(w), "--out", str(tmp_path / "out")]) == 2
    assert "error: no success rate for run_rep4" in capsys.readouterr().err


def test_a_missing_input_file_is_named(tmp_path):
    w = _work(tmp_path)
    (w / "analysis" / "verify" / "metrics.csv").unlink()
    with pytest.raises(mf.FigureInputError, match="metrics.csv not found"):
        mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)


def test_kv_buffer_adds_the_sliding_window_cache_and_checks_every_start(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(_kv_log(3328, 195) * 2, encoding="utf-8")        # restarted, the same sizes
    assert mf.read_kv_buffer(log) == 3523.0
    log.write_text(_kv_log(3328, 195) + _kv_log(2304, 135), encoding="utf-8")
    with pytest.raises(mf.FigureInputError, match="different KV buffers"):
        mf.read_kv_buffer(log)
    log.write_text(_kv_log(3328, 195).splitlines()[1] + "\n", encoding="utf-8")
    with pytest.raises(mf.FigureInputError, match="1536-cell KV cache before"):
        mf.read_kv_buffer(log)
    log.write_text("I llama_context: n_ctx_seq = 131072\n", encoding="utf-8")
    with pytest.raises(mf.FigureInputError, match="no 131072-cell"):
        mf.read_kv_buffer(log)


def test_real_log_figures_read_batches_5_and_6(tmp_path):
    w = _work(tmp_path)
    counts = mf.read_counts(w / "analysis" / "posthoc", mf.REALLOG_COUNT_FILES)
    assert mf.pooled(counts, (("run_post4", "phase21"),), "C3", mf.F16, "S7h")[129024] == (20, 25, 0)
    assert mf.pooled(counts, (("run_post6", "phase28"),), "C3", mf.K8V4, "S8")[2048] == (20, 25, 4)
    assert mf.pooled(counts, (("run1", "phase1"),), "C1", mf.F16, "S3")[2048] == (20, 25, 0)
    stats = mf.read_comparisons(w / "analysis" / "posthoc" / "comparisons_batch6.csv")
    assert stats["gemma_k8v4_vs_q4_S8"] == (0.075, 0.03, 0.13, 0.0195)
    assert stats["gemma_k8v4_vs_f16_S6"][3] == 0.25


def test_a_missing_batch_6_input_is_named(tmp_path):
    w = _work(tmp_path / "a", drop=lambda r: (r["run_id"], r["length"]) == ("run_post6", 65536))
    with pytest.raises(mf.FigureInputError, match=r"run_post6 phase28 C3 q8_0-q4_0 S8 at length\(s\) 65536"):
        mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)
    w = _work(tmp_path / "b")
    path = w / "analysis" / "posthoc" / "comparisons_batch6.csv"
    path.write_text("".join(line for line in path.read_text(encoding="utf-8").splitlines(True)
                            if not line.startswith("gemma_k8v4_vs_f16_S6")), encoding="utf-8")
    with pytest.raises(mf.FigureInputError, match="no comparison gemma_k8v4_vs_f16_S6"):
        mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)
    w = _work(tmp_path / "c")
    (w / "results" / "run_post6" / "phase28" / "server_logs" / "C3_q8_0-q4_0_ctx131072.log").unlink()
    with pytest.raises(mf.FigureInputError, match="C3_q8_0-q4_0_ctx131072.log not found"):
        mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)


@pytest.mark.filterwarnings("ignore:Glyph")      # no Hangul font on the test machine
def test_build_writes_ten_figures_as_pdf_svg_and_png(tmp_path):
    w = _work(tmp_path)
    with matplotlib.rc_context():
        written = mf.build(w, tmp_path / "out", verifier=VERIFIER, depth=DEPTH)
    assert sorted(p.name for p in written) == sorted(
        f"{stem}.{ext}" for stem in STEMS for ext in ("pdf", "svg", "png"))
    assert all(p.stat().st_size > 0 for p in written)


@pytest.mark.filterwarnings("ignore:Glyph")
def test_a_depth_grid_without_a_cell_is_named(tmp_path):
    grids = {k: dict(v) for k, v in DEPTH.items()}
    del grids[("C3", mf.Q4)][(129024, 2)]
    with matplotlib.rc_context(), pytest.raises(mf.FigureInputError,
                                                match="C3 q4_0-q4_0 at 129024, depth 2"):
        mf.figure_depth(grids, tmp_path / "depth")


def test_every_grid_cell_names_a_known_needle():
    needles = {scenario for _, scenario in mf.EFFECT_COLS}
    assert all(set(cells) <= needles for cells in mf.EFFECT_GRID.values())
    assert set(mf.EFFECT_GRID) == {combo for combo, _ in mf.MODELS}


def test_number_labels():
    assert mf.pp(-0.045) == "–4.5"
    assert mf.pp(0.005) == "+0.5"
    assert mf.pp(0.0) == "0.0"
    assert mf.k_label(47104) == "47K"
    assert mf.k_label(129024) == "129K"
