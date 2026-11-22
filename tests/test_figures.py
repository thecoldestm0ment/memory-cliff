"""scripts/make_figures.py: inputs read, pooled over task sets and checked; three figures written."""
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

FIELDS = ["run_id", "job", "combo", "kv", "scenario", "length", "k", "n", "rate",
          "n_matched_distractor"]
BATCH3_RUNS = {"run_rep3", "run_rep4", "run_post3"}


def _rows(sources, scenario, k=20, n=25, m=3):
    return [{"run_id": run_id, "job": job, "combo": combo, "kv": kv, "scenario": scenario,
             "length": length, "k": k, "n": n, "rate": k / n, "n_matched_distractor": m}
            for combo, sets in sources.items() for run_id, job in sets
            for kv in (mf.F16, mf.Q4) for length in mf.LENGTHS]


def _fit(combo, kv, gib, doc, **extra):
    return {"combo": combo, "kv": kv, "gpu_gib": gib, "reserve_gib": 1.0, "doc_length": doc, **extra}


def _inputs(tmp_path, drop=lambda r: False):
    ph = tmp_path / "posthoc"
    ph.mkdir()
    rows = [r for r in _rows(mf.S1_SOURCES, "S1") + _rows(mf.S7_SOURCES, "S7") if not drop(r)]
    for name, batch3 in (("success_by_length.csv", False), ("success_by_length_batch3.csv", True)):
        with (ph / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(r for r in rows if (r["run_id"] in BATCH3_RUNS) == batch3)
    ids = [name for src, name in list(mf.S1_STATS.values()) + list(mf.S7_STATS.values())
           if src == "posthoc"]
    for name, ids_here in (("comparisons.csv", ids[:2]), ("comparisons_batch3.csv", ids[2:])):
        with (ph / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["id", "status", "diff", "diff_ci_low", "diff_ci_high"])
            w.writeheader()
            w.writerows({"id": i, "status": "ok", "diff": -0.045, "diff_ci_low": -0.07,
                         "diff_ci_high": -0.021666} for i in ids_here)
    post3 = {"run_id": "run_post3"}
    (ph / "summary.json").write_text(json.dumps({"memory_curves": {"fit_lengths": [
        _fit("C4", mf.F16, 12, 129024, **post3), _fit("C4", mf.Q4, 12, 129024, **post3),
        _fit("C5", mf.F16, 8, 40960, **post3), _fit("C5", mf.F16, 12, 77824, **post3),
        _fit("C5", mf.Q4, 12, 129024, **post3)]}}), encoding="utf-8")
    run1 = tmp_path / "run1_summary.json"
    run1.write_text(json.dumps({
        "fit_lengths": [_fit("C1", mf.F16, 16, 79872), _fit("C1", mf.F16, 12, 47104),
                        _fit("C1", mf.Q4, 12, 129024), _fit("C3", mf.F16, 12, 48128),
                        _fit("C3", mf.Q4, 12, 129024)],
        "exploratory_tests": [{"name": "C1 q4_0-q4_0 vs f16-f16 [S1]", "diff": 0.005,
                               "diff_ci_low": 0.0, "diff_ci_high": 0.015}]}), encoding="utf-8")
    return run1, ph


def test_gemma_12b_sentence_curve_sums_the_three_replication_sets(tmp_path):
    _, ph = _inputs(tmp_path)
    counts = mf.read_counts(ph)
    pooled = mf.pooled(counts, mf.S1_SOURCES["C3"], "C3", mf.F16, "S1")
    assert pooled[129024] == (60, 75, 9)
    assert set(pooled) == set(mf.LENGTHS)


def test_fit_lengths_are_the_12_gib_ones(tmp_path):
    run1, ph = _inputs(tmp_path)
    fits = mf.fit_lengths(json.loads(run1.read_text()), json.loads((ph / "summary.json").read_text()))
    assert fits["C1"] == {mf.F16: 47104, mf.Q4: 129024}
    assert fits["C5"] == {mf.F16: 77824, mf.Q4: 129024}


def test_a_missing_length_is_named_and_main_exits_2(tmp_path, capsys):
    run1, ph = _inputs(tmp_path, drop=lambda r: (r["run_id"], r["kv"], r["length"]) ==
                       ("run_rep4", mf.Q4, 98304))
    with pytest.raises(mf.FigureInputError, match="run_rep4 phase20 C3 q4_0-q4_0 S1 at length"):
        mf.build(run1, ph, tmp_path / "out")
    assert mf.main(["--run1-summary", str(run1), "--posthoc-dir", str(ph),
                    "--out", str(tmp_path / "out")]) == 2
    assert "error: no success rate for run_rep4" in capsys.readouterr().err


def test_a_missing_comparison_is_named(tmp_path):
    run1, ph = _inputs(tmp_path)
    (ph / "comparisons_batch3.csv").write_text("id,status,diff,diff_ci_low,diff_ci_high\n",
                                               encoding="utf-8")
    with pytest.raises(mf.FigureInputError, match="no comparison"):
        mf.build(run1, ph, tmp_path / "out")


@pytest.mark.filterwarnings("ignore:Glyph")      # no Hangul font on the test machine
def test_build_writes_three_figures_as_png_and_svg(tmp_path):
    run1, ph = _inputs(tmp_path)
    with matplotlib.rc_context():
        written = mf.build(run1, ph, tmp_path / "out")
    assert sorted(p.name for p in written) == sorted(
        f"{stem}.{ext}" for stem in ("fig1_fit_12gb", "fig2_sentence", "fig3_similar")
        for ext in ("png", "svg"))
    assert all(p.stat().st_size > 0 for p in written)


def test_number_labels():
    assert mf.pp(-0.045) == "–4.5"
    assert mf.pp(0.005) == "+0.5"
    assert mf.pp(0.0) == "0.0"
    assert mf.k_label(47104) == "47K"
    assert mf.k_label(129024) == "129K"
