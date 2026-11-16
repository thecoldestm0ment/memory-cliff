from conftest import WhitespaceTokenizer
from memcliff.config import DEPTHS, REPS
from memcliff.haystack import build_document, load_corpus, slot_start


def test_document_length_and_position(essays, tok):
    doc = build_document(essays, "NEEDLE SENTENCE HERE.", 2000, 0.5, 0, tok)
    assert abs(len(tok.tokenize(doc)) - 2000) <= 16
    pos = len(tok.tokenize(doc[:doc.index("NEEDLE")])) / 2000
    assert 0.45 <= pos <= 0.55


def test_depth_zero_and_one(essays, tok):
    assert build_document(essays, "NEEDLE X.", 1000, 0.0, 0, tok).startswith("NEEDLE X.")
    assert build_document(essays, "NEEDLE X.", 1000, 1.0, 0, tok).rstrip().endswith("NEEDLE X.")


def test_needle_appears_once_at_each_depth(essays, tok):
    for depth in (0.0, 0.25, 0.5, 0.75, 1.0):
        doc = build_document(essays, "NEEDLE X.", 800, depth, 1, tok)
        assert doc.count("NEEDLE") == 1
        assert abs(len(tok.tokenize(doc)) - 800) <= 16
        pos = len(tok.tokenize(doc[:doc.index("NEEDLE")])) / 800
        assert abs(pos - depth) <= 0.05


def test_document_starts_at_source_start(essays, tok):
    doc = build_document(essays, "NEEDLE X.", 500, 1.0, 2, tok)
    assert doc.startswith(essays[2][:40])
    # a start beyond the number of essays wraps around
    doc = build_document(essays, "NEEDLE X.", 500, 1.0, len(essays) + 1, tok)
    assert doc.startswith(essays[1][:40])


def test_slot_start_distinct_and_spread():
    # 49 essays: the 25 slots (depth_idx * REPS + rep) start at 25 different essays, in
    # slot order, spread over the whole corpus (not the first 25 essays)
    starts = [slot_start(d, r, 49) for d in range(len(DEPTHS)) for r in range(REPS)]
    assert len(set(starts)) == 25
    assert starts[0] == 0 and starts == sorted(starts) and starts[-1] == 47
    assert starts == [s * 49 // 25 for s in range(25)]
    assert slot_start(1, 2, 49) == 13 and slot_start(0, 2, 49) == 3


def test_document_deterministic(essays):
    a = build_document(essays, "NEEDLE X.", 700, 0.25, 3, WhitespaceTokenizer())
    b = build_document(essays, "NEEDLE X.", 700, 0.25, 3, WhitespaceTokenizer())
    assert a == b


def test_load_corpus_sorted(tmp_path):
    (tmp_path / "b.txt").write_text("Second essay.", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First essay.", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")
    assert load_corpus(tmp_path) == ["First essay.", "Second essay."]
