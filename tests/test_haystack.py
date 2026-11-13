from conftest import WhitespaceTokenizer
from memcliff.haystack import build_document, load_corpus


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


def test_document_starts_at_essay_rep(essays, tok):
    doc = build_document(essays, "NEEDLE X.", 500, 1.0, 2, tok)
    assert doc.startswith(essays[2][:40])
    # rep beyond the number of essays wraps around
    doc = build_document(essays, "NEEDLE X.", 500, 1.0, len(essays) + 1, tok)
    assert doc.startswith(essays[1][:40])


def test_document_deterministic(essays):
    a = build_document(essays, "NEEDLE X.", 700, 0.25, 3, WhitespaceTokenizer())
    b = build_document(essays, "NEEDLE X.", 700, 0.25, 3, WhitespaceTokenizer())
    assert a == b


def test_load_corpus_sorted(tmp_path):
    (tmp_path / "b.txt").write_text("Second essay.", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First essay.", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")
    assert load_corpus(tmp_path) == ["First essay.", "Second essay."]
