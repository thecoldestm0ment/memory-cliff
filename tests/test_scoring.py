import pytest

from memcliff.config import Scenario
from memcliff.scoring import (
    REFUSAL_PATTERNS, STOPWORDS, Score, levenshtein, normalize, normalize_s3c, score,
)

H = "3f9a0c1d2e4b5a6978c0d1e2f3a4b5c6"


# --- brief tests -----------------------------------------------------------

def test_hash_extracted_from_sentence_and_uppercase():
    assert score(Scenario.S3, H, f'The checksum is "{H.upper()}".\n').correct


def test_hash_one_char_wrong_is_partial():
    s = score(Scenario.S3, H, H[:-1] + "0")
    assert not s.correct and s.failure == "partial" and s.char_match == 31/32


def test_number_wrong_and_refusal():
    assert score(Scenario.S2, "4817305", "4817350").failure == "partial"
    assert score(Scenario.S2, "4817305", "The document does not mention it.").failure == "refusal"


def test_sentence_containment():
    assert score(Scenario.S1, "smoked paprika", "It is Smoked Paprika.").correct


def test_lookalike_distractor_flag():
    s = score(Scenario.S4, "4817305", "1234567", distractors=("1234567",))
    assert not s.correct and s.matched_distractor


# --- normalization ---------------------------------------------------------

def test_normalize_strips_quotes_periods_and_collapses_space():
    assert normalize('  “Smoked\n\n  PAPRIKA.”  ') == "smoked paprika"
    assert normalize("'..Hello   World..'") == "hello world"
    assert normalize("‘x’") == "x"
    assert normalize("") == ""


def test_curly_quoted_sentence_is_correct():
    assert score(Scenario.S1, "smoked paprika", "“Smoked   Paprika”").correct


# --- S1 ------------------------------------------------------------------

def test_s1_wrong_value():
    s = score(Scenario.S1, "smoked paprika", "It is sweet basil.")
    assert s == Score(False, "wrong_value", None, None, False)


@pytest.mark.parametrize("out", ["", "   ", "I don't know.", "The text does not mention it.",
                                 "Not specified in the document.", "UNKNOWN"])
def test_s1_refusal(out):
    s = score(Scenario.S1, "smoked paprika", out)
    assert s.failure == "refusal" and s.char_match is None and s.extracted is None


def test_s1_correct_score_fields():
    s = score(Scenario.S1, "smoked paprika", "smoked paprika")
    assert s == Score(True, "correct", None, None, False)


# --- S2 / S4 number extraction -----------------------------------------

def test_number_extracted_from_sentence():
    s = score(Scenario.S2, "4817305", "The number is 4817305.")
    assert s.correct and s.extracted == "4817305" and s.char_match == 1.0


def test_eight_digit_run_is_not_exact_but_graded_by_fallback():
    s = score(Scenario.S2, "4817305", "48173055")
    assert not s.correct and s.extracted == "48173055"
    assert s.char_match == pytest.approx(6/7) and s.failure == "partial"


def test_eight_digit_run_skipped_for_later_seven():
    s = score(Scenario.S2, "4817305", "Maybe 48173055 or 4817305")
    assert s.correct and s.extracted == "4817305"


def test_first_seven_digit_run_wins():
    s = score(Scenario.S2, "4817305", "1111111 then 4817305")
    assert not s.correct and s.extracted == "1111111"


def test_number_wrong_value_low_char_match():
    s = score(Scenario.S2, "4817305", "9999999")
    assert s.failure == "wrong_value" and s.char_match == 0.0


def test_number_partial_threshold():
    # 4 of 7 positions match -> 0.571 >= 0.5 -> partial
    s = score(Scenario.S2, "4817305", "4817999")
    assert s.char_match == pytest.approx(4/7) and s.failure == "partial"
    # 3 of 7 -> wrong_value
    s = score(Scenario.S2, "4817305", "4819999")
    assert s.char_match == pytest.approx(3/7) and s.failure == "wrong_value"


def test_s2_ignores_refusal_words_when_number_present():
    s = score(Scenario.S2, "4817305", "Not found, but maybe 4817305")
    assert s.correct


def test_s4_distractor_not_flagged_when_other_value():
    s = score(Scenario.S4, "4817305", "7654321", distractors=("1234567",))
    assert not s.matched_distractor and s.failure == "wrong_value"


def test_s4_correct_not_flagged():
    s = score(Scenario.S4, "4817305", "server-0042: 4817305", distractors=("1234567",))
    assert s.correct and not s.matched_distractor


def test_s4_server_name_digits_not_seven():
    # "server-0042" has 4 digits, not extracted
    s = score(Scenario.S4, "4817305", "server-0042", distractors=("1234567",))
    assert s.failure == "refusal" and not s.matched_distractor


def test_distractor_flag_false_for_other_scenarios():
    s = score(Scenario.S2, "4817305", "1234567", distractors=("1234567",))
    assert not s.matched_distractor


@pytest.mark.parametrize("scenario, answer, output", [
    (Scenario.S1, "smoked paprika", "white miso"),
    (Scenario.S3, H, "0" * 32),
    (Scenario.S3C, "the river runs", "the hill sleeps"),
    (Scenario.S6, "192.0.2.7", "198.51.100.9"),
])
def test_distractor_flag_false_for_the_other_scenarios_with_a_listed_value(
        scenario, answer, output):
    # only S4 and S7 flag a distractor, even when the wrong output is in the list
    s = score(scenario, answer, output, distractors=(output,))
    assert not s.correct and not s.matched_distractor


# --- S7 multi-key (post-hoc): S2 extraction, S4 distractor flag -----------

S7_DISTRACTORS = ("8657671", "6499204", "4399517", "6693276", "7503203", "6278127", "4934532")


def test_s7_correct():
    s = score(Scenario.S7, "3734520", "The access code for the upper gatehouse is 3734520.",
              distractors=S7_DISTRACTORS)
    assert s == Score(True, "correct", "3734520", 1.0, False)


def test_s7_answering_a_distractor_value():
    s = score(Scenario.S7, "3734520", "6,693,276", distractors=S7_DISTRACTORS)
    assert not s.correct and s.extracted == "6693276" and s.matched_distractor
    assert s.failure == "wrong_value"


def test_s7_other_wrong_value_is_not_a_distractor():
    s = score(Scenario.S7, "3734520", "3734529", distractors=S7_DISTRACTORS)
    assert not s.correct and not s.matched_distractor
    assert s.failure == "partial" and s.char_match == pytest.approx(6 / 7)


def test_s7_refusal():
    s = score(Scenario.S7, "3734520", "The document does not mention the upper gatehouse.",
              distractors=S7_DISTRACTORS)
    assert s == Score(False, "refusal", None, None, False)


@pytest.mark.parametrize("output", [
    "4817305", "The code is 4,817,305.", "481-7305", "48173055", "Maybe 48173055 or 4817305",
    "1111111 then 4817305", "4817999", "9999999", "no number here", "", "12345", "4817 305",
])
def test_s7_extraction_and_grade_equal_s2(output):
    # without distractors S7 is graded exactly as S2
    assert score(Scenario.S7, "4817305", output) == score(Scenario.S2, "4817305", output)


# --- S3 hash extraction ------------------------------------------------

def test_hash_40_char_run_falls_back_to_longest():
    out = H + "abcdef01"  # 40-char hex run
    s = score(Scenario.S3, H, out)
    assert not s.correct and s.extracted == out
    assert s.char_match == pytest.approx(1 - 8/32) and s.failure == "partial"


def test_hash_32_preferred_over_longer_run():
    s = score(Scenario.S3, H, "x" + "a" * 40 + " " + H)
    assert s.correct and s.extracted == H


def test_hash_short_run_below_8_not_extracted():
    s = score(Scenario.S3, H, "The value is abc123.")
    assert s.extracted is None and s.failure == "refusal"


def test_hash_longest_run_fallback():
    s = score(Scenario.S3, H, "abcdef12 and 3f9a0c1d2e4b")
    assert s.extracted == "3f9a0c1d2e4b"
    assert s.char_match == pytest.approx(12/32) and s.failure == "wrong_value"


def test_hash_truncated_partial():
    s = score(Scenario.S3, H, H[:20])
    assert s.char_match == pytest.approx(20/32) and s.failure == "partial"


# --- S3c -----------------------------------------------------------------

P = "copper lantern drifts above quiet harbor"


def test_s3c_containment_correct():
    s = score(Scenario.S3C, P, 'The phrase is "Copper lantern drifts above quiet harbor."')
    assert s.correct and s.failure == "correct" and s.char_match == 1.0


def test_s3c_partial_word_match():
    s = score(Scenario.S3C, P, "copper lantern drifts above silent bay")
    assert not s.correct and s.char_match == pytest.approx(4/6) and s.failure == "partial"
    assert s.extracted == "copper lantern drifts above silent bay"


def test_s3c_wrong_value():
    s = score(Scenario.S3C, P, "a copper teapot sings loudly")
    assert s.failure == "wrong_value" and s.char_match == pytest.approx(1/6)


def test_s3c_no_answer_content_is_refusal():
    s = score(Scenario.S3C, P, "red balloon floats over the city")
    assert s.failure == "refusal" and s.extracted is None and s.char_match is None


def test_s3c_refusal():
    s = score(Scenario.S3C, P, "I cannot find that phrase.")
    assert s.failure == "refusal" and s.extracted is None and s.char_match is None


# --- S6 IPv4 -------------------------------------------------------------

def test_ip_correct_with_trailing_period():
    s = score(Scenario.S6, "192.0.2.17", "The address was 192.0.2.17.")
    assert s.correct and s.extracted == "192.0.2.17"


def test_ip_partial():
    s = score(Scenario.S6, "192.0.2.17", "192.0.2.71")
    assert s.char_match == pytest.approx(8/10) and s.failure == "partial"


def test_ip_inside_longer_dotted_string_not_extracted():
    s = score(Scenario.S6, "192.0.2.17", "version 10.192.0.2.17")
    assert s.extracted is None and s.failure == "refusal"


def test_ip_first_wins():
    s = score(Scenario.S6, "192.0.2.17", "198.51.100.4 and 192.0.2.17")
    assert s.extracted == "198.51.100.4" and not s.correct


# --- constants -------------------------------------------------------------

def test_refusal_patterns_constant():
    assert "not mentioned" in REFUSAL_PATTERNS and "i don't know" in REFUSAL_PATTERNS
    assert len(REFUSAL_PATTERNS) == 15


# --- fix round 1: alignment-based char_match ------------------------------

def test_levenshtein():
    assert levenshtein("", "abc") == 3
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("abc", "abc") == 0


def test_hash_one_char_deleted_is_partial():
    s = score(Scenario.S3, H, f"It is {H[:10] + H[11:]}.")
    assert s.char_match == pytest.approx(31/32) and s.failure == "partial"


def test_hash_one_char_inserted_in_backticks_is_partial():
    s = score(Scenario.S3, H, f"`{H[:10] + 'a' + H[10:]}`")
    assert s.char_match == pytest.approx(31/32) and s.failure == "partial"


def test_number_dropped_digit_falls_back_and_is_partial():
    s = score(Scenario.S2, "4817305", "The number is 481735.")
    assert s.extracted == "481735"
    assert s.char_match == pytest.approx(6/7) and s.failure == "partial"


def test_number_doubled_digit_is_partial():
    s = score(Scenario.S4, "4817305", "48817305")
    assert s.char_match == pytest.approx(6/7) and s.failure == "partial"


def test_number_fallback_bounds():
    assert score(Scenario.S2, "4817305", "4817").failure == "refusal"
    assert score(Scenario.S2, "4817305", "4817305123").failure == "refusal"


def test_ip_char_match_is_levenshtein():
    s = score(Scenario.S6, "192.0.2.17", "192.0.2.1")
    assert s.char_match == pytest.approx(9/10) and s.failure == "partial"


def test_char_match_floors_at_zero():
    s = score(Scenario.S3, H, "a" * 8)
    assert s.char_match >= 0.0 and s.failure == "wrong_value"


# --- fix round 1: separated numbers ------------------------------------------

@pytest.mark.parametrize("out", ["The number is 4,817,305.", "481-7305", "481 7305",
                                 "4 817 305"])
def test_separated_numbers_are_collapsed(out):
    s = score(Scenario.S2, "4817305", out)
    assert s.correct and s.extracted == "4817305"


def test_separator_collapse_does_not_swallow_neighbouring_numbers():
    assert score(Scenario.S4, "4817305", "server-0042 4817305").correct
    assert score(Scenario.S2, "4817305", "page 12 4817305").correct
    # comma + space is two characters, not a join
    assert score(Scenario.S2, "4817305", "1234567, 4817305").extracted == "1234567"


# --- fix round 1: S3c -------------------------------------------------------

def test_s3c_lead_in_near_miss_is_partial():
    s = score(Scenario.S3C, P, "The phrase is: copper lantern drifts above silent harbor")
    assert s.char_match == pytest.approx(5/6) and s.failure == "partial"


def test_s3c_hedge_with_near_miss_is_partial_not_refusal():
    s = score(Scenario.S3C, P,
              "I cannot find it exactly, but it may be copper lantern drifts above silent harbor")
    assert s.failure == "partial" and s.char_match == pytest.approx(5/6)


def test_s3c_hedge_with_exact_phrase_is_correct():
    assert score(Scenario.S3C, P, f"I cannot find it, but maybe {P}?").correct


def test_s3c_pure_refusal():
    s = score(Scenario.S3C, P, "The document does not mention any such phrase.")
    assert s.failure == "refusal" and s.extracted is None


def test_s3c_stopword_only_overlap_is_refusal():
    assert score(Scenario.S3C, P, "I don't know what is above.").failure == "refusal"


@pytest.mark.parametrize("out", ["**Copper lantern** drifts, above quiet harbor!",
                                 "`copper lantern drifts above quiet harbor`",
                                 "(copper) [lantern] drifts; above: quiet? harbor"])
def test_s3c_inner_punctuation_and_markdown_is_correct(out):
    assert score(Scenario.S3C, P, out).correct


def test_s3c_normalize():
    assert normalize_s3c('**Copper**, "lantern"; (drifts)!') == "copper lantern drifts"
    assert "above" in STOPWORDS and "copper" not in STOPWORDS
