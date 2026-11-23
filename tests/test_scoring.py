import pytest

from memcliff.config import Scenario
from memcliff.scoring import (
    REFUSAL_PATTERNS, STOPWORDS, Score, extract_value, levenshtein, normalize, normalize_s3c,
    score,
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


# --- S7h (post-hoc batch 4): S7 with 32-hex values, S3 extraction, distractor flag ----

S7H_ANSWER = "c41d7e0a9b3f5a28e6d0c7b19f4a2e53"
S7H_DISTRACTORS = ("0f3b9a1c5d7e2f4a6b8c0d1e3f5a7b9c", "7e2d4c6b8a0f1e3d5c7b9a2f4e6d8c0b",
                   "a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4", "2c4e6a8b0d1f3e5c7a9b2d4f6e8c0a1b",
                   "5b7d9f1e3c5a7e9d1b3f5c7e9a1d3b5f", "e8f6d4b2a0c9e7d5b3f1a8c6e4d2b0f9",
                   "38a1c9e5f7b3d2a4c6e8f0b1d3a5c7e9")


def test_s7h_correct():
    s = score(Scenario.S7H, S7H_ANSWER,
              f"The access code for the upper gatehouse is {S7H_ANSWER}.",
              distractors=S7H_DISTRACTORS)
    assert s == Score(True, "correct", S7H_ANSWER, 1.0, False)


def test_s7h_answer_in_capitals_is_correct():
    s = score(Scenario.S7H, S7H_ANSWER, f"`{S7H_ANSWER.upper()}`", distractors=S7H_DISTRACTORS)
    assert s == Score(True, "correct", S7H_ANSWER, 1.0, False)


@pytest.mark.parametrize("upper", [False, True])
def test_s7h_answering_a_distractor_value(upper):
    other = S7H_DISTRACTORS[3]
    s = score(Scenario.S7H, S7H_ANSWER, f"It is {other.upper() if upper else other}.",
              distractors=S7H_DISTRACTORS)
    assert not s.correct and s.extracted == other and s.matched_distractor
    assert s.char_match == pytest.approx(1 - levenshtein(other, S7H_ANSWER) / 32)
    assert s.failure == "wrong_value"


def test_s7h_other_hash_is_not_a_distractor():
    other = "d2a3f4b5c6e7d8f9a0b1c2d3e4f5a6b7"
    s = score(Scenario.S7H, S7H_ANSWER, other, distractors=S7H_DISTRACTORS)
    assert not s.correct and s.extracted == other and not s.matched_distractor
    assert s.char_match == pytest.approx(1 - levenshtein(other, S7H_ANSWER) / 32)
    assert s.failure == "wrong_value"


def test_s7h_part_copied_char_match():
    # the first 20 characters only (the longest hex run of >= 8 characters is graded)
    s = score(Scenario.S7H, S7H_ANSWER, S7H_ANSWER[:20], distractors=S7H_DISTRACTORS)
    assert not s.correct and not s.matched_distractor
    assert s.char_match == pytest.approx(20 / 32) and s.failure == "partial"
    # one character wrong
    s = score(Scenario.S7H, S7H_ANSWER, S7H_ANSWER[:-1] + "0", distractors=S7H_DISTRACTORS)
    assert s.char_match == pytest.approx(31 / 32) and s.failure == "partial"
    # a distractor copied with one character wrong is not that distractor
    s = score(Scenario.S7H, S7H_ANSWER, S7H_DISTRACTORS[0][:-1] + "0",
              distractors=S7H_DISTRACTORS)
    assert not s.matched_distractor


def test_s7h_refusal():
    s = score(Scenario.S7H, S7H_ANSWER, "The document does not mention the upper gatehouse.",
              distractors=S7H_DISTRACTORS)
    assert s == Score(False, "refusal", None, None, False)


@pytest.mark.parametrize("output", [
    H, H.upper(), f'The checksum is "{H}".', H[:-1] + "0", H + "abcdef01", H[:20],
    "x" + "a" * 40 + " " + H, "abcdef12 and 3f9a0c1d2e4b", "The value is abc123.", "", "4817305",
])
def test_s7h_extraction_and_grade_equal_s3(output):
    # without distractors S7h is graded exactly as S3
    assert score(Scenario.S7H, H, output) == score(Scenario.S3, H, output)
    assert extract_value(Scenario.S7H, output) == extract_value(Scenario.S3, output)


# --- S8 (post-hoc batch 5): a real SHA256 --------------------------------------------

S8_ANSWER = "9f2c4e6a8b0d1f3e" "5a7c9b2d4f6e8a0c" "1b3d5f7e9a2c4e6b" "8d0f1a3c5e7b9d2f"
S8_SHA1 = "1E2D3C4B5A69788796A5B4C3D2E1F00112233445"
S8_MD5 = "00112233445566778899AABBCCDDEEFF"
S8_IMPHASH = "FFEEDDCCBBAA99887766554433221100"
S8_DISTRACTORS = ("0a1b2c3d4e5f6071" * 4, "f0e1d2c3b4a59687" * 4)


@pytest.mark.parametrize("output", [
    S8_ANSWER, S8_ANSWER.upper(), f"`{S8_ANSWER.upper()}`", f"The SHA256 hash is {S8_ANSWER}.",
    # review focus 2: the value with its "SHA256=", and the whole Hashes field of the line
    f"SHA256={S8_ANSWER.upper()}",
    f"SHA1={S8_SHA1},MD5={S8_MD5},SHA256={S8_ANSWER.upper()},IMPHASH={S8_IMPHASH}",
])
def test_s8_correct_answers(output):
    s = score(Scenario.S8, S8_ANSWER, output, distractors=S8_DISTRACTORS)
    assert s == Score(True, "correct", S8_ANSWER, 1.0, False)


@pytest.mark.parametrize("upper", [False, True])
def test_s8_answering_a_distractor_value(upper):
    other = S8_DISTRACTORS[1]
    s = score(Scenario.S8, S8_ANSWER, f"SHA256={other.upper() if upper else other}",
              distractors=S8_DISTRACTORS)
    assert not s.correct and s.extracted == other and s.matched_distractor
    assert s.char_match == pytest.approx(1 - levenshtein(other, S8_ANSWER) / 64)
    assert s.failure == "wrong_value"


def test_s8_first_32_characters_are_partial():
    # review focus 3: half of the hash copied is a near miss (char_match 0.5)
    s = score(Scenario.S8, S8_ANSWER, S8_ANSWER[:32].upper(), distractors=S8_DISTRACTORS)
    assert s == Score(False, "partial", S8_ANSWER[:32], 0.5, False)


def test_s8_another_64_digit_value():
    other = "0123456789abcdef" * 4
    s = score(Scenario.S8, S8_ANSWER, other, distractors=S8_DISTRACTORS)
    assert not s.correct and s.extracted == other and not s.matched_distractor
    assert s.char_match == pytest.approx(1 - levenshtein(other, S8_ANSWER) / 64)
    assert s.failure == "wrong_value"


def test_s8_refusal():
    s = score(Scenario.S8, S8_ANSWER, "The log does not show that process.",
              distractors=S8_DISTRACTORS)
    assert s == Score(False, "refusal", None, None, False)


def test_s8_extraction():
    # the first run of exactly 64 hex digits, even after a longer or a shorter run
    assert extract_value(Scenario.S8, f"{S8_SHA1} then {S8_ANSWER}") == S8_ANSWER
    assert extract_value(Scenario.S8, f"{S8_ANSWER}00 or {S8_ANSWER}") == S8_ANSWER
    # else the longest run of 8 or more (the first on ties), as S3
    assert extract_value(Scenario.S8, f"{S8_ANSWER}0 and {S8_MD5}") == S8_ANSWER + "0"
    assert extract_value(Scenario.S8, f"{S8_MD5} {S8_SHA1}") == S8_SHA1.lower()
    assert extract_value(Scenario.S8, "abcdef12 and 3f9a0c1d") == "abcdef12"
    assert extract_value(Scenario.S8, "The value is abc123.") is None
    # S3 still takes the first 32-digit run
    assert extract_value(Scenario.S3, f"{S8_ANSWER} {S8_MD5}") == S8_MD5.lower()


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
