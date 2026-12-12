"""Quran detection, classification and decisions. Ported from the notebook's regression tests
(cell 37). Test 1 is corrected (audit D5) WITHOUT changing the matcher or the classifier."""

import pytest

from arabic_ocr.core.exceptions import ValidationError
from arabic_ocr.domain.enums import QuranClass
from arabic_ocr.domain.quran.classifier import (
    ActiveDecision,
    annotate,
    expectation_for,
    normalize_decision,
    quran_class,
)
from arabic_ocr.domain.quran.matcher import detect_quran
from arabic_ocr.pipelines.config import QuranConfig

CFG = QuranConfig()


def det(qi, text):
    return detect_quran(qi, text, CFG)


def cls(r, decision=""):
    return quran_class(r, decision, CFG)


def test_1_ambiguous_verse_inside_brackets_is_uncertain_not_confirmed(qi):
    """D5: 'الحمد لله رب العالمين' also ends 10:10, 39:75 and 40:65, so the verified matcher reports
    `ambiguous` -> UNCERTAIN. The notebook test expected CONFIRMED; the expectation was wrong."""
    recs, _ = det(qi, "﴿الحمد لله رب العالمين﴾")
    assert len(recs) == 1 and recs[0]["status"] == "ambiguous"
    assert cls(recs[0]) == QuranClass.UNCERTAIN
    locations = [recs[0]["ayahs"]] + [a["ayahs"] for a in recs[0]["alternatives"]]
    assert ["1:2"] in locations


def test_1b_unambiguous_verbatim_verse_is_confirmed(qi):
    recs, _ = det(qi, "﴿ما جعل الله لرجل من قلبين في جوفه﴾")
    assert recs[0]["status"] == "partial_ayah" and recs[0]["ayahs"] == ["33:4"]
    assert (recs[0]["word_from"], recs[0]["word_to"]) == (1, 8)
    assert cls(recs[0]) == QuranClass.CONFIRMED
    assert recs[0]["review_status"] == "pending_human_review"  # confirmed != approved


def test_2_invalid_phrase_inside_brackets_is_not_quran(qi):
    recs, _ = det(qi, "﴿ذهب الرجل إلى السوق في الصباح الباكر﴾")
    assert recs[0]["status"] == "not_found" and cls(recs[0]) == QuranClass.NOT_QURAN


def test_3_and_4_unbracketed_text_is_never_a_candidate_even_with_a_cue(qi):
    recs, supp = det(qi, "قال تعالى الحمد لله رب العالمين، ولا يمسه إلا المطهرون")
    assert recs == [] and all(s["status"] == "not_bracketed" for s in supp)


@pytest.mark.parametrize("text", ["(الحمد لله رب العالمين)", "{الحمد لله رب العالمين}"])
def test_5_6_parentheses_and_braces_are_not_quran_brackets(qi, text):
    recs, _ = det(qi, text)
    assert recs == []


def test_7_ocr_damaged_text_is_never_confirmed(qi):
    recs, _ = det(qi, "﴿سبح لله ما في السموات والارض وهو العزير الحكيم﴾")
    assert cls(recs[0]) == QuranClass.UNCERTAIN


def test_inline_citation_and_context_disambiguation(qi):
    recs, _ = det(qi, "قوله ﴿قل هو القادر على أن يبعث عليكم عذابا من فوقكم﴾ [الأنعام: ٦٥]")
    assert recs[0]["ayahs"] == ["6:65"] and any("agrees with inline citation" in x for x in recs[0]["reasons"])
    text = "حتى بلغ: ﴿آمنوا بالله ورسوله وأنفقوا مما جعلكم مستخلفين فيه﴾، حتى بلغ إلى قوله: ﴿إن كنتم مؤمنين﴾"
    recs, _ = det(qi, text)
    assert [r["ayahs"] for r in recs] == [["57:7"], ["57:8"]]
    assert recs[1]["status"] == "partial_ayah" and (recs[1]["word_from"], recs[1]["word_to"]) == (13, 15)


def test_exact_boundaries_exclude_brackets(qi):
    text = "قال: ﴿ما جعل الله لرجل من قلبين في جوفه﴾ ثم"
    r = det(qi, text)[0][0]
    assert text[r["quote_start"] : r["quote_end"]] == "ما جعل الله لرجل من قلبين في جوفه"


# --- decisions ------------------------------------------------------------------------------------


def test_decisions_are_validated(qi):
    assert normalize_decision("confirm_quran") == "approve"
    assert normalize_decision("MARK_NOT_QURAN") == "reject"
    assert normalize_decision("57:7@1-8", qi) == "57:7@1-8"
    for bad in ("yes", "57:7@1-99", "300:1", "57:8-7"):
        with pytest.raises(ValidationError):
            normalize_decision(bad, qi)


def test_approval_only_from_a_matching_human_decision(qi):
    r = det(qi, "﴿ما جعل الله لرجل من قلبين في جوفه﴾")[0][0]
    r["passage_id"] = "p1"
    annotate(r, {}, CFG)
    assert r["review_status"] == "pending_human_review" and r["classification_source"] == "auto"
    ayahs, start = expectation_for(r)
    annotate(r, {"p1": ActiveDecision("approve", ayahs, start)}, CFG)
    assert r["review_status"] == "approved" and r["classification"] == QuranClass.CONFIRMED
    # OCR drift: the saved decision no longer fits the passage -> ignored, not applied
    annotate(r, {"p1": ActiveDecision("approve", "33:5", start)}, CFG)
    assert r["review_status"] == "pending_human_review" and r["decision_ignored_reason"]


def test_reject_and_uncertain_route_to_narration(qi):
    r = det(qi, "﴿ما جعل الله لرجل من قلبين في جوفه﴾")[0][0]
    assert cls(r, "reject") == QuranClass.NOT_QURAN
    assert cls(r, "leave_uncertain") == QuranClass.UNCERTAIN


def test_no_decision_can_make_unbracketed_text_quran(qi):
    _, supp = det(qi, "ولا يمسه إلا المطهرون هنا")
    assert supp and cls(supp[0], "approve") == QuranClass.NOT_QURAN
