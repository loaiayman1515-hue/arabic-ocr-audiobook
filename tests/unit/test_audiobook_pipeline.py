"""Segments, rendering, recitation routing and assembly. Uses fake TTS/recitation (tones, not speech)."""

import pytest

from arabic_ocr.domain.quran.classifier import ActiveDecision, expectation_for
from arabic_ocr.pipelines.audiobook.recitation import word_range_ms
from arabic_ocr.pipelines.audiobook.render import (
    QuranToTTSBlocked,
    RenderContext,
    assemble_page,
    assert_narration_segment,
    merge_book,
    render_segment,
)
from arabic_ocr.pipelines.audiobook.segments import ManifestBuilder, make_segment
from arabic_ocr.pipelines.audiobook.text_prep import load_lexicon, prepare_tts_text
from arabic_ocr.pipelines.ocr.page_pipeline import analyze_page, classify_page
from arabic_ocr.providers.recitation.implementations.fake import FakeRecitation
from arabic_ocr.providers.tts.implementations.fake import FakeTTS

TEXT = "٥ قال: ﴿ما جعل الله لرجل من قلبين في جوفه﴾ ثم قرأ ﴿فلا يصدنك عنها من لا يؤمن بها واتبع هواه فتردى﴾ انتهى."


def prep(t):
    return prepare_tts_text(t, load_lexicon())


def page_segments(qi, cfg, decision_for=None):
    a = analyze_page(TEXT, "", 5, None, qi, cfg)
    decisions = {}
    for r in a["quran_body"]:
        if decision_for and r["ayahs"][0] in decision_for:
            decisions[r["passage_id"]] = ActiveDecision(decision_for[r["ayahs"][0]], *expectation_for(r))
    classify_page(a, decisions, cfg)
    return ManifestBuilder(cfg, qi, prep).build_page_manifest(a)


@pytest.fixture
def ctx(tmp_path, qi, cfg):
    (tmp_path / "segments").mkdir()
    return RenderContext(tmp_path, FakeTTS(), FakeRecitation(tmp_path / "rec", n_words=qi.n_words), qi, cfg.audio)


def test_every_segment_has_content_hash_d6(qi, cfg):
    segs = page_segments(qi, cfg)
    assert all(s["content_hash"] and s["segment_id"] for s in segs)
    loose = make_segment(1, "narration", "body:text", prep, text_original="نص")  # not via the manifest builder
    assert loose["content_hash"]


def test_render_segment_does_not_need_build_page_manifest_d6(ctx):
    seg = make_segment(1, "narration", "body:text", prep, text_original="هذه جملة عادية")
    seg["segment_id"], seg["order"] = "p0001_s000_x", 0
    del seg["content_hash"]  # the notebook crashed here with KeyError('content_hash')
    render_segment(seg, ctx)
    assert seg["status"] == "rendered" and seg["content_hash"]


def test_quran_text_never_reaches_tts(qi, cfg, ctx):
    segs = page_segments(qi, cfg, {"33:4": "approve"})
    q = next(s for s in segs if s["type"] == "quran")
    with pytest.raises(QuranToTTSBlocked):
        assert_narration_segment(q)
    for s in segs:
        render_segment(s, ctx)
    spoken = " ".join(ctx.tts.calls)
    assert "قلبين" not in spoken and "يصدنك" not in spoken


def test_pending_passage_is_not_played_and_page_is_incomplete(qi, cfg, ctx):
    segs = page_segments(qi, cfg)  # no decisions
    quran = [s for s in segs if s["type"] == "quran"]
    assert len(quran) == 2 and all(s["review_status"] == "pending_human_review" for s in quran)
    for s in segs:
        render_segment(s, ctx)
    assert all(s["status"] == "needs_review" and s["audio_file"] is None for s in quran)
    st = assemble_page(5, segs, ctx)
    assert st["complete"] is False and st["blocking"] == {"needs_review": 2}
    # Nothing absent from the printed page is spoken in place of an unapproved passage (silence).
    assert not any("آية" in c for c in ctx.tts.calls)


def test_approved_partial_and_full_ayahs(qi, cfg, ctx):
    segs = page_segments(qi, cfg, {"33:4": "approve", "20:16": "approve"})
    for s in segs:
        render_segment(s, ctx)
    q = {s["quran"]["ayahs"][0]: s for s in segs if s["type"] == "quran"}
    assert q["33:4"]["status"] == "audio_ready" and q["33:4"]["recording"]["played"][0]["cut"]["words"] == [1, 8]
    assert q["20:16"]["status"] == "audio_ready" and q["20:16"]["recording"]["played"][0]["cut"] is None
    assert assemble_page(5, segs, ctx)["complete"] is True


def test_partial_cut_refused_on_word_count_mismatch(qi, cfg, tmp_path):
    (tmp_path / "segments").mkdir(exist_ok=True)
    ctx = RenderContext(
        tmp_path, FakeTTS(), FakeRecitation(tmp_path / "r", qi.n_words, timing_word_delta=1), qi, cfg.audio
    )
    segs = page_segments(qi, cfg, {"33:4": "approve"})
    s = next(s for s in segs if s["type"] == "quran" and s["quran"]["ayahs"] == ["33:4"])
    render_segment(s, ctx)
    assert s["status"] == "needs_review" and "word count mismatch" in s["error"]


def test_download_failure_only_affects_that_segment(qi, cfg, tmp_path):
    (tmp_path / "segments").mkdir(exist_ok=True)
    ctx = RenderContext(
        tmp_path, FakeTTS(), FakeRecitation(tmp_path / "r", qi.n_words, missing={"20:16"}), qi, cfg.audio
    )
    segs = page_segments(qi, cfg, {"33:4": "approve", "20:16": "approve"})
    for s in segs:
        render_segment(s, ctx)
    by = {s["quran"]["ayahs"][0]: s["status"] for s in segs if s["type"] == "quran"}
    assert by == {"33:4": "audio_ready", "20:16": "failed_download"}
    assert all(s["status"] == "rendered" for s in segs if s["type"] == "narration")


def test_rejected_passage_is_narrated(qi, cfg, ctx):
    segs = page_segments(qi, cfg, {"33:4": "reject"})
    assert [s["quran"]["ayahs"] for s in segs if s["type"] == "quran"] == [["20:16"]]
    assert any("قلبين" in s["text_original"] for s in segs if s["type"] == "narration")


def test_merge_only_complete_pages(qi, cfg, ctx):
    a = page_segments(qi, cfg)
    for s in a:
        render_segment(s, ctx)
    assemble_page(5, a, ctx)
    res = merge_book([5], ctx.audio_dir, cfg.audio)
    assert res["file"] is None and res["skipped"][0]["reason"].startswith("incomplete")
    res = merge_book([5], ctx.audio_dir, cfg.audio, include_incomplete=True)
    assert res["file"] and res["tracks"][0]["complete"] is False


def test_word_range_rules():
    segs = [{"word_position": i + 1, "start_ms": i * 500, "end_ms": i * 500 + 400} for i in range(5)]
    s, e, why = word_range_ms(segs, "ok", 5, 2, 3, 80, "x")
    assert why == "ok" and 420 <= s <= 500 and 1400 <= e <= 1480
    assert word_range_ms(segs, "ok", 6, 2, 3, 80, "x")[2].startswith("word count mismatch")
    bad = [dict(x) for x in segs]
    bad[2]["start_ms"] = 100
    assert word_range_ms(bad, "ok", 5, 2, 3, 80, "x")[2].startswith("non-monotonic")
    assert word_range_ms(None, "no timings", 5, 1, 1, 80, "x") == (None, None, "no timings")
