"""Evaluation refuses unverified/empty data; normalization is explicit; manifests are hash-checked."""

import json

import pytest

from arabic_ocr.mlops.datasets import DatasetManifest, ManifestItem, assign_split, sha256_file, verify_manifest
from arabic_ocr.mlops.evaluation.ocr import LENIENT, STRICT, EvaluationRefused, PageSample, cer, evaluate_pages, wer
from arabic_ocr.mlops.evaluation.quran import score_quran
from arabic_ocr.mlops.evaluation.tts import evaluate_tts
from arabic_ocr.mlops.tracking import LocalJsonTracker
from arabic_ocr.providers.tts.implementations.fake import FakeTTS


def test_cer_wer_with_and_without_diacritics():
    ref, hyp = "قَالَ عُمَرُ", "قال عمر"
    assert cer(ref, hyp, STRICT) > 0 and cer(ref, hyp, LENIENT) == 0
    assert wer("a b c", "a x c") == pytest.approx(1 / 3)


def test_evaluation_refuses_empty_or_unverified():
    with pytest.raises(EvaluationRefused):
        evaluate_pages([])
    with pytest.raises(EvaluationRefused):
        evaluate_pages([PageSample("p1", "نص", "نص", verified=False)])
    r = evaluate_pages([PageSample("p1", "قَالَ", "قال", 2.0), PageSample("p2", "نص", "نص", 4.0)])
    assert r["corpus"]["no_diacritics"]["exact_match"] == 1.0 and r["corpus"]["strict"]["exact_match"] == 0.5
    assert r["latency_sec"]["mean"] == 3.0


def test_quran_scoring_needs_verified_reference():
    pred = [{"pdf_page": 1, "ayahs": ["57:7"], "word_from": 1, "word_to": 8, "book_text": "آمنوا بالله ورسوله"}]
    with pytest.raises(EvaluationRefused):
        score_quran(pred, {"verified": False, "quotes": []})
    ref = {
        "verified": True,
        "quotes": [
            {"pdf_page": 1, "quote": "آمنوا بالله ورسوله", "acceptable": [["57:7"]], "word_from": 1, "word_to": 8}
        ],
    }
    m, _ = score_quran(pred, ref)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["span_accuracy"] == "1/1"


def test_tts_measurable_properties():
    r = evaluate_tts(FakeTTS(), {"a": "نص قصير", "b": ""})
    assert r["n"] == 2 and r["success_rate"] == 0.5 and r["provider"]["is_fake"]


def test_manifest_hashes_and_stable_splits(tmp_path):
    assert assign_split("abc", 5) == assign_split("abc", 5)
    (tmp_path / "t.txt").write_text("نص", encoding="utf-8")
    (tmp_path / "i.png").write_bytes(b"png")
    it = ManifestItem(
        page_number=5,
        split="test",
        image="i.png",
        image_sha256=sha256_file(tmp_path / "i.png"),
        text="t.txt",
        text_sha256=sha256_file(tmp_path / "t.txt"),
    )
    m = DatasetManifest(name="x", version="v1", created_at="now", source_book_sha256="abc", items=[it])
    m.manifest_sha256 = m.compute_hash()
    f = tmp_path / "m.json"
    f.write_text(m.model_dump_json(), encoding="utf-8")
    assert verify_manifest(f) == []
    (tmp_path / "t.txt").write_text("تغيير", encoding="utf-8")
    assert verify_manifest(f) == ["hash mismatch: t.txt"]


def test_local_tracker_records_reproducibility_fields(tmp_path):
    run = LocalJsonTracker(tmp_path).log_run(
        "exp", "r", {"model_id": "m", "dataset_version": "v1"}, {"cer": 0.1}, {}, {}
    )
    rec = json.loads(next(tmp_path.rglob("run.json")).read_text())
    assert rec["run_id"] == run and rec["params"]["dataset_version"] == "v1" and "python" in rec["environment"]
