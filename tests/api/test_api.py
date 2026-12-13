"""API contract tests: status codes, error shape and response schemas (fake providers, inline jobs)."""

import pytest

from arabic_ocr.api.schemas.audiobooks import AudiobookResponse, SegmentListResponse
from arabic_ocr.api.schemas.books import BookResponse, BookUploadResponse
from arabic_ocr.api.schemas.jobs import JobResponse
from arabic_ocr.api.schemas.models import ModelsResponse
from arabic_ocr.api.schemas.pages import PageOCRResponse
from arabic_ocr.api.schemas.quran import QuranPassage, QuranPassageList
from arabic_ocr.providers.ocr.implementations.fake import FakeOCR
from arabic_ocr.providers.tts.implementations.fake import FakeTTS
from tests.conftest import PAGE_TEXTS, build_client, make_pdf, upload

API = "/api/v1"


def assert_error(r, status, code):
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"} and body["error"]["code"] == code
    assert set(body["error"]) == {"code", "message", "details"}
    assert "Traceback" not in r.text and "/home" not in r.text and "/tmp" not in r.text


@pytest.fixture
def book(client, pdf_bytes):
    r = upload(client, pdf_bytes)
    assert r.status_code == 202, r.text
    return BookUploadResponse.model_validate(r.json())


# --- service ------------------------------------------------------------------------------------------------


def test_health_ready_metrics_models(client):
    assert client.get(f"{API}/health").json()["status"] == "ok"
    r = client.get(f"{API}/ready")
    assert r.status_code == 200 and r.json()["ready"] is True
    names = {c["name"] for c in r.json()["components"]}
    assert names == {
        "database",
        "storage",
        "quran_text",
        "job_worker",
        "ocr_provider",
        "tts_provider",
        "recitation_provider",
    }
    m = ModelsResponse.model_validate(client.get(f"{API}/models").json())
    assert m.ocr.is_fake and m.ocr.loaded and any(x.provider == "nuqta_local" for x in m.registry)
    assert "counters" in client.get(f"{API}/metrics").json()
    assert r.headers["x-request-id"]


def test_review_ui_and_static_assets_are_served(client):
    r = client.get("/review")
    assert r.status_code == 200 and "/static/review.js" in r.text and "/static/review.css" in r.text
    for name, kind in (("review.js", "javascript"), ("review.css", "text/css")):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200 and kind in r.headers["content-type"]


def test_not_ready_when_quran_text_missing_and_ocr_returns_503(tmp_path, qi, pdf_bytes):
    with build_client(tmp_path, qi, quran=None) as c:
        r = c.get(f"{API}/ready")
        assert r.status_code == 503 and not r.json()["ready"]
        assert_error(upload(c, pdf_bytes), 503, "provider_unavailable")
        assert c.get(f"{API}/books").json()["total"] == 0  # nothing stored when the upload is refused


def test_provider_load_failure_is_not_ready(tmp_path, qi, pdf_bytes):
    with build_client(tmp_path, qi, ocr=FakeOCR(healthy=False)) as c:
        r = c.get(f"{API}/ready")
        assert r.status_code == 503
        ocr = next(x for x in r.json()["components"] if x["name"] == "ocr_provider")
        assert ocr["ready"] is False and "Fake OCR set unhealthy" in ocr["detail"]  # the real reason is shown
        assert_error(upload(c, pdf_bytes), 503, "provider_unavailable")
        r = upload(c, pdf_bytes, start_ocr="false")  # storing without OCR still works
        assert r.status_code == 201 and r.json()["job"] is None


# --- upload validation -------------------------------------------------------------------------------------


def test_valid_upload_runs_ocr_job(client, book):
    assert book.job and book.job.kind == "ocr" and book.job.status == "succeeded"
    assert book.job.pages_total == 3 and book.job.pages_done == 3
    b = BookResponse.model_validate(client.get(f"{API}/books/{book.book.book_id}").json())
    assert b.status == "ocr_completed" and b.progress.pages_ocr_done == 3 and b.inferred_page_offset == 0


def test_upload_rejections(tmp_path, qi, client):
    assert_error(upload(client, b""), 422, "empty_file")
    assert_error(
        client.post(f"{API}/books", files={"file": ("x.pdf", b"\x89PNG....." * 50, "application/pdf")}),
        415,
        "unsupported_media_type",
    )  # client MIME type is not trusted
    assert_error(upload(client, b"%PDF-1.4\n" + b"not really a pdf " * 40), 422, "invalid_pdf")
    assert_error(upload(client, make_pdf(1), pages="5-9"), 422, "validation_error")
    assert_error(upload(client, make_pdf(1), pages="abc"), 422, "validation_error")
    assert_error(client.post(f"{API}/books"), 422, "validation_error")
    with build_client(tmp_path / "small", qi, max_upload_mb=1) as c:
        assert_error(upload(c, b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024)), 413, "payload_too_large")
    with build_client(tmp_path / "pages", qi, max_pdf_pages=2) as c:
        assert_error(upload(c, make_pdf(3)), 422, "too_many_pages")


def test_missing_and_malformed_ids(client):
    assert_error(client.get(f"{API}/books/{'0' * 32}"), 404, "not_found")
    assert_error(client.get(f"{API}/books/../../etc"), 404, "not_found")
    assert_error(client.get(f"{API}/jobs/not-a-job"), 404, "not_found")
    assert_error(client.get(f"{API}/nope"), 404, "not_found")


# --- OCR, pages, text -------------------------------------------------------------------------------------------


def test_page_result_schema_and_page_number_fix(client, book):
    bid = book.book.book_id
    p = PageOCRResponse.model_validate(client.get(f"{API}/books/{bid}/pages/2").json())
    assert p.raw_ocr_body.startswith("٢ ")  # raw OCR kept untouched
    assert not p.body_text.startswith("٢") and p.printed_page_number == 2  # D1 fixed
    assert (
        p.provenance.ocr_provider == "fake" and p.provenance.is_fake and len(p.provenance.pipeline_config_sha256) == 64
    )
    assert {q.classification for q in p.quran_passages} == {"UNCERTAIN", "CONFIRMED_QURAN"}
    assert client.get(f"{API}/books/{bid}/pages/2/image").headers["content-type"] == "image/png"
    txt = client.get(f"{API}/books/{bid}/text", params={"format": "txt"})
    assert txt.status_code == 200 and "=== صفحة 2 ===" in txt.text


def test_ocr_request_validation_and_resume(client, book):
    bid = book.book.book_id
    assert_error(client.post(f"{API}/books/{bid}/ocr", json={"pages": "0-2"}), 422, "validation_error")
    assert_error(client.post(f"{API}/books/{bid}/ocr", json={"pages": "1", "unknown": 1}), 422, "validation_error")
    j = JobResponse.model_validate(client.post(f"{API}/books/{bid}/ocr", json={"pages": "1-2"}).json())
    assert j.status == "succeeded" and j.pages_done == 2  # resumed: pages already done are skipped
    assert client.get(f"{API}/books/{bid}/jobs").json()["items"][0]["job_id"] == j.job_id


def test_page_failure_is_isolated(tmp_path, qi, pdf_bytes):
    with build_client(tmp_path, qi, ocr=FakeOCR(PAGE_TEXTS, fail_pages={2})) as c:
        r = upload(c, pdf_bytes)
        job = r.json()["job"]
        assert job["status"] == "partially_succeeded" and job["pages_failed"] == 1 and job["pages_done"] == 2
        pages = c.get(f"{API}/books/{r.json()['book']['book_id']}/pages").json()["items"]
        assert [p["ocr_status"] for p in pages] == ["done", "failed", "done"]
        assert pages[1]["error"] == "ocr: RuntimeError"  # sanitized: stage + type only


def test_text_correction_reanalyzes_and_keeps_raw(client, book):
    bid = book.book.book_id
    r = client.put(
        f"{API}/books/{bid}/pages/3/text",
        json={"body_text": "صفحة مصححة: ﴿إنه لقرآن كريم﴾", "reviewer": "مراجع", "verified_ground_truth": True},
    )
    p = PageOCRResponse.model_validate(r.json())
    assert p.text_source == "human_corrected" and p.verified_ground_truth and p.raw_ocr_body.startswith("٣")
    assert [q.ayahs for q in p.quran_passages] == [["56:77"]]
    assert_error(
        client.put(f"{API}/books/{bid}/pages/3/text", json={"body_text": "", "reviewer": "x"}), 422, "validation_error"
    )


def test_page_not_ocred_is_conflict(client, pdf_bytes):
    bid = upload(client, pdf_bytes, start_ocr="false").json()["book"]["book_id"]
    assert_error(client.get(f"{API}/books/{bid}/pages/1"), 409, "conflict")
    assert_error(client.get(f"{API}/books/{bid}/pages/99"), 404, "not_found")
    assert_error(client.post(f"{API}/books/{bid}/audiobook", json={}), 409, "conflict")


# --- Quran review ----------------------------------------------------------------------------------------------------


def test_quran_review_flow(client, book):
    bid = book.book.book_id
    lst = QuranPassageList.model_validate(client.get(f"{API}/books/{bid}/quran-passages").json())
    assert lst.counts["pending_review"] == 3 and all(p.review_status == "pending_human_review" for p in lst.items)
    assert all(p.book_text.startswith("﴿") for p in lst.items)  # only ﴿ ﴾ candidates are reviewable
    pid = next(p.passage_id for p in lst.items if p.ayahs == ["57:1"])
    url = f"{API}/books/{bid}/quran-passages/{pid}/decision"
    assert_error(client.post(url, json={"decision": "approve"}), 422, "validation_error")  # reviewer required
    assert_error(client.post(url, json={"decision": "maybe", "reviewer": "r"}), 422, "validation_error")
    assert_error(client.post(url, json={"decision": "57:1@1-99", "reviewer": "r"}), 422, "validation_error")
    assert_error(
        client.post(
            f"{API}/books/{bid}/quran-passages/p0002_b_ffffff/decision", json={"decision": "approve", "reviewer": "r"}
        ),
        404,
        "not_found",
    )
    r = client.post(url, json={"decision": "confirm_quran", "reviewer": "r1", "note": "checked against the page"})
    assert r.status_code == 201 and QuranPassage.model_validate(r.json()).review_status == "approved"
    r = client.post(url, json={"decision": "reject", "reviewer": "r2"})
    assert r.json()["review_status"] == "rejected" and r.json()["classification"] == "NOT_QURAN_FOR_AUDIO_ROUTING"
    hist = client.get(f"{API}/books/{bid}/quran-passages/{pid}/decisions").json()["items"]
    assert [h["decision"] for h in hist] == ["reject", "approve"] and hist[1]["reviewer"] == "r1"


# --- audiobook ------------------------------------------------------------------------------------------------------


def test_audiobook_flow_with_pending_and_approved_passages(client, book):
    bid = book.book.book_id
    items = client.get(f"{API}/books/{bid}/quran-passages").json()["items"]
    pid = next(p["passage_id"] for p in items if p["ayahs"] == ["57:1"])
    client.post(f"{API}/books/{bid}/quran-passages/{pid}/decision", json={"decision": "approve", "reviewer": "r"})
    j = client.post(f"{API}/books/{bid}/audiobook", json={})
    assert j.status_code == 202 and j.json()["status"] == "succeeded"
    a = AudiobookResponse.model_validate(client.get(f"{API}/books/{bid}/audiobook").json())
    by = {p.page_number: p for p in a.pages}
    assert by[2].complete and by[3].complete and not by[1].complete  # p1: 33:4 still pending
    assert a.merged_pages == [2, 3] and a.skipped_pages[0].page_number == 1 and a.tts_provider.is_fake
    f = client.get(f"{API}/books/{bid}/audiobook/file")
    assert f.status_code == 200 and f.headers["content-type"] in ("audio/mpeg", "audio/wav")
    segs = SegmentListResponse.model_validate(client.get(f"{API}/books/{bid}/pages/2/segments").json()).items
    quran = [s for s in segs if s.type == "quran"]
    assert len(quran) == 1 and quran[0].status == "audio_ready" and quran[0].quran["ayahs"] == ["57:1"]
    narrated = " ".join(s.text_original for s in segs if s.type == "narration")
    assert "بسم الله الرحمن الرحيم" in narrated  # UNCERTAIN basmala is narrated, not recited
    # regenerate one segment
    r = client.post(f"{API}/books/{bid}/segments/{segs[1].segment_id}/regenerate")
    assert r.status_code == 202 and r.json()["kind"] == "regenerate_segment" and r.json()["status"] == "succeeded"
    assert_error(client.post(f"{API}/books/{bid}/segments/p0002_s999_zzzzzz/regenerate"), 404, "not_found")
    # a decision after rendering marks the page stale
    client.post(f"{API}/books/{bid}/quran-passages/{pid}/decision", json={"decision": "reject", "reviewer": "r"})
    assert client.get(f"{API}/books/{bid}/pages").json()["items"][1]["audio_status"] == "stale"


def test_tts_unavailable_returns_503(tmp_path, qi, pdf_bytes):
    with build_client(tmp_path, qi, tts=FakeTTS(healthy=False)) as c:
        bid = upload(c, pdf_bytes).json()["book"]["book_id"]
        assert_error(c.post(f"{API}/books/{bid}/audiobook", json={}), 503, "provider_unavailable")
        assert_error(c.post(f"{API}/books/{bid}/audiobook", json={"force": "maybe"}), 422, "validation_error")


def test_delete_book(client, book):
    bid = book.book.book_id
    assert client.delete(f"{API}/books/{bid}").status_code == 204
    assert_error(client.get(f"{API}/books/{bid}"), 404, "not_found")
