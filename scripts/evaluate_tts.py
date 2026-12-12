"""Run a small, human-reviewable TTS benchmark and log it to MLflow or local JSON.

    python scripts/evaluate_tts.py --provider gemini_api
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from arabic_ocr.core.config import Settings
from arabic_ocr.mlops.evaluation.tts import evaluate_tts, write_listening_form
from arabic_ocr.mlops.tracking import TTS_EXPERIMENT, get_tracker
from arabic_ocr.providers.tts.factory import create_tts_provider


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None, help="TTS_PROVIDER value (default: from environment)")
    ap.add_argument("--model-id", default=None, help="Override TTS_MODEL_ID for this run")
    ap.add_argument("--texts", type=Path, default=Path("configs/tts_eval_texts.json"))
    ap.add_argument("--runs-dir", type=Path, default=Path("var/evaluation_runs"))
    a = ap.parse_args()

    texts = json.loads(a.texts.read_text(encoding="utf-8"))
    if not isinstance(texts, dict) or not texts or not all(isinstance(v, str) and v.strip() for v in texts.values()):
        print("evaluation texts must be a non-empty JSON object of case names to text strings")
        return 2

    overrides = {}
    if a.provider:
        overrides["tts_provider"] = a.provider
    if a.model_id:
        overrides["tts_model_id"] = a.model_id
    settings = Settings(**overrides)
    provider = create_tts_provider(settings)
    run_name = f"{provider.name}-{provider.metadata().model_id or 'no-model-id'}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = a.runs_dir / f"{stamp}_{uuid4().hex[:8]}"
    audio_dir = out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        provider.load()
        report = evaluate_tts(provider, texts, audio_dir)
    finally:
        provider.close()

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    listening_path = write_listening_form(report["cases"], out_dir / "listening_form.csv")
    successful = [case for case in report["cases"] if case.get("ok")]
    metrics = {
        "success_rate": report["success_rate"],
        "mean_latency_sec": report["mean_latency_sec"] or 0.0,
        "mean_audio_sec": sum(case["audio_sec"] for case in successful) / len(successful) if successful else 0.0,
    }
    meta = provider.metadata()
    run_id = get_tracker(settings.mlflow_tracking_uri, a.runs_dir).log_run(
        TTS_EXPERIMENT,
        run_name,
        params={
            "provider": meta.provider,
            "model_id": meta.model_id,
            "revision": meta.revision,
            "voice": settings.gemini_tts_voice if meta.provider == "gemini_api" else None,
            "style": settings.gemini_tts_style if meta.provider == "gemini_api" else None,
            "n_texts": report["n"],
        },
        metrics=metrics,
        artifacts={"report": report_path, "audio_samples": audio_dir, "listening_form": listening_path},
        tags={"is_fake_provider": str(meta.is_fake)},
    )
    print(json.dumps({"metrics": metrics, "run_id": run_id, "artifacts": str(out_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
