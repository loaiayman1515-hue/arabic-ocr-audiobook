"""Evaluate an OCR provider on a VERIFIED dataset manifest (CER / WER / exact match, strict and
without diacritics) through the same preprocessing + layout + crop pipeline as production.

    python scripts/evaluate_ocr.py --manifest data/manifests/uyun-gt-v1.json --provider nuqta_local --split test

Results are logged to MLflow (MLFLOW_TRACKING_URI) or to a local JSON run record. Refuses to run on an
empty or unverified dataset rather than printing a misleading number."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from arabic_ocr.core.config import Settings
from arabic_ocr.mlops.datasets import DatasetManifest, verify_manifest
from arabic_ocr.mlops.evaluation.ocr import EvaluationRefused, PageSample, evaluate_pages
from arabic_ocr.mlops.tracking import OCR_EXPERIMENT, get_tracker
from arabic_ocr.pipelines.config import load_pipeline_config
from arabic_ocr.pipelines.ocr.page_pipeline import ocr_page
from arabic_ocr.providers.ocr.factory import create_ocr_provider


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--provider", default=None, help="OCR_PROVIDER value (default: from environment)")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
    ap.add_argument("--pipeline-config", type=Path, default=Path("configs/pipeline.yaml"))
    ap.add_argument("--runs-dir", type=Path, default=Path("var/evaluation_runs"))
    a = ap.parse_args()

    problems = verify_manifest(a.manifest)
    if problems:
        print("manifest verification failed:\n" + "\n".join(problems))
        return 2
    m = DatasetManifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
    items = [i for i in m.items if a.split == "all" or i.split == a.split]
    settings = Settings(**({"ocr_provider": a.provider} if a.provider else {}))
    cfg = load_pipeline_config(a.pipeline_config)
    provider = create_ocr_provider(settings)
    provider.load()
    base = a.manifest.parent
    samples = []
    for it in items:
        img = np.array(Image.open(base / it.image).convert("RGB"))
        res = ocr_page(img, provider, cfg, it.page_number)
        samples.append(
            PageSample(
                f"p{it.page_number}",
                (base / it.text).read_text(encoding="utf-8"),
                res.raw_body,
                res.ocr_meta.get("seconds"),
            )
        )
    try:
        report = evaluate_pages(samples)
    except EvaluationRefused as e:
        print(f"refused: {e}")
        return 3
    meta = provider.metadata()
    out = a.runs_dir / f"ocr_{m.name}_{m.version}_{a.split}_{meta.provider}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = {f"{k}_{n}": v for n, d in report["corpus"].items() for k, v in d.items()}
    run_id = get_tracker(settings.mlflow_tracking_uri, a.runs_dir).log_run(
        OCR_EXPERIMENT,
        f"{meta.provider}-{m.name}-{m.version}-{a.split}",
        params={
            "provider": meta.provider,
            "model_id": meta.model_id,
            "revision": meta.revision,
            "pipeline_config_sha256": cfg.sha256(),
            "dataset": m.name,
            "dataset_version": m.version,
            "manifest_sha256": m.manifest_sha256,
            "split": a.split,
            "n_pages": len(samples),
            "normalizations": report["normalizations"],
        },
        metrics=metrics,
        artifacts={"report": out},
        tags={"is_fake_provider": str(meta.is_fake)},
    )
    print(json.dumps(report["corpus"], indent=1), "\nrun:", run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
