# RFC-001: Arabic OCR-to-Audiobook Backend

**Status:** implemented (v0.1.0) · **Source of truth:** `notebooks/OCR Arb Poroject V1.ipynb` (unchanged)

## Problem
Blind and visually impaired students, especially at Al-Azhar, cannot read scanned Arabic religious and educational books. The research notebook proved a pipeline that works on Kaggle: Nuqta OCR, Tanzil-verified Quran passages, recorded recitation, and MMS narration. But that pipeline:
- runs as one Kaggle session;
- keeps its state in globals and in human decisions hard-coded into cells;
- breaks if its cells are run out of order;
- cannot serve users.

## Goals
1. A service that accepts a PDF and returns an audiobook through long-running, resumable jobs.
2. The notebook's Quran safeguards, kept exactly:
   - only `﴿ ﴾` text is eligible;
   - every candidate is verified against Tanzil;
   - human approval is required, and is never automatic;
   - recitation is recorded, never TTS;
   - partial cuts are made only from measured timings.
3. Replaceable OCR, TTS and recitation providers, so the service is not tied to Kaggle, a GPU vendor or a cloud.
4. Traceability: page → text span → segment → audio, with the model version and config hash recorded.
5. Honest quality claims: metrics come only from human-verified data.

**Non-goals (for now):** a frontend, authentication, multi-tenant scaling, model training, microservices, queue brokers.

## Constraints
- One page of OCR takes about a minute on a T4, so a full book takes hours of OCR.
- One GPU is used serially.
- The build environment had no access to Hugging Face, Tanzil or EveryAyah.
- Licenses: Tanzil CC BY 3.0 (verbatim), MMS CC BY-NC, EveryAyah terms not established.

## Decisions
| # | Decision | Alternatives considered | Why |
|---|---|---|---|
| 1 | Layered package (api / services / pipelines / domain / providers / infrastructure / mlops) | keep notebook-shaped modules | testability; services free of HTTP; the domain free of I/O |
| 2 | Jobs on a single in-process worker thread behind `JobRunner` | Celery + Redis; synchronous requests | hours-long work must outlive requests; serial GPU; no broker to operate; the interface allows a swap later |
| 3 | SQLite + local files behind repositories and `LocalStorage` | Postgres + object storage | state must survive restarts; zero operations; the repositories make the change local |
| 4 | Three provider families; recitation separate from TTS | one "audio provider" | different inputs and guarantees; separation makes it impossible to send Quran text to TTS (plus a hard guard) |
| 5 | Plugin loading `module:Class` | registry edits per engine | new engines (e.g. 3arab-TTS) without touching core services |
| 6 | Remote OCR over a small HTTP contract plus a reference server that reuses the same provider code | API host with a GPU | API and GPU can live on different machines; model code exists once |
| 7 | Decisions as append-only rows with an expectation guard | IDs in config | audit D7; history; drift safety |
| 8 | Page-number removal as a separate domain component, conservative rules | layout-only fix | audit D1: the layout misclassifies the number on real pages |
| 9 | Algorithm config in YAML with a recorded SHA-256 | env vars | reproducibility; per-result provenance |
| 10 | Dataset manifests with hashes before DVC | DVC now | no remote yet; tiny datasets; same format works with DVC later |

## API design
REST under `/api/v1`. Long work returns `202` plus a job resource, which clients poll. A single error envelope is used everywhere, `{"error": {"code", "message", "details"}}`, with stable codes (413, 415, 422, 404, 409, 503 …). The full contract is in `API_CONTRACT.md`; the generated OpenAPI is served at `/docs`.

## Trade-offs and risks
- **In-process worker:** jobs stop with the process. They are marked `interrupted` and resume from the first unfinished page. Horizontal scaling needs a real queue (decision 2).
- **SQLite:** a single writer; fine for one service instance.
- **Fail-safe defaults:** when the Quran text or a provider is missing, the service starts but reports not-ready, and the affected endpoints return 503. It never runs in a degraded mode silently.
- **Quality is unmeasured** until ground truth exists. The tooling is ready, but no accuracy is claimed.
- **Licensing** of recitation audio and MMS must be resolved before a public deployment.

## Deviations from the notebook (approved categories: audit findings)
D1 page numbers · D5 test expectation · D6 `content_hash` · D7 persisted decisions · D9 no globals and no cell-order dependencies · D11 duplicate code. In addition, segment creation now uses the *guarded* decision (the notebook re-read the raw decision there), and a misread standalone page number is not announced. Details are in `MIGRATION_PLAN.md` §3.
