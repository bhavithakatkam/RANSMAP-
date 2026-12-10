# RanSMAP Enhancement Plan

> **Historical implementation plan.** The current build uses direct local access:
> there is no sign-in page, session gate, or authentication API. Demo mode has been
> removed, and dataset review lives in the Researcher Console. See `README.md` for the
> current behavior.

This plan extends the existing application without replacing the research pipeline,
detection engine, frontend styling, or SQLite history.

## Architectural principles

- Existing routes and tables stay in place. New capabilities are additive.
- Direct local access is enforced by the server without a sign-in or session gate.
- Dataset submissions are quarantined until an administrator approves them.
- Retraining runs in a background worker, validates a candidate model against a holdout,
  and only then promotes it. Every promoted model is registered and can be rolled back.
- Explanations and unknown-pattern scores are stored alongside each scan so historical
  reports remain reproducible.
- The frontend remains vanilla HTML/CSS/JS with the vendored Chart.js bundle.

## Phase 1 - Direct-access foundation

1. Add additive SQLite migrations for audit logs, model versions, datasets,
   training jobs, and scan metadata.
2. Keep all local console and API routes directly accessible without credentials.
3. Apply browser security headers and restricted local CORS origins.
4. Record local operator actions in the audit trail.
5. Fix sample resolution so local `samples/` traces work when the full research
   dataset is unavailable.

## Phase 2 - Explainable AI, unknown patterns, PDF reports

1. Compute gradient-saliency attributions for all 23 behavioral features and aggregate
   them into ranked, human-readable explanations.
2. Add deviation-based unknown-pattern scoring using OOD feature channels, model
   uncertainty, prediction margin, and encryption-like telemetry.
3. Store explanations and novelty scores with each scan; expose them in API responses.
4. Generate downloadable PDF scan reports with verdict, metrics, timeline, XAI, model
   version, and unknown-pattern section.
5. Add explanation and novelty cards plus a report download button to the results view.

## Phase 3 - Security analytics graph redesign

1. Upgrade the timeline chart with gradient fills, crosshair, annotations, and
   interactive metric toggles.
2. Add simple horizontal behavioral-risk bars, feature-contribution bars,
   class-probability doughnut, and an entropy heat strip.
3. Add an analytics overview endpoint and Security Analytics tab with scan trends,
   verdict distribution, novelty detections, and model usage.
4. Keep existing chart entry points working for backward compatibility.

## Phase 4 - Developer dashboard and model versioning

1. Register the baseline model as version 1 and maintain an active-version pointer.
2. Add model list, details, activate, and rollback endpoints. Reload the predictor
   safely without dropping in-flight scans.
3. Add an admin-only developer dashboard aggregate endpoint.
4. Build the admin UI for system status, users, audit trail, models, datasets,
   training jobs, and recent scans.

## Phase 5 - Dataset approval and automatic retraining

1. Accept ZIP dataset submissions with safe extraction, filename allow-listing,
   size limits, execution validation, checksum, and audit metadata.
2. Keep submissions in `pending/` until an administrator approves or rejects them.
3. On approval, enqueue a background fine-tuning job that combines approved data with
   the cached baseline dataset when available (local sample traces otherwise).
4. Validate candidate metrics against the active model, register the candidate,
   auto-promote only when guardrails pass, and otherwise leave it staged for admin review.
5. Expose job status and logs in the developer dashboard.

## Phase 6 - Demo mode and hardening

1. Add a public, rate-limited demo API using the bundled local sample traces.
2. Build a plain-English demo dashboard with scenarios, risk gauge, verdict comparison,
   explanation, and unknown-pattern walkthrough.
3. Add security headers, configured CORS, upload limits, zip-slip protection, and
   consistent HTML escaping.
4. Update README, `.gitignore`, and requirements.
5. Run compile checks, JS syntax checks, API tests, XAI tests, PDF tests, and an
   end-to-end smoke test.

## Test strategy

- `unittest` suites for direct-access routing, XAI math, novelty scoring,
  PDF generation, and dataset validation.
- FastAPI `TestClient` integration tests with an isolated temporary SQLite database.
- `node --check` for every frontend script.
- Manual smoke test: direct app opening, sample detection, XAI, analyst explanation,
  PDF download, model list, dataset approval, retraining job, and rollback.
