# RanSMAP: Ransomware Storage and Memory Access Patterns

This repository implements the ransomware detection methodology described in the research paper:

> **Manabu Hirano and Ryotaro Kobayashi (2025).**  
> *"RanSMAP: Open dataset of Ransomware Storage and Memory Access Patterns for creating deep learning based ransomware detectors."*  
> *Computers & Security*, 150, 104202. https://doi.org/10.1016/j.cose.2024.104202

The web application extends the research detector with explainable AI, contextual
analyst explanations, unknown-behavior analysis, PDF reports, a local researcher
console for dataset updates, security analytics, model versioning and rollback,
and automatic retraining. It opens directly with no sign-in page, session cookie,
or authentication API.

---

## 1. System Architecture

The project maintains a strict separation between the **Research ML Pipeline** and the
**Web Application**:

```
RANSMAP/
├── research/                  # Research ML pipeline (paper Sections 4.1 & 5)
│   ├── config.py              # Paper parameters (Td=30s, Tw=0.1s, stride=0.1s)
│   ├── features.py            # Exact 5 storage + 18 memory features
│   ├── preprocessing.py       # Vectorized 6 CSV -> (300, 23) sequence extractor
│   ├── model.py               # 23-branch Conv1D + 2x LSTM(256) architecture
│   ├── train.py               # 80/20 stratified baseline training
│   └── evaluate_*.py          # Baseline, hardware, variant, and mixed-workload tests
│
├── backend/                   # FastAPI backend
│   ├── main.py                # Lifespan, middleware, router registration
│   ├── config.py              # Paths, local mode, XAI, retraining settings
│   ├── database.py            # Additive SQLite schema and query layer
│   ├── access.py              # Direct local identity and request security headers
│   ├── predictor.py           # Thread-safe inference and live model reload
│   ├── xai.py                 # Gradient attributions and unknown-pattern scoring
│   ├── llm_explainer.py       # Contextual LLM narratives with XAI fallback
│   ├── reports.py             # Text/graphics PDF report generation
│   ├── model_registry.py      # Baseline seeding, activation, rollback, versions
│   ├── retraining.py          # Safe ZIP handling, fine-tuning, guardrails, jobs
│   ├── sample_data.py         # Bundled-sample fallback metadata
│   └── routes/                # Detection, history, analyst explanation, reports, admin, datasets
│
├── frontend/                  # Vanilla HTML, CSS, JavaScript
│   ├── index.html             # Single-page research console
│   ├── css/                   # style.css and components.css
│   ├── js/                    # config.js, api.js, chart.js, app.js
│   └── lib/chart.umd.min.js   # Offline vendored Chart.js 4.4.1
│
├── samples/                   # Six bundled execution traces used for tests/detection
├── saved_models/
│   ├── baseline_binary/       # Shipped CNN-LSTM weights and meta.json
│   ├── versions/              # Registered retrained candidates
│   └── active_model.json      # Active-version pointer
├── uploaded_datasets/         # pending/, approved/, rejected/
├── dataset/researcher/        # approved researcher traces (working dataset)
├── requirements.txt
└── run_app.bat
```

---

## 2. Research Paper Implementation Details

* **Features extracted:** exactly **5 storage** ($T_{s,r}, T_{s,w}, V_{s,r}, V_{s,w}, H_{s,w}$)
  and **18 memory** ($H_{m,w}, H_{m,rw}, C_{4KB,*}, C_{2MB,*}, C_{MMIO,*}, V_{m,*}$)
  behavioral features.
* **Time-window parameters:** $T_d = 30.0\,\text{s}$, $T_{window} = 0.1\,\text{s}$,
  $\epsilon = 0.1\,\text{s}$, yielding exactly **300 sequential time steps**.
* **Deep learning model:** 23 independent `Conv1D(1, kernel=10, linear)` +
  `MaxPooling1D(2)` branches, concatenated and fed into two stacked `LSTM(256)` layers
  and a softmax `Dense` output layer.
* **Dataset organization (1,970 executions, 11,819 CSVs):**
  * `original/`: 1,440 executions (baseline training).
  * `extra/`: 360 executions (hardware variation).
  * `variants/`: 70 executions (Conti variants 2020–2023).
  * `mix/`: 100 executions (simultaneous benign + ransomware workloads).

---

## 3. Getting Started

### 3.1 Prerequisites

* Python 3.11 or 3.12. This checkout is verified with the prepared Conda environment
  `ransmap311`, which already contains the TensorFlow stack.
* Node.js is only needed for `node --check` frontend syntax validation.
* TensorFlow CPU is sufficient. GPU support is not available on native Windows for
  TensorFlow >= 2.11.
* **Windows Smart App Control:** this security feature can block unsigned native Python
  extensions (TensorFlow, pandas, pydantic-core) with `WinError 4551`. If imports fail,
  use an existing trusted environment such as `ransmap311`, or turn Smart App Control off
  in Windows Security. The repository's `tf_compat` and `reports` modules already stub
  optional DLLs, but the core TensorFlow DLL must be allowed by the system.

### 3.2 Install

Preferred: use the existing `ransmap311` environment. If it is missing, create it from an
Anaconda Prompt:

```powershell
conda create -n ransmap311 python=3.11 -y
conda run -n ransmap311 python -m pip install -r requirements.txt
```

A plain virtual environment also works:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Windows long paths:** TensorFlow ships header paths longer than 260 characters. If
> `pip install` fails with `No such file or directory` under
> `.venv\Lib\site-packages\tensorflow\include`, create the environment at a short path.
>
> `run_app.bat` automatically looks at `RANSMAP_VENV`, the project `.venv`, and
> `%USERPROFILE%\anaconda3\envs\ransmap311` (plus Miniconda equivalents).

### 3.3 Start

```powershell
conda run -n ransmap311 python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Or double-click `run_app.bat`. Open <http://127.0.0.1:8000>. The prepared environment can
also be started directly with
`%USERPROFILE%\anaconda3\envs\ransmap311\python.exe -m uvicorn backend.main:app`.

### 3.4 Direct local access

The console opens directly in **local researcher mode**. There is no sign-in page, session
cookie, authentication endpoint, or environment variable that can enable an access gate.

* All API routes are available immediately after the server starts.
* The **Researcher Console** tab lets you add trace data with six CSV files or a ZIP archive.
* Approving a submission copies its traces into `dataset/researcher/` and queues fine-tuning.

---

## 4. Local Access and Security Model

The console binds to `127.0.0.1` and uses a fixed local researcher identity for audit
records and administrative operations. Requests are never redirected to a sign-in screen.

### Controls

* Direct access is intentional and cannot be changed by an environment variable.
* Security headers (`nosniff`, `DENY` framing, no-referrer, restrictive CSP/permissions).
* CORS restricted to configured local origins by default.
* Dataset ZIPs are rejected for traversal paths, drive-qualified paths, oversized
  archives, excessive file counts, and non-allow-listed file types.
* Audit records cover dataset actions, model activation, rollback, report downloads,
  and automatic promotion.

### Administrator routes

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/admin/audit` | Audit trail. |
| `GET` | `/api/admin/dashboard` | System, scans, models, datasets, jobs, users. |
| `GET` | `/api/admin/models` | Model registry and active version. |
| `POST` | `/api/admin/models/{id}/activate` | Safely load and activate a version. |
| `POST` | `/api/admin/models/rollback` | Return to the newest earlier valid version. |
| `POST` | `/api/datasets/submit` | ZIP submission (multipart). |
| `POST` | `/api/datasets/submit-csvs` | Direct submission of one execution's six CSV traces. |
| `GET` | `/api/datasets` | Submissions visible in the local console. |
| `POST` | `/api/datasets/{id}/approve` | Approve and queue automatic retraining. |
| `POST` | `/api/datasets/{id}/reject` | Reject without model changes. |
| `GET` | `/api/datasets/jobs/recent` | Recent retraining jobs. |

---

## 5. Detection, XAI, and PDF Reports

Every scan returns:

* Verdict (`ransomware` / `benign`), winning-class confidence, and class probabilities.
* The 30-second timeline for storage throughput and storage/memory Shannon entropy.
* Peak write speed, peak entropies, and 4 KiB / 2 MiB / MMIO page counts.
* **Explainable AI:** gradient-saliency attribution over all 23 behavioral features,
  ranked feature contributions, and threshold-driven human-readable reasons.
* **AI analyst explanation:** after detection, the browser receives a complete
  explanation that combines the verdict, confidence, and top XAI features. A built-in
  analyst renders it immediately from explainable evidence; an optional external AI
  service can refine the same text later. It explains the classification, notable
  behaviors, security implications, and recommended precautions in a dedicated card.
* **Unknown-behavior analysis:** OOD feature deviations, model uncertainty/margin, and
  encryption-like telemetry combined into a 0–100 score. The UI presents a simple
  horizontal scale and plain-language labels rather than a radar shape.
* **Behavioral risk overview:** simple 0–100 horizontal bars for scrambled disk data,
  scrambled memory data, sustained writes, peak write speed, unusual memory activity,
  and unknown behavior. Each bar includes a short explanation.
* Model version metadata so historical explanations remain reproducible.

`GET /api/reports/{scan_id}.pdf` generates a report with the verdict, metrics, class
probabilities, XAI table and reasons, unknown-pattern section, and timeline charts.
If Pillow's native DLL is blocked by Windows Application Control, `backend/reports.py`
installs a text-only compatibility shim so PDF generation still works.

### 5.1 Configuring optional external AI

The external AI layer is optional and isolated from the detector. The browser calls
`GET /api/scans/{scan_id}/analyst-explanation` after the verdict is rendered. The endpoint
returns an external narrative (`source: "llm"`) when a provider is configured, or the
built-in evidence-based analyst (`source: "analyst"`) otherwise. The card is populated
immediately from the scan's XAI evidence, so it never remains blank or waits on a network
service. Successful external narratives are cached in memory per scan and model; add
`?refresh=true` to bypass the cache.

Set these variables on the **server** before starting RanSMAP:

```powershell
$env:RANSMAP_LLM_API_KEY = "your-api-key"
$env:RANSMAP_LLM_MODEL = "gpt-4o-mini"
# Optional: point at any OpenAI-compatible chat-completions provider
$env:RANSMAP_LLM_BASE_URL = "https://api.openai.com/v1"
```

`OPENAI_API_KEY` is also accepted as a fallback name for the key. The key is read only
by the backend and is never included in API responses, frontend code, or logs. Only the
verdict, confidence, aggregate trace metrics, and top XAI attributions are sent to the
provider; raw CSV traces and file contents are not. Without a key, or when
`RANSMAP_LLM_ENABLED=false`, the panel continues to show the built-in analyst
explanation. Use `setx` if the variable should persist across new terminals, and
never commit a key to this repository.

The Security Analytics tab adds daily verdict trends, source distribution, a plain-language
risk-factor breakdown, feature-attribution bars, and a class-probability doughnut. Fleet
analytics exclude legacy demo scans.

---

## 6. Model Versioning and Rollback

The shipped model is registered automatically as `v1-baseline` in SQLite and
`saved_models/active_model.json`.

* **Activation** loads the candidate model before committing the registry swap. If loading
  fails, the previous model remains active.
* **Rollback** selects the newest earlier valid version and performs the same safe load.
* Every version stores its label, directory, checksum, metrics, creator, parent version,
  and training job.
* Admin UI: **Model Registry** tab → Activate / Roll back.

In-flight scans keep their existing predictor reference, so activation cannot corrupt a
request that is already running.

---

## 7. Dataset Updates and Automatic Retraining

### 7.1 Submission format

Upload a ZIP from the **Dataset Manifest** tab (analyst or admin). The archive must contain
one or more execution folders with the RanSMAP trace CSVs. Each execution folder must
include `ata_write.csv`; the full six-channel set is recommended.

```
my-update.zip
└── any-label-folder/
    └── execution-001/
        ├── ata_read.csv
        ├── ata_write.csv
        ├── mem_read.csv
        ├── mem_write.csv
        ├── mem_readwrite.csv
        └── mem_exec.csv
```

Choose `benign` or `ransomware` as the submission label. ZIP entries are allow-listed to
`.csv`, `.txt`, `.md`, and `.json`; traversal paths are rejected; size and file-count caps
apply. The archive is hashed and stored under `uploaded_datasets/pending/`.

### 7.2 Approval and retraining

1. Open the **Researcher Console** tab and review pending submissions.
2. Approval moves the archive to `approved/`, creates a training job, and starts the
   background worker automatically.
3. The worker extracts safe features from approved executions, combines them with bundled
   samples (or the cached `dataset/processed/original_300x23` features when mounted), and
   fine-tunes the active model with a low learning rate.
4. A held-out validation split computes micro-F1 and ransomware recall. A candidate is
   auto-promoted only when validation F1 is at least
   `max(0.6, baseline_f1 - RANSMAP_RETRAIN_PROMOTION_TOLERANCE)`.
5. Candidates that pass are activated and audited. Candidates that fail remain staged in
   `saved_models/versions/` for manual inspection; nothing is deleted.
6. Job progress, messages, metrics, and logs appear in the **Model Registry** and
   **Researcher Console** tabs.

Rejection moves the archive to `rejected/` and makes no model changes. Interrupted jobs
are marked failed on startup so the queue cannot become stuck.

---

## 8. Researcher Console and Dataset Updates

The **Researcher Console** tab is the dataset-management workspace and opens directly
in the local console.

### 8.1 Direct six-CSV upload

Select the six RanSMAP channels for one execution directly — no ZIP needed:

```
ata_read.csv • ata_write.csv • mem_read.csv
mem_write.csv • mem_readwrite.csv • mem_exec.csv
```

Choose a name, version, and label (`benign` or `ransomware`). The server validates the trace,
builds a single-execution archive, and places it in the review queue.

### 8.2 ZIP upload

A ZIP may contain one or more execution folders. Each folder must include `ata_write.csv`:

```
my-update.zip
└── any-label-folder/
    └── execution-001/
        ├── ata_read.csv
        ├── ata_write.csv
        ├── mem_read.csv
        ├── mem_write.csv
        ├── mem_readwrite.csv
        └── mem_exec.csv
```

ZIP entries are allow-listed to `.csv`, `.txt`, `.md`, and `.json`; traversal paths are
rejected; size and file-count caps apply.

### 8.3 Approval and retraining

1. Review pending submissions in the **Researcher Console**.
2. **Approve & add** extracts the traces into `dataset/researcher/<label>/...` so they become
   part of the working RanSMAP dataset, then queues an automatic fine-tuning job.
3. The worker fine-tunes the active model with a low learning rate using bundled samples plus
   the approved executions.
4. A candidate is auto-promoted only when validation F1 is at least
   `max(0.6, baseline_f1 - RANSMAP_RETRAIN_PROMOTION_TOLERANCE)`.
5. Candidates that fail remain staged in `saved_models/versions/` for inspection.
6. **Reject** moves the archive to `uploaded_datasets/rejected/` and makes no dataset or model changes.

Job progress, messages, metrics, and logs appear in the Researcher Console and Model Registry tabs.

---

## 9. Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `RANSMAP_DB_PATH` | `backend/ransmap_history.db` | SQLite database path. |
| `RANSMAP_DATASETS_DIR` | `uploaded_datasets` | Submission archive storage. |
| `RANSMAP_RESEARCH_DATASET_DIR` | `dataset/researcher` | Approved researcher traces merged into the working dataset. |
| `RANSMAP_CORS_ORIGINS` | local origins | Comma-separated allowed origins. |
| `RANSMAP_XAI_ENABLED` | `true` | Gradient explanations. |
| `RANSMAP_NOVELTY_ENABLED` | `true` | Unknown-pattern analysis. |
| `RANSMAP_NOVELTY_THRESHOLD` | `65` | Novelty review threshold. |
| `RANSMAP_LLM_ENABLED` | `true` | Enable the post-detection LLM narrative. |
| `RANSMAP_LLM_API_KEY` | unset | Server-side API key; `OPENAI_API_KEY` is also accepted. |
| `RANSMAP_LLM_MODEL` | `gpt-4o-mini` | Chat-completions model name. |
| `RANSMAP_LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL. |
| `RANSMAP_LLM_TIMEOUT_SECONDS` | `30` | Provider timeout before the fallback is used. |
| `RANSMAP_LLM_TEMPERATURE` | `0.2` | Narrative sampling temperature. |
| `RANSMAP_LLM_MAX_TOKENS` | `900` | Maximum narrative length. |
| `RANSMAP_LLM_JSON_MODE` | `true` | Request structured JSON; disable for providers that reject `response_format`. |
| `RANSMAP_LLM_MAX_INPUT_FEATURES` | `8` | Top XAI features sent to the LLM. |
| `RANSMAP_RETRAIN_ENABLED` | `true` | Allow automatic retraining. |
| `RANSMAP_RETRAIN_EPOCHS` | `2` | Fine-tuning epochs per job. |
| `RANSMAP_RETRAIN_BATCH_SIZE` | `8` | Fine-tuning batch size. |
| `RANSMAP_RETRAIN_LEARNING_RATE` | `0.0001` | Fine-tuning learning rate. |
| `RANSMAP_RETRAIN_MIN_SAMPLES` | `2` | Minimum combined training samples. |
| `RANSMAP_RETRAIN_PROMOTION_TOLERANCE` | `0.05` | Maximum allowed F1 drop vs. active model. |
| `RANSMAP_MAX_DATASET_ZIP_MB` | `500` | Uploaded ZIP size cap. |
| `RANSMAP_MAX_DATASET_EXTRACT_MB` | `1000` | Declared extraction cap. |
| `RANSMAP_MAX_DATASET_FILES` | `2000` | Archive file-count cap. |

---

## 10. Running the Research Pipeline

```powershell
python -m research.train --mode binary --repeats 5
python -m research.evaluate_baseline
python -m research.evaluate_hardware
python -m research.evaluate_variants
python -m research.evaluate_mix
```

Set `RANSMAP_DATA_DIR` to the mounted research archive when `dataset/raw` is not present.

---

## 11. Validation and Tests

With the `ransmap311` environment active and `PYTHONPATH` pointing at this directory:

```powershell
# Python syntax
python -m compileall -q backend research

# JavaScript syntax
node --check frontend/js/api.js
node --check frontend/js/chart.js
node --check frontend/js/app.js

# Smoke test: start the server, open the console, run a bundled sample, view XAI + AI explanation, download PDF
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Integration checks used during development covered: direct local access without a
session, sample detection, XAI and unknown-behavior payloads, built-in analyst
explanations, optional external AI narratives with a mocked OpenAI-compatible provider,
PDF
`%PDF` output, analytics aggregates, model listing, direct six-CSV submissions, dataset
approve/reject, background retraining, automatic promotion, and rollback. Test databases
are isolated with `RANSMAP_DB_PATH`.

---

## 12. Troubleshooting

* **`Pillow _imaging` DLL blocked / reportlab fails to import on Windows** — RanSMAP
  installs a text-only PIL compatibility shim in `backend/reports.py`. PDFs do not embed
  raster images, so this is sufficient. Keras continues to import normally.
* **TensorFlow audio microfrontend DLL blocked** — `research/tf_compat.py` installs a
  compatibility stub before TensorFlow loads.
* **`WinError 4551` / Application Control blocks TensorFlow or pandas** — the core native
  extension is not trusted by Smart App Control. Use the prepared `ransmap311` environment,
  or turn Smart App Control off in **Windows Security → App & browser control** and restart
  the server. This is a system policy, not an application error.
* **First detection is slow** — TensorFlow and the CNN-LSTM initialize lazily on the first
  scan (roughly 15–20 seconds). Subsequent scans are much faster.
* **Full dataset is absent** — Detection and retraining anchors fall back to the six bundled
  `samples/` traces. Mount the research archive and set `RANSMAP_DATA_DIR` for full-fidelity
  training.
* **The console should open directly** — it always uses direct local access. If an old
  server process is still running, stop it and restart with `run_app.bat` so the current
  frontend and API are loaded.

---

## 13. Repository Contents & Large Files

This repository ships as **individual source-code files** (not a ZIP). Here is what is
tracked versus what is deliberately excluded from version control:

### Tracked in Git
| Item | Size | Notes |
|------|------|-------|
| `backend/` | ~0.3 MB | FastAPI application + API routes |
| `frontend/` | ~0.2 MB | Vanilla HTML/CSS/JS + vendored Chart.js |
| `research/` | ~0.1 MB | ML pipeline (features, preprocessing, model, training, evaluation) |
| `tests/` | ~0.1 MB | Test suites |
| `samples/` | ~50 MB | Bundled execution traces for tests & live demo (7 samples × 6 CSVs) |
| `saved_models/baseline_binary/` | ~9.5 MB | Shipped CNN-LSTM weights (`model.weights.h5`), scaler, `meta.json` |
| `saved_models/active_model.json` | <1 KB | Active model-version pointer |
| Config & docs | <1 MB | `Dockerfile`, `requirements.txt`, `README.md`, batch scripts, docs |

### Excluded via `.gitignore`
- Virtual environments (`.venv`, `venv`, `.venv311`, …)
- Python bytecode & caches (`__pycache__/`, `*.pyc`, `.pytest_cache/`)
- Secrets & credentials (`.env`, `*.key`, `credentials.json`, …)
- Runtime databases (`*.db`, `*.sqlite`, `backend/*.db`)
- User-uploaded / research datasets (`dataset/`, `uploaded_datasets/`)
- Retrained model candidates (`saved_models/versions/`)
- Archives (`*.zip`, `*.tar`, …), logs, IDE/OS files

### Large files (GitHub-safe)
No single file exceeds GitHub's 100 MB file limit. The largest tracked files are:
- `saved_models/baseline_binary/model.weights.h5` — ~9.5 MB
- `samples/ransomware_wannacry/ata_write.csv` — ~7.1 MB
- `samples/` directory total — ~50 MB

The full RanSMAP research dataset (1,970 executions / 11,819 CSVs, ~several GB) is **not**
included in this repository. Point `RANSMAP_DATA_DIR` at your mounted research archive for
full-fidelity training, per Section 10.

---

## 14. Security

* Never commit API keys, passwords, or secrets. The optional LLM API key is read
  server-side only via the `RANSMAP_LLM_API_KEY` / `OPENAI_API_KEY` environment variable
  and is excluded by `.gitignore` (`.env`).
* The console binds to `127.0.0.1` and uses direct local access — there is no sign-in
  page, session cookie, or authentication API.
* Set server-side secrets with `setx` (persistent) or `$env:` (per-session), never in
  this repository.

