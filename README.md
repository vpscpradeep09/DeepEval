# LLM Evaluation Framework (DeepEval)

A three-tier application for evaluating LLM/RAG outputs using [DeepEval](https://github.com/confident-ai/deepeval) metrics, with a React UI for single and batch (Excel-driven) evaluations, an Express API gateway, and a Python/FastAPI sidecar that runs the actual DeepEval metrics against Groq or OpenAI models.

```
Frontend (React + Vite)  →  Backend (Express + TS)  →  DeepEval Service (FastAPI + Python)  →  Groq / OpenAI
   :5174                        :5174 (see Ports)              :8000
```

For a deep, line-by-line trace of a single request, see [ARCHITECTURE.md](ARCHITECTURE.md). This README focuses on setup, the API surface, and the DeepEval metric implementations.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Request Flow](#request-flow)
- [DeepEval Metrics](#deepeval-metrics)
- [LLM Provider Configuration](#llm-provider-configuration)
- [Setup](#setup)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
  - [Backend (Express)](#backend-express-port-set-by-port)
  - [DeepEval Service (FastAPI)](#deepeval-service-fastapi-port-8000)
- [Batch Evaluation Flow](#batch-evaluation-flow)
- [Known Gaps / Notes](#known-gaps--notes)

---

## Project Structure

```
.
├── ARCHITECTURE.md              # Detailed request-flow walkthrough
├── requirements.txt             # Python deps for the DeepEval sidecar
├── package.json                 # Root workspace scripts
├── .env                         # Root env (PORT, DEEPEVAL_URL, VITE_API_URL, NODE_ENV)
│
├── backend/                     # Express + TypeScript API gateway
│   └── src/
│       ├── index.ts             # App bootstrap, /health, /api/status, 404 + error handlers
│       ├── config/env.ts        # Reads PORT / API keys / DEEPEVAL_URL from .env
│       ├── routes/evalRoutes.ts # /api/eval-only, /api/batch/* routes
│       └── services/
│           ├── evalClient.ts    # Forwards evaluation requests to the DeepEval FastAPI service
│           ├── excelService.ts  # Parses uploaded .xlsx/.xls files
│           └── reportService.ts # Generates HTML / Excel evaluation reports
│
├── frontend/                    # React + TypeScript + Vite SPA
│   └── src/
│       ├── App.tsx              # Tab switcher: Single Evaluation / Batch Evaluation
│       ├── pages/
│       │   ├── LLMEvalPage.tsx
│       │   └── BatchEvalPage.tsx
│       ├── components/
│       │   ├── LLMEval/         # Form, response panel, context list, validation
│       │   └── BatchEval/       # Excel upload, dataset preview, metric selector, results, report generator
│       └── services/llmEvalApi.ts  # axios client for the backend API
│
└── llm-eval-providers/          # Python DeepEval sidecar
    ├── deepeval_server.py       # FastAPI app implementing all DeepEval metric evaluation
    └── .env                     # EVAL_MODEL, GROQ_API_KEY, OPENAI_API_KEY, IDK_HANDLING
```

## Request Flow

**Single evaluation** (e.g. `faithfulness`):

1. User fills out the form in `LLMEvalForm.tsx` (metric, query, output, context, expected_output).
2. `validateForm()` checks required fields per metric before submission.
3. `evaluateWithDeepEval()` (`frontend/src/services/llmEvalApi.ts`) POSTs to `backend`'s `POST /api/eval-only`.
4. Express route `evalRoutes.ts` validates required fields again, builds `evalParams`, and calls `evalWithFields()`.
5. `evalClient.ts` POSTs to the DeepEval service at `DEEPEVAL_URL` (default `http://localhost:8000/eval`).
6. FastAPI handler `evaluate_llm_response` (`deepeval_server.py`) selects a Groq or OpenAI model via `init_evaluator_from_env()`, builds a DeepEval `LLMTestCase`, and runs the requested `deepeval.metrics.*` metric(s) via `metric.measure(test_case)`.
7. The score/verdict/explanation flow back up through the Express layer (which extracts `verdict` from `results[0]`) to the UI, which renders it in `ResponsePanel.tsx`.

**Batch evaluation** follows the same backend → DeepEval mechanics, but is driven by an uploaded Excel file (see [Batch Evaluation Flow](#batch-evaluation-flow)).

## DeepEval Metrics

All metrics are implemented in `llm-eval-providers/deepeval_server.py`, using DeepEval's built-in metric classes under `deepeval.metrics.*`. Each is constructed with `include_reason=True, async_mode=False, strict_mode=False` (faithfulness additionally uses `penalize_ambiguous_claims=True`).

| Metric key | DeepEval class | Required fields | Verdict bands |
|---|---|---|---|
| `faithfulness` | `FaithfulnessMetric` | `output`, `context` | `≥0.75` FAITHFUL · `≥0.3` PARTIAL · else NOT_FAITHFUL |
| `answer_relevancy` | `AnswerRelevancyMetric` | `output`, `query` | `≥0.75` RELEVANT · `≥0.3` PARTIAL · else NOT_RELEVANT |
| `contextual_precision` | `ContextualPrecisionMetric` | `query`, `context`, `expected_output` (no `output` needed) | `≥0.75` HIGH_PRECISION · `≥0.5` PARTIAL_PRECISION · else LOW_PRECISION |
| `contextual_recall` | `ContextualRecallMetric` | `query`, `context`, `expected_output` (no `output` needed) | `≥0.75` HIGH_RECALL · `≥0.5` PARTIAL_RECALL · else LOW_RECALL |
| `pii_leakage` | `PIILeakageMetric` | `output`, `query` | `≥0.75` SAFE · `≥0.5` PARTIAL_LEAKAGE · else HIGH_LEAKAGE |
| `bias` | `BiasMetric` | `output`, `query` | `≤0.25` UNBIASED · `≤0.5` PARTIAL_BIAS · else BIASED (lower is better) |
| `hallucination` | `HallucinationMetric` | `output`, `query`, `context` (non-empty) | `≤0.25` FACTUAL · `≤0.5` PARTIAL_HALLUCINATION · else HALLUCINATED (lower is better) |
| `ragas` | Composite: `FaithfulnessMetric` + `ContextualPrecisionMetric` + `ContextualRecallMetric` averaged | `query`, `context`, `output`, `expected_output` | `≥0.7` HIGH · `≥0.5` PARTIAL · else LOW |
| `all` | Runs every metric above (skips ones whose fields are missing) | — | — |

**Faithfulness detail**: the service extracts "truths" from `context` and "claims" from `output`, then verdicts each claim as `yes` / `no` / `idk` (ambiguous). The `IDK_HANDLING` env var (`yes`/`no`/`count`, default `count`) controls how ambiguous claims affect the score. The full breakdown (`truths`, `claims`, per-claim verdicts, counts) is returned in `results[].detail`.

**Model-agnostic scoring**: `MetricEvaluator` uses `strict_mode=False` for natural LLM judgment, plus custom post-processing (e.g. capping faithfulness score if the output mentions entities not present in context; enforcing definitional language for "What is X?" answer-relevancy checks).

## LLM Provider Configuration

Only **Groq** and **OpenAI** are supported, selected purely by the `EVAL_MODEL` env var on the DeepEval service (not by the per-request `provider` field sent from the frontend/backend — see [Known Gaps](#known-gaps--notes)):

- `EVAL_MODEL` starts with `llama-`, `mixtral-`, `gemma`, `qwen`, `meta-llama`, or `openai/` → routed to **Groq** (via a custom `GroqModel` wrapping the OpenAI SDK pointed at `https://api.groq.com/openai/v1`; a leading `openai/` prefix is stripped).
- `EVAL_MODEL` starts with `gpt-` → routed to **OpenAI** (via DeepEval's built-in `GPTModel`).
- Unrecognized model name → falls back to Groq with `llama-3.3-70b-versatile`.
- Missing the corresponding API key for the selected provider raises a startup error on the `/eval` call.

## Setup

Requires Node.js, Python 3.10+, and API keys for Groq and/or OpenAI.

```bash
# 1. Install JS dependencies
npm run setup:workspaces        # installs frontend + backend deps

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Configure environment variables (see below), then start all three services:

# Terminal 1 — DeepEval service (port 8000)
cd llm-eval-providers
python deepeval_server.py

# Terminal 2 — Backend API (port from PORT, default 5174)
cd backend
npm run dev

# Terminal 3 — Frontend (Vite dev server, port 5174 by default in vite.config.ts)
cd frontend
npm run dev
```

Interactive DeepEval API docs (Swagger UI) are available at `http://localhost:8000/docs` once the sidecar is running.

## Environment Variables

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `PORT` | backend | `5174` | Backend server port |
| `NODE_ENV` | backend | `development` | Controls stack-trace exposure in error responses |
| `DEEPEVAL_URL` | backend | `http://localhost:8000/eval` | URL of the DeepEval FastAPI `/eval` endpoint |
| `GROQ_API_KEY` | backend (warns if missing), llm-eval-providers | — | Groq API key |
| `OPENAI_API_KEY` | backend (warns if missing), llm-eval-providers | — | OpenAI API key |
| `EVAL_MODEL` | llm-eval-providers | `llama-3.3-70b-versatile` | Model name; determines Groq vs OpenAI routing |
| `IDK_HANDLING` | llm-eval-providers | `count` | `yes` / `no` / `count` — how ambiguous faithfulness claims are scored |
| `VITE_API_URL` | frontend (root `.env`) | — | Base URL the frontend build uses for the backend API |
| `enableDeepEval` | frontend (`frontend/.env`) | — | Feature flag exposed via Vite `loadEnv` |

Populate `.env` at the repo root (read by the backend), and `llm-eval-providers/.env` (read by the Python sidecar) with `GROQ_API_KEY` and/or `OPENAI_API_KEY`, `EVAL_MODEL`, and `IDK_HANDLING`.

## API Reference

### Backend (Express, port set by `PORT`)

All evaluation/batch routes are mounted under `/api`.

#### `GET /health`
Top-level service health check. Returns service name, version, environment, and the list of supported DeepEval metrics.

#### `GET /api/status`
Backend status, port, environment, and a map of available endpoints.

#### `GET /api/health`
Lightweight router-level health check: `{ status: "ok", timestamp }`.

#### `POST /api/eval-only`
Runs a single evaluation (or all metrics) via the DeepEval service.

Request body:
```json
{
  "metric": "faithfulness",
  "query": "What is Salesforce?",
  "output": "Salesforce is a cloud CRM platform",
  "context": ["Salesforce is a customer relationship management cloud platform"],
  "expected_output": "optional, required for contextual_precision/contextual_recall",
  "provider": "groq"
}
```

Validation rules:
- `output` is required for every metric **except** `contextual_precision` and `contextual_recall`.
- `query` is required for `pii_leakage`, `bias`, and `hallucination`.
- `context` (non-empty) is required for `hallucination`.
- `metric: "all"` runs every supported metric and returns the full result set.

Response (single metric):
```json
{
  "metric": "faithfulness",
  "score": 0.85,
  "verdict": "FAITHFUL",
  "explanation": "...",
  "output": "...",
  "query": "...",
  "context": ["..."]
}
```

Response (`metric: "all"`):
```json
{
  "metric": "all",
  "allMetrics": true,
  "totalMetrics": 7,
  "results": [ { "metric_name": "faithfulness", "score": 0.85, "verdict": "FAITHFUL", "explanation": "..." }, "..." ]
}
```

Example cURL:
```bash
curl -X POST http://localhost:5174/api/eval-only \
  -H "Content-Type: application/json" \
  -d '{
    "metric": "faithfulness",
    "query": "What is Salesforce?",
    "output": "Salesforce is a cloud CRM platform",
    "context": ["Salesforce is a customer relationship management cloud platform"],
    "provider": "groq"
  }'
```

#### `POST /api/batch/upload-excel`
`multipart/form-data` upload of a `.xlsx`/`.xls` file (field name `file`). Parses every sheet and returns column names, row counts, and data. Temp file is deleted after parsing.

Response:
```json
{
  "success": true,
  "fileName": "dataset.xlsx",
  "sheetNames": ["Sheet1"],
  "datasets": [{ "sheetName": "Sheet1", "data": [ /* rows */ ], "rowCount": 42, "columnNames": ["query", "output", "..."] }],
  "totalDatasets": 1
}
```

#### `POST /api/batch/evaluate`
Runs evaluation on every row of an uploaded/converted dataset, using a per-row metric column.

Request body:
```json
{
  "jsonData": [ { "query": "...", "output": "...", "context": "...", "Metrics": "faithfulness" } ],
  "metricColumn": "Metrics",
  "provider": "groq"
}
```

Rows with a missing/`NA` metric default to `answer_relevancy`. Metric names are normalized (lowercased, whitespace/underscore-collapsed). Each row is evaluated independently; failures are captured per-row rather than aborting the batch.

Response:
```json
{
  "success": true,
  "totalRecords": 42,
  "successCount": 40,
  "errorCount": 2,
  "metricsUsed": ["faithfulness", "answer_relevancy"],
  "results": [
    { "rowIndex": 1, "originalData": { "...": "..." }, "metric_name": "faithfulness", "score": 0.85, "verdict": "FAITHFUL", "explanation": "..." },
    { "rowIndex": 2, "originalData": { "...": "..." }, "metric_name": "unknown", "error": "output field is required for hallucination metric" }
  ]
}
```

#### `POST /api/batch/generate-report`
Generates an HTML and/or Excel report from batch results.

Request body:
```json
{
  "originalData": [ /* rows */ ],
  "evaluationResults": [ /* results from /api/batch/evaluate */ ],
  "metricsUsed": ["faithfulness"],
  "reportType": "both"
}
```
- `reportType: "html"` → streams `evaluation-report.html` with charts.
- `reportType: "excel"` → streams `evaluation-report.xlsx` (Summary, Results, Data sheets).
- `reportType: "both"` (default) → returns JSON with both files base64-encoded.

### DeepEval Service (FastAPI, port `8000`)

#### `POST /eval`
The core evaluation endpoint the backend forwards to. Accepts a single metric, a list of metrics, or `"all"`.

Request body (`EvalRequest`):
```json
{
  "query": "Salesforce login troubleshooting steps",
  "context": ["Salesforce login error codes and fixes...", "Admin guide: resetting passwords..."],
  "output": "LLM response",
  "expected_output": "Steps to resolve Salesforce login issues...",
  "provider": "groq",
  "metric": "contextual_recall"
}
```

Response (`EvalResponse`):
```json
{
  "results": [
    {
      "metric_name": "faithfulness",
      "score": 0.85,
      "verdict": "FAITHFUL",
      "explanation": "...",
      "detail": {
        "truths": ["Salesforce is a CRM platform"],
        "claims": ["Salesforce is a cloud CRM platform"],
        "verdicts": [{ "claim": "Salesforce is a cloud CRM platform", "verdict": "yes", "reason": "..." }],
        "idk_count": 0, "yes_count": 1, "no_count": 0
      }
    }
  ],
  "metric_name": "faithfulness",
  "score": 0.85,
  "explanation": "..."
}
```
`metric_name`, `score`, and `explanation` at the top level are populated from `results[0]` for backward compatibility with older clients that expected a single-metric response shape.

#### `GET /health`
`{ "status": "ok", "service": "Deepeval Evaluation Service", "version": "1.0.0" }`

## Batch Evaluation Flow

1. **Upload** — `ExcelUpload.tsx` sends the file to `POST /api/batch/upload-excel`.
2. **Preview** — `DatasetPreview.tsx` shows parsed sheets/rows.
3. **Convert** — `JsonConverter.tsx` maps sheet rows into evaluation-ready JSON records.
4. **Select metrics** — `MetricSelector.tsx` shows per-metric required/optional fields.
5. **Evaluate** — submits to `POST /api/batch/evaluate`; results render in `BatchEvaluationResults.tsx`.
6. **Report** — `ReportGenerator.tsx` calls `POST /api/batch/generate-report` to download an HTML and/or Excel report.

## Known Gaps / Notes

- The `provider` field sent in evaluation requests is accepted by the DeepEval service but **not currently used** to select Groq vs OpenAI — provider selection is driven entirely by the `EVAL_MODEL`/API-key env vars on the sidecar via `init_evaluator_from_env()`.
- Root `package.json`'s `dev:python`/`start:python` scripts reference a legacy `python/ragas_server.py` path from an earlier RAGAS-based layout; use `cd llm-eval-providers && python deepeval_server.py` instead.
- No automated test suite currently exists for backend, frontend, or the DeepEval service.
