# EvalAgent HTTP API for Dify

This API wraps the EvalAgent pipeline so Dify/Coze workflows can trigger real
benchmark generation and optional model evaluation on the EvalAgent server.

The API does not include the data bundle. It uses the server-side project data:

```text
data/processed/
data/vector_db/academic_5_zvec/ or data/zvec/
data/evaluation_value/full_2500_evaluation_value.jsonl
data/kag/
```

## Start The Service

Local-only safe mode:

```bash
cd /home/tju/academic_benchmark_retrieval
.venv/bin/python scripts/api/evalagent_http_server.py --host 127.0.0.1 --port 18080
```

Public workflow mode with token protection:

```bash
cd /home/tju/academic_benchmark_retrieval
export EVALAGENT_API_TOKEN='<set-a-private-token>'
.venv/bin/python scripts/api/evalagent_http_server.py --host 0.0.0.0 --port 18080
```

When auth is enabled, Dify should send either:

```text
Authorization: Bearer <token>
```

or:

```text
X-API-Token: <token>
```

## Health Check

```bash
curl http://127.0.0.1:18080/health
```

## Benchmark-Only Run

```bash
curl -X POST http://127.0.0.1:18080/run_evalagent \
  -H 'Content-Type: application/json' \
  -d '{
    "requirement": "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 5 examples.",
    "benchmark_size": 5,
    "run_model_evaluation": false,
    "wait": true
  }'
```

## Full Evaluation Run

Only use this when the target provider key is set in the service environment.

```bash
curl -X POST http://127.0.0.1:18080/run_evalagent \
  -H 'Content-Type: application/json' \
  -d '{
    "requirement": "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 5 examples.",
    "benchmark_size": 5,
    "model_key": "qwen_vl_plus",
    "run_model_evaluation": true,
    "eval_limit": 5,
    "prediction_workers": 2,
    "judge_workers": 2,
    "wait": true,
    "timeout_seconds": 1200
  }'
```

## Async Run

Use this when the Dify HTTP node has a short timeout:

```json
{
  "requirement": "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 20 examples.",
  "benchmark_size": 20,
  "run_model_evaluation": false,
  "wait": false
}
```

The response contains:

```json
{
  "status": "running",
  "run_id": "dify_...",
  "status_url": "/runs/dify_..."
}
```

Then check:

```bash
curl http://127.0.0.1:18080/runs/<run_id>
```

## Dify Workflow Shape

```text
Start
-> LLM parameter normalization
-> HTTP Request: POST /run_evalagent
-> Output real run_id, quality_status, benchmark path, report.md, report.docx
```

The workflow passes only parameters. EvalAgent data, API keys, and pipeline
commands stay on the server.
