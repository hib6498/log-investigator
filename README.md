# Log Investigator

Log Investigator is an agentic log analysis service built with FastAPI and LangGraph, with a Next.js web interface. Given a short description of an incident and a time range, it queries application logs stored in MariaDB, detects the anomalous period, groups errors, traces failing requests across services and builds a timeline of events. An LLM then proposes a root cause, and a deterministic verifier checks that claim against the logs themselves. A claim that cannot be verified is rejected, and the system tries again with feedback before falling back to a rule-based answer. The result is returned as structured JSON or as a Markdown report.

There are two engines behind the same result format:

- **Fixed pipeline**: collects evidence once, makes one model call, verifies, retries once with feedback, then falls back to a rule-based hypothesis.
- **Agent** (LangGraph): starts from the same evidence, then lets the model choose which extra evidence to look at (five read-only tools) before it proposes a cause. Every step is streamed live, every run is stored, and the run can pause for a human to approve or correct an uncertain answer.

The web interface lets you see errors over time, run investigations with either engine, watch the agent work step by step, search raw logs, and follow a single request across services.

## Data

The system works on structured application logs stored in a single MariaDB table named `logs`, with one row per log line. Logs come from a chain of services that handle each request in order (`api-gateway`, `auth-service`, `order-service`, `db-service`), and every line carries a request ID so that a request can be followed across services.

| Column | Type | Description |
|---|---|---|
| `id` | BIGINT | Auto-incrementing primary key |
| `ts` | DATETIME(3) | Timestamp with millisecond precision |
| `service` | VARCHAR(50) | Service that emitted the line |
| `level` | VARCHAR(10) | Log level such as `INFO`, `WARN` or `ERROR` |
| `request_id` | CHAR(36) | UUID shared by all lines of one request |
| `message` | TEXT | Free-text log message |
| `error_type` | VARCHAR(50) | Error code such as `DB_CONNECTION_FAILED` or `TIMEOUT` (null for healthy lines) |
| `latency_ms` | INT | Latency of the operation in milliseconds |

The included generator produces synthetic data in this format, but any logs loaded into this table can be investigated. Timestamps have no timezone and are treated as plain wall-clock values everywhere.

## How It Works

### Fixed pipeline

1. Detect the anomalous time window inside the requested range.
2. Collect evidence for the window: per-service counts, grouped error messages, traces of failing requests and a timeline of when each error first appeared.
3. Ask the model for a root cause hypothesis.
4. Verify the hypothesis against the logs. If it fails, ask again once with the failed attempt and the verifier's findings in the prompt.
5. If it still fails, or the model is unavailable, return a rule-based hypothesis.

### Agent

1. **collect**: the same anomaly detection and evidence as above. If no anomaly is found the run ends here.
2. **plan**: the model sees the evidence and the observations so far, and either picks a tool or decides it has enough.
3. **run_tool**: the chosen tool runs and its result is added to the observations. The loop repeats up to `AGENT_MAX_TOOL_CALLS` times per attempt.
4. **propose**: the model proposes a root cause from everything it has seen.
5. **verify**: the deterministic verifier checks the claim. If it fails and attempts remain (`AGENT_MAX_ATTEMPTS`), the rejected hypothesis and the verifier's findings go back to the model for another attempt.
6. **fallback**: when attempts run out, or the model keeps failing, a rule-based hypothesis is used.
7. **await_review**: if the run was started with review on and the answer is uncertain, the run pauses here for a human decision (see Human Review).
8. **finalize**: the result is assembled in the same shape as the fixed pipeline's.

The agent's tools are read-only and bound to the investigated window:

| Tool | What it returns |
|---|---|
| `get_error_groups` | Grouped error messages, optionally for one service |
| `search_logs` | Matching log lines, filtered by service, level, error type or message text |
| `trace_request` | All lines of one request across services, in order |
| `compare_windows` | Error counts in the window against the minutes before it, to tell new failures from background noise |
| `latency_by_service` | Average latency per service in the window against before it |

Log text is passed to the model as fenced data, and the fence markers are stripped from the log content, so a log line cannot close the fence and pose as an instruction. Tool results are size-capped, and the prompt is trimmed to `AGENT_PROMPT_CHARS` so it stays inside the model's context window.

### Verification

A hypothesis is verified only if all four checks pass:

1. The claimed service and error type really occur in the window (error groups below 10% of the largest group are ignored as background noise).
2. The claim appeared first, within one second, among the error groups that occur in the same requests as the claim. Downstream symptoms fail this check, and an unrelated earlier burst elsewhere in the window does not block the real cause.
3. The claimed error is present in at least half of the failing requests.
4. The claimed error is new: it occurs clearly more often in the window than in the stretch just before it (at least twice as often and at least 5 lines more than the earlier rate predicts). A steady background error is rejected. When fewer than 5 minutes of log precede the window (for example, it starts inside the window) there is nothing to compare with, and the claim is not judged on this check.

**When request ids cannot link log lines** (fewer than 10% of the ids appear under more than one service, as in the RCAEval logs), checks 2 and 3 only compare a claim with itself. The system then never reports a root cause as verified. A claim that passes is marked `unverifiable`: it is returned as a lead for human review, its confidence is capped at 0.3 (`UNVERIFIABLE_CONFIDENCE_CAP`), and the result carries `leads`, the per-service log-rate signals (`LOG_SILENCE`, `LOG_STARTED`, `LOG_RATE_DROP`, `LOG_RATE_SURGE`). A claim is rejected when another service's log rate changed clearly more than the claimed service's own. A rule-based fallback answer that fails verification is flagged for review too.

### Human review

A run started with review on pauses before it finalizes when any of these is true:

- the answer came from the rule-based fallback
- the answer did not pass verification
- the model's confidence is below `AGENT_REVIEW_CONFIDENCE` (default 0.6)

The reviewer sees the proposed cause, why it was flagged and the candidate causes from the timeline. They can approve the answer, or pick a different cause with an optional note. An override is checked against the logs like any other claim, and the result shows whether the logs support the human's choice. The result records the decision, who proposed what, and the reasons for the pause.

Runs that do not ask for review never pause, which is how the evaluation runs.

### Stored runs

Agent runs started from the API are stored in a SQLite file (`AGENT_DB_PATH`, default `data/agent_checkpoints.sqlite`) under an `investigation_id`. A stored run can be read back after the server restarts, including one that is waiting for review.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker and Docker Compose (for the MariaDB database)
- Node.js 18.17 or newer (for the web interface)
- An OpenAI-compatible LLM endpoint: a hosted API (the default configuration uses Google Gemini) or a local server such as Ollama

## Setup

### Backend

1. Install dependencies:

   ```
   uv sync
   ```

2. Start the database:

   ```
   docker compose up -d
   ```

   This starts a MariaDB 11 container with the database `logsdb`, user `loguser` and password `logpass`, exposed on port 3306.

3. Create the `logs` table by running `scripts/schema.sql` against the database:

   ```
   docker exec -i mariadb mariadb -uloguser -plogpass logsdb < scripts/schema.sql
   ```

4. Create your environment file:

   ```
   cp .env.example .env
   ```

   Then edit `.env`. The first four settings are the minimum:

   | Variable | Description |
   |---|---|
   | `DB_URL` | SQLAlchemy connection string for the database |
   | `LLM_BASE_URL` | Base URL of an OpenAI-compatible API |
   | `LLM_API_KEY` | API key for the LLM provider |
   | `LLM_MODEL` | Model name to use, for example `gemini-2.5-flash` |
   | `LLM_FALLBACK_*`, `LLM_FALLBACK2_*`, `LLM_FALLBACK3_*` | Optional. Up to three more providers, each with `BASE_URL`, `API_KEY` and `MODEL`. See LLM providers and failover |
   | `LLM_MODE` | `failover` (default), `primary`, `fallback`, `fallback2` or `fallback3`. The last four use only that one provider |
   | `LLM_BREAKER_SECONDS` | How long a failed provider is skipped. Default 60 |
   | `LLM_STRUCTURED_METHOD` | How the agent asks for structured output: `auto` (default), `function_calling` or `json_schema`. `auto` uses `json_schema` for local servers and `function_calling` otherwise |
   | `AGENT_MAX_ATTEMPTS` | Hypothesis attempts before the rule-based fallback. Default 3 |
   | `AGENT_MAX_TOOL_CALLS` | Tool calls the agent may make per attempt. Default 6 |
   | `AGENT_MAX_TOTAL_TOOL_CALLS` | Tool calls the agent may make in the whole run, across all attempts. Default 12 |
   | `AGENT_PROMPT_CHARS` | Largest prompt the agent sends, in characters (about 3 per token). Keep it well under the model's real context window. Default 16000 |
   | `AGENT_REVIEW_CONFIDENCE` | Confidence below which a run that asked for review pauses. Default 0.6 |
   | `AGENT_DB_PATH` | SQLite file for stored agent runs. Default `data/agent_checkpoints.sqlite` |
   | `CORS_ORIGINS` | Optional. Comma-separated origins allowed to call the API directly from a browser, for example `http://localhost:3000`. Not needed when using the frontend's built-in proxy |

   To see which models your key can access, run `uv run python -m scripts.list_models`.

### LLM providers and failover

The fixed pipeline and the agent share one provider chain. Providers are tried in order (primary, then the fallbacks) and the first that answers wins.

- Only "busy or down" errors fail over: rate limits, server errors, timeouts, connection errors and "high demand" replies.
- Configuration errors, such as a wrong key or model name, are raised immediately, so a fallback never hides them.
- A provider that failed is skipped for `LLM_BREAKER_SECONDS`, so later calls do not wait for another timeout.
- `GET /llm/status` shows which providers are configured and which are currently skipped. It never shows keys.

`uv run python -m scripts.ping_chain` checks the chain live and shows which provider answered.

### Using a local model (Ollama)

Any local server that speaks the OpenAI API works. For Ollama:

1. Make the context window large enough. The `/v1` endpoint cannot set it per request, so set it in the model itself. Create a `Modelfile`:

   ```
   FROM <your base model>
   PARAMETER num_ctx 32768
   PARAMETER num_predict 1024
   PARAMETER temperature 0
   ```

   Then create the model under a new name and use that name in `.env`:

   ```
   ollama create my-log-model -f Modelfile
   ```

   ```
   LLM_FALLBACK3_BASE_URL=http://localhost:11434/v1
   LLM_FALLBACK3_API_KEY=ollama
   LLM_FALLBACK3_MODEL=my-log-model
   LLM_MODE=fallback3
   ```

2. Check that it took effect: run an investigation and look at `ollama ps`. The CONTEXT column should show the size you set.

For local servers the app turns model "thinking" off (reasoning models would otherwise spend the whole token budget on hidden reasoning and return an empty reply) and asks the agent for schema-constrained output. Small local models are the weakest part of the agent; expect more retries and fallbacks than with a hosted model.

### Frontend

```
cd frontend
npm install
cp .env.local.example .env.local
```

On Windows, use `copy .env.local.example .env.local` for the last command.

`.env.local` contains one setting:

| Variable | Description |
|---|---|
| `API_URL` | Where the FastAPI backend runs. The frontend proxies `/api/*` to this address. Default `http://127.0.0.1:8000` |

## Generating Sample Data

`app/generator.py` populates the database with fake log records. Each request passes through `api-gateway`, `auth-service`, `order-service` and `db-service`, and a 12 minute incident is injected into the data at 14:05 on 2026-10-01.

```
uv run python -m app.generator
```

Options:

| Flag | Description | Default |
|---|---|---|
| `--n` | Number of requests to generate | `20000` |
| `--kind` | Incident type: `db_failure`, `auth_failure` or `high_latency` | `db_failure` |
| `--truncate` | Empty the `logs` table before generating | off |

Example:

```
uv run python -m app.generator --n 20000 --kind db_failure --truncate
```

The evaluation uses richer synthetic data (several incidents, decoys, background noise). See Evaluation.

## Running the Project

Run the backend and the frontend in two terminals, from the project root.

**Terminal 1: database, sample data and API**

```
docker compose up -d
uv run python -m app.generator --n 20000 --kind db_failure --truncate
uv run uvicorn app.main:app
```

The API is available at `http://127.0.0.1:8000`, and interactive documentation is served at `http://127.0.0.1:8000/docs`.

**Terminal 2: web interface**

```
cd frontend
npm run dev
```

Open `http://localhost:3000`. The green dot in the header shows that the frontend can reach the API.

For a production build of the frontend, run `npm run build` followed by `npm start` inside `frontend/`.

## Using the Web Interface

| Page | Path | What it does |
|---|---|---|
| Dashboard | `/` | Row count, data range and a chart of errors and warnings over time. Drag across the chart to zoom, then jump to Investigate or Logs for that period |
| Investigate | `/investigate` | Enter a description and a time range, choose an engine, run an investigation and read the result: root cause, verification status, propagation path, timeline, attempts, services and error groups, request traces, the Markdown report and the raw JSON |
| Logs | `/logs` | Filter raw log lines by time, service, level, error type, request id and message text, with paging. Filters are kept in the URL |
| Request trace | `/requests/<request-id>` | Every log line of one request across services, in order, with time offsets |

**Engine.** The Investigate page has an Engine switch:

- *Fixed pipeline* runs the fixed steps and shows the result when it is done.
- *Agent* streams the run live. The trace panel shows each step as it happens: the model's chosen tool and why, a preview of each tool result, the proposed cause with its confidence, and the verification outcome. A Stop button ends the run between steps.

**Review.** In Agent mode, "Pause for my review when the answer is uncertain" is on by default. When the run pauses, a review card shows the proposed cause and the reasons it was flagged. Approve it, or choose a different cause from the candidates, with an optional note. The finished result is marked as approved or overridden by a human, and an override shows what the model had proposed.

**Links.** An investigation can be started from a link by adding `run=1`, for example `/investigate?description=checkout%20failing&start=2026-10-01T00:00&end=2026-10-01T23:59&run=1`. Add `mode=agent` to use the agent. When an agent run finishes or pauses, the page puts `investigation=<id>` in the URL; reloading or sharing that link reopens the stored run with its full trace, including a run that is still waiting for review. Running the same investigation again can give a slightly different model answer.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/investigate` | Fixed pipeline: run an investigation and return the full structured result as JSON |
| POST | `/investigate/report` | Fixed pipeline: return a Markdown report |
| POST | `/report/render` | Render the Markdown report for a result you already have (the JSON from an investigation endpoint), without running a new investigation |
| POST | `/investigate/agent` | Agent: run an investigation and return the result, plus an `agent` summary (counts and steps) and an `investigation_id`. The run is stored |
| POST | `/investigate/agent/report` | Agent: return a Markdown report. Not stored |
| POST | `/investigate/agent/stream` | Agent: stream the run as Server-Sent Events (see below). The run is stored |
| GET | `/investigations/{id}` | A stored agent run: its steps and, when finished, its result. If the run waits for a human, `review` holds what it is waiting for |
| POST | `/investigations/{id}/resume` | Continue a run that is waiting for a human decision. Streams the same events as the stream endpoint |
| GET | `/llm/status` | Configured LLM providers and which are currently skipped |
| GET | `/meta` | Data time range, row count, and the distinct services, levels and error types |
| GET | `/logs/overview` | Error, warning and total counts per time bucket, for charts |
| GET | `/logs` | Filterable, paginated log lines |
| GET | `/requests/{request_id}` | All log lines of one request across services, in time order |

Request body for all investigation endpoints:

```json
{
  "description": "Users reported checkout failures around 2 PM",
  "start": "2026-10-01T00:00:00",
  "end": "2026-10-01T23:59:59"
}
```

The description must not be blank, `end` must be after `start`, and the range is limited to 31 days. Invalid input returns 422 with the error attached to the field. If no anomaly is found in the given range, the response has the status `no_anomaly_found`.

The stream endpoint also accepts `"review": true` to let the run pause for a human decision. It defaults to `false`.

Example:

```
curl -X POST http://127.0.0.1:8000/investigate/report \
  -H "Content-Type: application/json" \
  -d '{"description": "Users reported checkout failures around 2 PM", "start": "2026-10-01T00:00:00", "end": "2026-10-01T23:59:59"}'
```

### Streaming and review

`POST /investigate/agent/stream` and `POST /investigations/{id}/resume` answer with Server-Sent Events. Use `curl -N` to see them arrive as they happen:

```
curl -N -X POST http://127.0.0.1:8000/investigate/agent/stream \
  -H "Content-Type: application/json" \
  -d '{"description": "Users reported checkout failures around 2 PM", "start": "2026-10-01T00:00:00", "end": "2026-10-01T23:59:59", "review": true}'
```

| Event | Data |
|---|---|
| `start` | `{"investigation_id": "..."}` |
| `step` | One agent step: `node`, `at` and the fields of that node, such as `action` and `thought` (plan), `tool`, `args` and `preview` (run_tool), `hypothesis` (propose), `verification` (verify) |
| `review` | The run is paused and needs a decision: `investigation_id`, `reasons`, `hypothesis`, `verification` and `candidates`. The stream ends after it |
| `result` | The final result, the same as `POST /investigate/agent` returns |
| `error` | `{"message": "..."}`. The stream ends after it |

To answer a paused run, post a decision to `/investigations/{id}/resume`:

```
curl -N -X POST http://127.0.0.1:8000/investigations/<investigation_id>/resume \
  -H "Content-Type: application/json" \
  -d '{"action": "override", "service": "db-service", "error_type": "DB_CONNECTION_FAILED", "note": "checked the deploy log"}'
```

| Field | Description |
|---|---|
| `action` | `approve` or `override` |
| `service`, `error_type` | Required for `override`: the cause the reviewer picked |
| `note` | Optional, up to 500 characters |

It returns 404 for an unknown id, 409 if the run is not waiting for a review, and 422 for an invalid decision, for example an override without a service and error type. The id must be a UUID.

### Result fields

Besides the evidence (`period`, `services`, `error_groups`, `traces`, `timeline`), the result contains:

| Field | Description |
|---|---|
| `hypothesis` | `root_cause_service`, `root_cause_error_type`, `explanation`, `propagation_path`, `confidence` and `source`: `llm`, `rule_based_fallback` or `human_override` |
| `verification` | The verifier's checks and the overall `verified` flag (`unverifiable` when the logs cannot confirm the claim) |
| `hypothesis.needs_review`, `review_reason`, `fallback_reason` | Set when the answer is a lead for human review (confidence capped). `fallback_reason` says why the rule-based fallback ran: `verify_failed` or `llm_error:<stage>:<ExceptionType>` |
| `signals`, `leads` | Per-service log-rate changes in the window, strongest first. `leads` repeats them when the answer needs review |
| `attempts` | Every hypothesis tried, with its verification |
| `agent` | Agent runs only: `engine`, `tool_calls`, `llm_calls` and the ordered `steps` |
| `investigation_id` | Agent runs only: the id to read the run back with |
| `review` | Only after a human decision: `action`, `note`, `reasons` and the original proposal |

### Explorer endpoints

| Endpoint | Parameters |
|---|---|
| `/logs/overview` | `start`, `end` (required); `bucket_minutes` (1, 5, 15, 30 or 60; chosen automatically if omitted); `service` |
| `/logs` | `start`, `end` (required); `service`, `level`, `error_type`, `request_id`, `q` (text contained in the message); `order` (`asc` or `desc`); `limit` (1 to 500, default 100); `offset` |
| `/requests/{request_id}` | `request_id` must be a UUID. Returns 404 if no lines exist for it |

All read-only endpoints use bound query parameters and never run user-supplied SQL. A Bruno collection with the investigation requests is included in `bruno/apis.json`, and a sample report is available in `output/report.md`.

## Evaluation

`eval/` compares the fixed pipeline (baseline) with the agent on seeded synthetic incidents with known root causes.

| Scenario | What it tests |
|---|---|
| `db_failure`, `auth_failure`, `high_latency` | The three basic incident types |
| `red_herring` | A harmless `BAD_PASSWORD` burst that starts just before the real database failure |
| `two_incidents` | A large database incident at 14:05 and a smaller login incident at 09:00, with the user asking about 09:00 and searching the whole day |
| `two_incidents_scoped` | The same data, with the user narrowing the range to 08:00 to 10:00 |
| `noisy_baseline` | A database failure on top of background errors |

For every scenario and seed, the data is generated once and each system runs several times, because model output varies between runs. For each run it records:

| Measure | Meaning |
|---|---|
| correct | The answer's service and error type equal the ground truth |
| verified | The answer passed the verifier |
| fallback | The answer came from the rule-based fallback instead of the model |
| right window | The investigated period overlaps the incident the user asked about |
| tool calls, LLM calls, seconds | Cost of the run |

**The evaluation deletes all rows in the `logs` table.** Run it against a development database.

```
uv run python -m eval.run_eval                       # all scenarios, 3 seeds, 2 reps, both systems
uv run python -m eval.run_eval --seeds 1 --reps 1    # quick check
uv run python -m eval.run_eval --scenarios red_herring two_incidents --systems agent
```

| Flag | Description | Default |
|---|---|---|
| `--scenarios` | Scenarios to run | all |
| `--systems` | `baseline`, `agent` or both | both |
| `--seeds` | Number of seeds per scenario | 3 |
| `--reps` | Runs per system per generated dataset | 2 |
| `--n` | Requests per generated day | 20000 |
| `--pause` | Seconds to wait between runs, useful against rate-limited APIs | 0 |
| `--out` | Output folder | `eval/results` |

Each run appends to `eval/results/run_<timestamp>.csv` as it goes, so an interrupted evaluation keeps what it has. A Markdown summary with per-scenario and overall tables, the models used and every incorrect run is written to `eval/results/summary_<timestamp>.md` at the end.

Check the `models used` table in the summary: a run that fell back to the rule-based answer says nothing about the model, so read the fallback column together with the correctness columns.

### Evaluation without ground truth

On real incidents there is usually no answer key, so accuracy cannot be the main measure. The project therefore evaluates how the system behaves when the logs do not settle the question. The full method, results and limitations are in [docs/EVAL_METHODOLOGY.md](docs/EVAL_METHODOLOGY.md).

**RCAEval RE2 as a stress test, not a score.** `eval/run_rcaeval.py` runs the pipeline on RCAEval RE2 (Online Boutique, Sock Shop, Train Ticket). It is not used to tune the system: the logs carry no trace of most injected faults, so the best any pipeline can do is a measured ceiling of about 13% (27 of 216 held-out cases have an answerable signal). The tuning history is kept in [docs/EVAL_IMPROVEMENT_PLAN.md](docs/EVAL_IMPROVEMENT_PLAN.md) as a closed retrospective.

**Five dimensions** (`eval/eval_framework.py`, no LLM, reads the result CSVs): abstention correctness, lead precision@k, evidence grounding, misdirection, and fallback reasons, each with its `n`.

```
uv run python -m eval.eval_framework \
    --reference eval/results/<run before Fix 8>.csv \
    --post eval/results/<run>.csv eval/results/<run>.csv
```

Results over 162 held-out runs of the current pipeline (3 splits of 54 cases; seeds 2 to 4 in the methodology): on logs that carry no signal for the true service, 141 of 142 cases were abstained or flagged for review; 48 of the 49 wrong answers were flagged, and 1 was not; the injected service was the top answer in 3 of 52 answered runs (5.8%, against 5.3% chance). The same dimensions on the first run, before the leads-for-review change, gave 21 unflagged answers in 47 quiet cases. These numbers say how the system behaves on id-less logs. They do not say how well it finds root causes.

**Failure-mode regression suite** (`tests/eval/test_failure_modes.py`). Small synthetic scenarios whose assertions are expected behaviors, not answers: a constant background error, a startup warning, a silent service, a restart, an id-less log with no signal, a decoy, and a context overflow. A scripted model always claims the trap, and the real verifier, enrichment check, signals and fallback decide. It writes rows dated 2001-02-03 and deletes exactly those rows (it does not empty the `logs` table):

```
INTEGRATION_DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb uv run pytest tests/eval -m integration
```

Two known gaps are recorded as expected failures, so the suite stays green and a fix is noticed: a startup warning at the very start of a log is named as a flagged lead, and on logs with shared ids an unrelated warning that touches more requests than the real incident is verified.

### Scripts

| Script | What it does |
|---|---|
| `scripts/baseline.py` | Runs the fixed pipeline on the three incident kinds and saves the results to `output/`. Empties the `logs` table |
| `scripts/agent_run.py` | The same for the agent. Empties the `logs` table |
| `scripts/ping_chain.py` | Live check of the provider chain, with `--structured` for the agent's structured-output call |
| `scripts/ping_models.py` | Sends a tiny request to one or more models and reports which work |
| `scripts/smoke_langchain.py` | Checks that an endpoint supports what the agent needs: plain calls, tool calling and structured output |
| `scripts/list_models.py` | Lists the models available to your key |

Run them from the project root, for example `uv run python -m scripts.ping_chain`.

## Project Structure

```
app/
  main.py            FastAPI application, investigation routes, request validation
  schemas.py         Response models for the explorer endpoints
  config.py          Environment configuration
  db.py              Database engine and query helper
  generator.py       Fake log record generator
  llm_providers.py   Provider chain: failover, circuit breaker, call history
  agent/
    graph.py         The LangGraph graph (plain and with storage)
    state.py         State carried through the graph
    nodes.py         collect, plan, run_tool, propose, verify, revise, fallback, review, finalize
    tools.py         The five read-only investigation tools
    prompts.py       Prompt building, with a size budget
    schemas.py       Structured outputs the model must produce
    llm.py           Structured-output model calls through the provider chain
    runner.py        Entry points: run, load a stored run
    streaming.py     Server-Sent Events for runs and resumes
  explore/
    queries.py       SQL and pandas for meta, overview, log search and request trace
    router.py        Explorer endpoints (/meta, /logs/overview, /logs, /requests/{id})
  investigator/
    anomaly.py       Detects the anomalous time window
    evidence.py      Collects evidence for the window
    correlate.py     Groups and correlates errors
    trace.py         Traces failing requests across services
    timeline.py      Builds the event timeline
    hypothesis.py    LLM and rule-based root cause hypotheses
    verify.py        Verifies a hypothesis against the logs
    reasoning.py     Generate, verify, retry and fallback loop (fixed pipeline)
    pipeline.py      End-to-end entry point of the fixed pipeline
    report.py        Markdown report rendering
eval/
  run_eval.py        Evaluation runner and summary
  scenarios.py       Scenarios with ground truth
  scenario_data.py   Synthetic data with several incidents, decoys and noise
  run_rcaeval.py     Runs the pipeline on RCAEval RE2 (stress test, not a score)
  rcaeval_signal.py  What the logs of an RE2 case allow (answerable, none, absent)
  rcaeval_sweep.py   Threshold-free signal check, no LLM
  eval_framework.py  The five evaluation dimensions from result CSVs, no LLM
  failure_modes.py   Failure-mode scenarios and the scripted model
  failure_mode_probe.py  Prints what the pipeline does on each scenario
  results/           CSV and Markdown output of evaluation runs
docs/
  EVAL_METHODOLOGY.md        Evaluation method, results, limitations
  EVAL_IMPROVEMENT_PLAN.md   Closed retrospective of the RE2 tuning work
scripts/             Schema, model checks, baseline and agent runs
tests/
  unit/              Fast tests, no database or LLM needed
  integration/       Tests against a real MariaDB (opt-in)
  eval/              Failure-mode regression suite (needs MariaDB, except the overflow test)
frontend/
  src/app/           Pages: dashboard, investigate, logs, request trace
  src/components/    UI components, including the agent trace and review card
  src/lib/           API client, SSE parser, agent run hook, formatting helpers
bruno/               API request collection
output/              Sample report
data/                Stored agent runs (created on first use, not committed)
```

## Tests

### Backend

The backend test suite lives in `tests/`.

Unit tests (no database, LLM or SQLite needed; the DB helper, the LLM client and the graph are faked where needed):

```
uv run pytest
```

Integration tests run the real SQL against MariaDB. They write synthetic rows dated 2001-01-01, run the full pipeline and the explorer endpoints over that day, and delete those rows afterwards. They refuse to run if that day already contains data. Start the database and create the table first (see Setup), then:

```
# macOS / Linux
INTEGRATION_DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb uv run pytest -m integration

# Windows PowerShell
$env:INTEGRATION_DB_URL="mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb"
uv run pytest -m integration
```

Without `INTEGRATION_DB_URL` the integration tests are skipped. The unit tests never use your `.env` or your real API key.

What is covered:

| Area | What the tests check |
|---|---|
| Anomaly detection | Quiet data, background noise, window merging, picking the largest window, thresholds |
| Correlation and tracing | Message templating, error grouping, service ordering by first error, request path counts |
| Verification | A correct root cause passes; downstream symptoms, invented errors, low coverage and noise are rejected; an unrelated earlier burst does not block the real cause |
| LLM hypothesis | JSON extraction from chatty replies, retry feedback in the prompt, bad replies raise, rule-based fallback |
| Reasoning loop | Verified on first try, retry with feedback, fallback after two failures, fallback on LLM errors |
| LLM providers | Failover order, which errors fail over, the circuit breaker, mode selection |
| Agent graph | The tool loop, budgets, retries with feedback, fallback, fenced log data in prompts |
| Human review | When a run pauses, approve and override, the override being verified, the review record in the result |
| Streaming and stored runs | Event order, review and error events, resume, the endpoints and their status codes, reading a stored run |
| Pipeline and report | JSON-safe output, no-anomaly path, Markdown sections |
| API | Health, investigation endpoints, request validation (blank description, bad range, range limit), report rendering |
| Explorer queries and endpoints | Bucket sizes and gap filling, filters as bound parameters, LIKE escaping, paging, request trace offsets, 404 and 422 cases |
| Generator | Request shape for each incident type, incident confined to its window, reproducibility |

### Frontend

Run these from inside `frontend/`:

```
npm test              # unit tests: formatting, API errors, timeline math, SSE parsing, streaming client, agent run state
npm run typecheck     # TypeScript check
npm run lint          # ESLint
npm run build         # production build
```

## Limitations

- **Several incidents in one range.** The anomaly detector investigates the largest window in the requested range and does not match the description's wording to a time. When the range holds several incidents, narrow the range to the one you mean. The `two_incidents` and `two_incidents_scoped` scenarios show the difference.
- **What the verifier can judge.** It is built around error bursts: when they started and how many failing requests they cover. A harmless message that is logged on every request, before and during an incident, is not handled specially.
- **Synthetic data and RE2 only.** The generator, the failure-mode suite and the RCAEval runs use synthetic or benchmark logs. Real logs can be investigated if they fit the `logs` table, but no real incident has been evaluated.
- **Id-less logs give leads, not answers.** When request ids cannot link lines, the system returns leads for human review and does not claim a verified cause. On RCAEval RE2 it does not find the injected service better than chance.
- **Two known verifier gaps.** A startup warning at the very start of a log cannot be judged as old noise, and on logs with shared ids an unrelated warning that touches more requests than the real incident can be verified. Both are recorded in `tests/eval/test_failure_modes.py` as expected failures.
- **Model quality.** The agent makes several model calls per investigation and is slower than the fixed pipeline. Small local models make more mistakes, and the system then retries or falls back.

## Troubleshooting

| Problem | What to check |
|---|---|
| Header dot is red, pages show "Cannot reach the backend" | The API is not running on `API_URL`. Start it with `uv run uvicorn app.main:app` |
| Dashboard says there are no logs | Generate data with `uv run python -m app.generator --truncate` |
| Investigation fails after a long wait | The LLM call may be slow or the key invalid. Check `LLM_API_KEY` and `LLM_BASE_URL`. With a bad key the system should still return the rule-based fallback. `GET /llm/status` shows which providers are skipped |
| Agent runs fail with "prompt is longer than the context length" | The model server's context window is smaller than you think. Run `ollama ps` during a run and check CONTEXT. Set it in the model's Modelfile (`num_ctx`), and keep `AGENT_PROMPT_CHARS` below it |
| Agent runs fall back every time on a local model | Check `LLM_FALLBACK3_MODEL` is the exact name from `ollama list`, including any model you created from a Modelfile. Try `LLM_STRUCTURED_METHOD=function_calling` if schema-constrained output is rejected by your server |
| Replies from a local model are empty | A reasoning model may be spending its token budget on thinking. The app turns thinking off for local servers; make sure the server is recent enough to support it |
| The agent trace shows all steps at once instead of live | Something between the browser and the API is buffering the stream. Add `compress: false` to `frontend/next.config.mjs`, or call the API directly |
| `GET /investigations/{id}` returns 404 after a restart | The API is using a different `AGENT_DB_PATH`, or was started from a different folder. The default path is relative to where you start the API |
| Resume returns 409 | The run is not waiting for a review: it already finished, or it was started without review |
| Browser reports a CORS error | Only happens when calling the API directly. Use the frontend proxy, or set `CORS_ORIGINS=http://localhost:3000` in `.env` and restart the API |