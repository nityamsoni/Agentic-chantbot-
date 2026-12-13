# Agentic RAG Chatbot with Long-Term Memory

## Run

Use the existing environment with Streamlit 1.63 or newer:

```powershell
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
.\myenv\Scripts\python.exe -m streamlit run streamlit_frontend_resumechat_feature.py
```

Set `GROQ_API_KEY` in your environment or local `.env` file. Stock lookups also
require `ALPHAVANTAGE_API_KEY`. The embedded stock key was removed; rotate it
because it was exposed in source. Never commit credentials or local databases.

## Diagnosis

1. Full conversation and tool history grows without a bound and is sent to Groq
   on every turn. This can increase inference latency for long chats.
2. Previously, every rerun scanned all saved checkpoints and loaded each
   conversation to calculate sidebar titles. Work grows with saved history.
3. PDF parsing and embedding are synchronous. MiniLM construction previously
   happened during backend import, before the login screen appeared.
4. Tool calls add network latency and another model pass. Groq previously had
   no explicitly configured application timeout or retry count.
5. Streaming already existed. Missing early tool status and timing logs made
   delays hard to distinguish. Four 1,000-character chunks are not, on their
   own, evidence of excessive retrieval.

These are code-based findings, not measured production bottlenecks.

## Changes

- Native centered chat, light teal theme, account selector, sidebar settings,
  example questions, Markdown responses, copy expanders, and source previews.
- Empty chats show a centered inline composer. After the first answer, one
  UI-only rerun moves it to Streamlit's native bottom region without repeating
  the model request. Active chat messages stay above it; clearing starts the
  centered layout again. Stream failures remain visible after layout reruns.
- Backend import deferred until authentication. MiniLM is lazy and cached with
  `st.cache_resource`, loading on the first PDF upload or enabled semantic memory operation. The graph is shared as
  before; user conversations retain distinct thread IDs.
- Conversation titles cached per session. Checkpoint enumeration runs at most
  once per 30 seconds during normal reruns, or immediately on manual refresh.
- Existing message streaming retained; graph updates expose earlier tool status.
- PDF content hashes prevent redundant indexing while detecting changed files
  with identical filenames. Empty/extraction-free PDFs receive an error.
- Clear chat starts a fresh graph thread, not just an empty on-screen transcript.
  Saved conversations remain available in History.
- Groq timeout is 60 seconds per request, with up to two retries. Retries and
  tool loops can make total turn time longer than 60 seconds. The stock request
  retains its existing 10-second timeout. Stream errors retain partial text.
- SQLite account connections close explicitly, including on errors.

The model, temperature, existing tools, chunking, retrieval top-k, and full
LLM history are unchanged. With memory off, model inputs and available tools
remain unchanged. Opting into memory adds a recall system message and the
`save_memory` tool. Model/temperature/top-k remain read-only.

## Measure

Enable **Settings > Timing details** for first-visible-text and total response
time. Server logs include `retrieval_seconds`, `ingestion_seconds`,
`time_to_first_token_seconds`, and `total_response_seconds`.
Enabled memory also logs `memory_recall_seconds` per model call, including
model calls after tool execution. No recalled fact text is logged.

Compare before/after using the same PDF, question, chat history, machine, and
network. Separate process startup, first upload/model download, and warm runs.
Use at least five runs per scenario and compare medians, plus slowest runs.
For the original version, use browser timings or equivalent instrumentation;
it did not have these timing logs. No measured model speed-up is claimed.

Caching reduces local work, not Groq inference latency. Full history can still
slow long conversations. The first PDF upload still loads/downloads MiniLM.
Retrieved-source previews show evidence returned by RAG, not verified per-claim
citations; answers without a RAG call have no PDF sources. Preview snippets are
truncated for display only, not for model input.

PDF indexes remain process-local and must be uploaded again after restart.
Only the most recently indexed PDF is active per thread, as before. Sidebar
updates from another browser session may wait up to 30 seconds plus a rerun.
Clear chat preserves data rather than deleting checkpoints. Local SQLite auth
is retained, not replaced with a production identity provider.

## Test

```powershell
.\myenv\Scripts\python.exe -m unittest test_data_feedback test_rag_summary_cache test_research_routing test_agent_tools test_frontend test_memory test_backend -v
```

123 tests, no network calls, no model downloads. Tests always use temporary
databases (`AUTH_DB_PATH`, temp dirs) and assert they never touch the real `auth.db`.

- `test_backend.py`: guardrails (redaction, heuristics, classifier verdicts,
  fail-open/closed, risk gating, 429 cooldown, output canary), context trimming,
  persisted RAG (real FAISS + pypdf, fake embeddings), and the compiled graph
  (blocked input never reaches the model, RAG round trip, tool-round cap,
  output-guard rewrite in the checkpoint, cross-thread memory, tool validation).
- `test_data_feedback.py`: sandbox code rules (imports, dunders, file/network/eval APIs
  rejected), CSV/XLSX parsing and persistence, the real sandbox process (table, chart,
  error, timeout), `analyze_data` in the graph, feedback storage/redaction/LangSmith
  hand-off, and the eval scorer.
- `test_rag_summary_cache.py`: BM25 tokens and ranking, RRF, keyword search finding
  what vectors miss, reranker reordering and fallback, semantic cache hits/scopes/
  numbers/negation/expiry/eligibility, cache in the graph (hit skips the model, live
  tools and PDF chats never cached), summary planning, summary used instead of old
  turns, and the `tool_use_failed` retries.
- `test_research_routing.py`: router tiers and user override, graph routing to the
  right model, fast-to-smart fallback, research plan -> parallel researchers -> cited
  report, global source renumbering/dedup, citation normalisation, graceful degradation.
- `test_agent_tools.py`: safe calculator (code / huge-number rejection), SSRF
  blocking, HTML extraction, argument validation, date maths, cache hits and
  never-cached errors, tool routing, parallel calls, tool-gate rejections, and
  `interrupt()` approval (approve runs the action, decline does not).
- `test_memory.py`: natural "remember" requests, automatic extraction gate,
  cross-thread facts and topics, forget intent, grounding, sensitive-data
  rejection, single vs list categories, capacity, isolation, SQLite persistence.
- `test_frontend.py`: auth (password policy, lockout, legacy hash upgrade),
  persisted memory toggle, guard UI events, per-user rate limit, streaming,
  sources, composer layout, rate-limit retry, storage errors.

## Quality Evals And CI

`run_evals.py` runs `evals/cases.jsonl` (22 cases: routing, tools, approval, guardrails, RAG,
data analysis) through the real graph with temporary stores, and scores each answer.
It works on free tiers:

- Most checks are deterministic and free: tool chosen, model tier, blocked, approval asked,
  chart produced, required / forbidden text (Unicode dashes and thousands commas normalised).
- Quality and refusal checks use the free Groq `gpt-oss-20b` as judge (`--no-judge` skips them).
- `--langsmith` syncs the cases to the LangSmith dataset `copilot-evals` (free Developer plan)
  and records an experiment, so runs can be compared side by side in the LangSmith UI.

```powershell
.\myenv\Scripts\python.exe run_evals.py                      # all cases, report in evals/reports/
.\myenv\Scripts\python.exe run_evals.py --category data,rag  # subset
.\myenv\Scripts\python.exe run_evals.py --langsmith          # also a LangSmith experiment
.\myenv\Scripts\python.exe run_evals.py --export-feedback    # 👎 answers -> evals/feedback_cases.jsonl
```

It exits with code 1 below `--min-pass` (0.8). Baseline on 2026-12-13: 21-22/22 (gpt-oss-20b sometimes does simple arithmetic without the calculator).

`.github/workflows/ci.yml`: unit tests on every push and PR (no secrets needed). Evals run on demand
(Actions -> CI -> Run workflow, optional categories and LangSmith), weekly on Mondays, or on every
push when the repository variable `EVALS_ON_PUSH` is `true`. Add `GROQ_API_KEY` (and optionally
`LANGSMITH_API_KEY`) as repository secrets.

## Answer Feedback

Every answer has 👍/👎 (`st.feedback`). A 👎 also offers an optional "What went wrong?" box.

- Each turn gets its own LangSmith root `run_id`; the answer's message id is linked to it, so
  feedback lands on the right trace as `user_thumbs` (score 1/0, comment). Filter by it in LangSmith.
- Also stored locally in `FEEDBACK_DB_PATH` (default `data/feedback.db`, separate from the
  existing databases), with question / answer / comment redacted.
- `run_evals.py --export-feedback` turns 👎 answers into judge cases, so real failures become tests.

## Data Analysis (CSV / Excel)

Attach a `.csv`, `.tsv` or `.xlsx` with the paperclip. It is parsed once (numbers like `"1,200"`
and dates are detected), limited to `DATA_MAX_MB` / `DATA_MAX_ROWS` / 200 columns, and saved per
chat as Parquet under `DATASET_DIR`. The model sees the columns, types and three sample rows,
and answers data questions by calling `analyze_data` with pandas code (smart tier). The UI shows
the chart (line, bar, scatter, area), the result table and the code.

The code is written by the model, so it is treated as untrusted and runs in a sandbox:

1. **Static check**: no imports, no `_`-prefixed names or attributes, no file / network / eval
   APIs (`read_*`, `to_csv`/`to_pickle`/... , `eval`, `query`, `open`, `getattr`, ...), size limits.
   Rejected code returns a clear error that the model fixes.
2. **Separate process**: `python -I sandbox_runner.py` with an empty environment (no API keys),
   a temp working directory, a `DATA_SANDBOX_TIMEOUT` wall-clock limit, and on Linux CPU,
   memory (`DATA_SANDBOX_MEMORY_MB`) and zero file-size limits.
3. **Inside the process**: sockets and `open` are disabled before the code runs and only a small
   set of builtins is available. Output is size-capped.

Each run starts a fresh Python process (~1 s on Linux, ~4 s on Windows, mostly the pandas import).

## Architecture

```text
START -> input_guard --blocked--> END
              |
              v
          chat_node --tool calls--> tool_gate --approved--> tools (parallel) --> chat_node
              |                       |
              |                       +--rejected / declined--> chat_node
              v
         output_guard -> END
```

| File | Role |
| --- | --- |
| `streamlit_frontend_resumechat_feature.py` | UI, auth, rate limits, streaming, memory sidebar |
| `langchain_backend.py` | prompt, tool gate, routing per turn, context trimming, graph, checkpointer |
| `model_router.py` | picks fast (20b) or smart (120b) model per turn, no LLM call |
| `deep_research.py` | deep research: planner, parallel researchers, cited report writer |
| `agent_tools.py` | agent tools, result cache, SSRF-safe fetch, routing rules, approval policy |
| `guardrails.py` | input / retrieval / output rails |
| `rag_store.py` | PDF parsing, persisted per-thread FAISS indexes |
| `user_memory.py` | long-term memory store, validation, recall |

Importing `langchain_backend` has no side effects; the model, checkpointer and
memory store are created on first access of `chatbot` / `memory_store`.

## Model Routing

Every turn is classified locally (zero tokens, ~0 ms) by `model_router.classify`:

- **Fast - `openai/gpt-oss-20b`**: greetings, short factual lookups, single-tool asks
  (weather, prices, conversions, time).
- **Smart - `openai/gpt-oss-120b`**: reasoning and writing words (explain, compare, plan,
  write, review...), code, long or multi-part messages, and questions about the attached PDF.

The two models have separate Groq quotas, so routing roughly doubles usable throughput.
Fallbacks: fast -> smart on any failure (e.g. `tool_use_failed`, rate limit; the fast model has
no retries so it hands over at once); smart -> fast on rate limits. Users can force
**Auto / Fast / Smart** in Settings. Each answer shows a badge such as `⚡ Fast · gpt-oss-20b`.

## Deep Research

Turn on **🔬 Deep research** above the chat. The graph then runs:

```text
input_guard -> research_planner (120b, JSON plan of 2-4 sub-questions)
            -> researcher x N in parallel (Send): web_search -> read top 2 pages (SSRF-safe,
               sanitised) -> 20b extracts cited notes [S#]
            -> research_writer (120b, streamed): report from notes only
            -> output_guard -> END
```

- Sources are renumbered globally, deduplicated by URL and appended deterministically,
  so the report can't invent links. Only cited sources are listed.
- Token-frugal: pages are trimmed to `RESEARCH_PAGE_CHARS` before extraction and the writer
  sees compact notes, not pages. A typical report takes about 20-30 s and about 8-10k tokens split
  across both models.
- Robust: searches are staggered and retried, empty searches retry with the question text,
  failed extraction falls back to search snippets, and a failed plan uses the request as one question.
- Limited to `RESEARCH_PER_10_MIN` reports per user (default 3).

## Agentic Tools

The copilot is a general-purpose agent. All tools use free, key-less APIs.

| Tool | Source | Cache |
| --- | --- | --- |
| `web_search` | DuckDuckGo (titles, URLs, snippets) | 10 min |
| `news_search` | DuckDuckGo News | 10 min |
| `fetch_url` | reads a public page as text, SSRF-safe | 1 h |
| `calculator` | safe AST evaluator: maths, stats, finance formulas | none |
| `get_stock_price` | Yahoo Finance chart API (Alpha Vantage fallback), draws a chart | 60 s |
| `currency_convert` | Frankfurter (ECB rates) | 1 h |
| `get_weather` | Open-Meteo current + 7-day forecast | 10 min |
| `wikipedia_lookup` | Wikipedia search + summary | 1 day |
| `datetime_tool` | now / time-zone convert / add days / days between | none |
| `manage_notes` | personal notes shared across chats (add/delete need approval) | none |
| `rag_tool` | the PDF attached to the chat | none |

Agent behaviour:

- **Tool routing**: each turn binds only tools that match the user's words
  (`agent_tools.route_tools`), plus tools already used this turn. Fewer tool
  schemas means fewer tokens per call and better tool choice. `TOOL_ROUTING=off` binds all.
- **Tool gate** (per-tool guardrails, before anything runs): unknown tools,
  oversized arguments, duplicate calls in the same turn, per-tool caps
  (`fetch_url` 3, `web_search` 3, ...) and a parallel cap are rejected with an
  error the model can read and recover from.
- **Human approval**: calls that change user data pause the graph with
  LangGraph `interrupt()`. The UI shows Approve / Decline. The run is checkpointed,
  so the approval survives reloads. Resume with `Command(resume={"approved": True})`.
- **Parallel execution**: approved calls run together in one `tools` step (`Send`).
- **Output rail**: fetched text is sanitised for prompt injection and secrets, and
  every tool result is capped (`MAX_TOOL_OUTPUT_CHARS`) before it reaches the model.
- **Caching**: thread-safe LRU + TTL cache; errors are never cached. Cache hits show
  as *cached* in the agent steps.
- **Live steps in the UI**: each call appears in the status panel as it runs, and
  stays under "Agent steps" on the answer. Stock results render as line charts.

## Guardrails

Test them against the real classifiers (prints a PASS/FAIL table, exits 1 on failure):

```powershell
.\myenv\Scripts\python.exe guardrail_check.py           # local + hosted classifiers
.\myenv\Scripts\python.exe guardrail_check.py --local   # no network
.\myenv\Scripts\python.exe guardrail_check.py "any prompt you want to try"
```

| Rail | What it does | Cost |
| --- | --- | --- |
| Input: local | NFKC + control-char strip, length cap, secret/card/SSN redaction, prompt-injection heuristics | ~0 ms |
| Input: Prompt Guard 2 (`meta-llama/llama-prompt-guard-2-86m`) | injection/jailbreak score on every message | ~0.1 s, own quota |
| Input: `openai/gpt-oss-safeguard-20b` | harmful-content policy, called **only** when a local risk lexicon matches (its quota is ~2000 TPM); falls back to `openai/gpt-oss-20b` when rate-limited | ~0.3 s, own quota |
| Retrieval | PDF chunks and web results marked untrusted; role tokens and instruction-like lines removed | ~0 ms |
| Execution | tool argument validation; max tool rounds per message (`MAX_TOOL_ROUNDS`) | ~0 ms |
| Output | system-prompt canary/verbatim leak check, secret redaction; rewrites the stored answer | ~0 ms |

Blocked messages are replaced in history by `[Message withheld by guardrails]`
so they never reach the model on later turns. Redacted secrets are never stored.
Remote classifiers run in parallel, are cached per message, have a timeout,
and back off after HTTP 429. `GUARDRAILS_FAIL_MODE=open` (default) lets a
message through when a classifier is unavailable (the main model still refuses
harmful requests); `closed` blocks instead.

**Why not NeMo Guardrails:** evaluated and rejected for this deployment. Its LLM
self-check rails add one or two extra calls on the *same* Groq model quota
(8k TPM on this tier, already the cause of 429s), it adds onnxruntime and
fastembed to an already heavy Streamlit Cloud image, and its LangChain wrapper
does not fit this graph's tool calling plus token streaming. The native rails
above cover the same rail types using purpose-built classifiers on separate quotas.

## Long-Term Memory

Memory belongs to the user, not the chat: every thread of an account reads and
writes the same store, so a new chat already knows the user. Enabled by default
(`MEMORY_DEFAULT_ENABLED`); the sidebar toggle is saved per account.

Two kinds of memory:

- **Profile facts** (name, role, employer, experience, education, location,
  target role, goals, response style, language, skills, projects,
  certifications, interests). Learned **automatically** from what the user says
  about themselves: "I'm a backend developer with 3 years of experience" is
  saved without the word "remember". "Forget my location" or "I no longer
  prefer bullets" deletes. Single-value categories are replaced on update;
  list categories append. Cap: 40 per user.
- **Conversation topics**: one line per chat ("Tailoring resume for a data
  engineer role"). New chats see the 5 most recent other topics, so the
  assistant can answer "what did we talk about before?". Cap: 30 per user.

How it works: after the input guard passes, the graph forks. `chat_node`
answers while `memory_writer` runs in parallel on a small separate model
(`openai/gpt-oss-20b`, own quota), so memory adds **no latency** to answers.
A local gate skips plain questions ("What is LangGraph?"), so most turns make
no extra call. The toast shows exactly what was remembered or forgotten, and
the sidebar lists every fact (editable) and recent topics.

Safety (the extractor's output is never trusted):

- Every content word of a fact must appear in the user's own message
  (typo-tolerant), so PDF, web or model text cannot be persisted.
- Refused: credentials, ID/phone/card numbers, emails, URLs, payment, health,
  and instruction-like text. Small numbers ("3 years") are allowed.
- Deletes happen only when the user's message expresses a forget intent.
- Only the guard-checked, redacted message is seen; blocked messages are never learned.
- Recall is a non-checkpointed system message marked as data, not instructions.

`MEMORY_AUTO=false` switches to explicit mode: nothing is stored unless the
user says "remember ...", via the `save_memory` tool. Storage: `DATABASE_URL`
-> Postgres; otherwise SQLite at `MEMORY_DB_PATH` (default `data/memory.db`).
Deleting a memory does not scrub earlier chat transcripts.

## RAG

- PDFs parsed in memory with pypdf, with size and page caps; encrypted or scanned PDFs get a clear error.
- Per-thread FAISS index (cosine, normalised MiniLM) saved under `RAG_DATA_DIR`
  as raw FAISS + JSON: no pickle, safe to load. Reopening a chat after a
  restart or in a new session finds its document again.
- Documents up to `RAG_FULL_DOCUMENT_CHARS` (6000, a typical resume) are
  returned whole, so "review my resume" sees everything; larger ones use hybrid search:
  - **BM25 keyword search** (built in memory from the saved chunks, no new files) catches
    exact names, skills, acronyms, certificate codes and numbers that embeddings blur.
  - **Vector search** (FAISS, MiniLM) catches meaning and paraphrases.
  - **Reciprocal Rank Fusion** merges both candidate lists (20 each).
  - **Cross-encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, local CPU, ~90 MB)
    rescores the best 12 and the top `RAG_TOP_K` go to the model. It is warmed in the
    background when a large PDF is uploaded; if it cannot load, retrieval uses the fused order.
  - `rag_tool` reports which stages ran (`search`: e.g. `vector+keyword+rerank`).
- The system prompt tells the model which document is attached and to call
  `rag_tool` for document questions, or to ask for an upload when none is.

## Efficiency

- Earlier turns are sent as user/assistant text only; old tool calls and tool
  outputs (the largest token cost) are dropped, then the oldest turns are
  trimmed to `MAX_HISTORY_TOKENS`. The current turn is always sent whole.
- **Long-thread summaries** (`conversation_summary.py`): when the unsummarised history passes
  `SUMMARY_TRIGGER_TOKENS`, the fast model folds older turns into a rolling summary (stored in
  the checkpoint as `conversation_summary`); the newest `SUMMARY_KEEP_TOKENS` stay verbatim.
  The model gets summary + recent turns, so early facts (names, budgets, decisions) are not lost
  to trimming. The UI still shows the full history. Blocked messages and refusals are never
  summarised; the summary is sanitised, redacted and marked as background data, not instructions.
- **Semantic answer cache** (`semantic_cache.py`): a repeated question (cosine >=
  `SEMANTIC_CACHE_THRESHOLD` on local MiniLM embeddings) is answered from cache with no LLM
  call (~0.2 s instead of ~3 s), labelled `♻️ Cached answer · 99% match`. Safe by policy:
  per user and memory mode; never for live data (prices, weather, news, dates), follow-ups,
  PDF chats, research mode, notes, or redacted messages; only answers whose tools were stable
  (calculator, Wikipedia, web search/fetch) and that the output guard left unchanged are stored;
  numbers and negation must match; entries expire. In-process (resets on restart). Users can
  turn it off in Settings (`Answer cache`).
- **Tool routing misses**: if the model calls a tool that routing did not bind (Groq
  `tool_use_failed`), the turn retries once with every allowed tool; after the tool budget it
  retries once with a text-only instruction.
- `GROQ_MAX_TOKENS` bounds the completion, which also lowers Groq's requested-token estimate.
- History listing uses one indexed SQL query per user instead of scanning every checkpoint.
- Per-user message limit (`USER_MESSAGES_PER_MINUTE`) protects the shared Groq quota.

## Configuration

All optional except the API key. Set them in `.env` locally or as root-level Streamlit Cloud secrets.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | required | Groq access |
| `GROQ_MODEL` / `GROQ_TEMPERATURE` | `openai/gpt-oss-120b` / `0.7` | chat model |
| `GROQ_MAX_TOKENS` | `2500` | completion cap |
| `GROQ_REASONING_EFFORT` | unset | `low` / `medium` / `high` |
| `MAX_HISTORY_TOKENS` | `3000` | history budget per call |
| `MAX_TOOL_ROUNDS` | `4` | tool rounds per message |
| `CHECKPOINT_BACKEND` | `sqlite` | `postgres` uses `CHECKPOINT_DATABASE_URL` or `DATABASE_URL` |
| `CHATBOT_DB_PATH` | `chatbot.db` | SQLite chat history |
| `DATABASE_URL` | unset | Postgres for memory (and checkpoints if selected) |
| `MEMORY_DB_PATH` | `data/memory.db` | SQLite memory (`:memory:` = RAM only) |
| `MEMORY_DEFAULT_ENABLED` | `true` | toggle default for accounts without a saved choice |
| `MEMORY_AUTO` | `true` | learn facts automatically; `false` = only on "remember ..." |
| `MEMORY_EXTRACTOR_MODEL` / `MEMORY_EXTRACTOR_TIMEOUT` | `openai/gpt-oss-20b` / `8` | memory extraction model |
| `AUTH_DB_PATH` | `auth.db` | accounts |
| `RAG_DATA_DIR` | `data/rag` | persisted PDF indexes |
| `RAG_TOP_K` / `RAG_FULL_DOCUMENT_CHARS` | `4` / `6000` | retrieval |
| `RAG_MAX_PDF_MB` / `RAG_MAX_PAGES` | `15` / `200` | upload limits |
| `USER_MESSAGES_PER_MINUTE` | `8` | per-user rate limit |
| `GUARDRAILS_ENABLED` | `true` | master switch |
| `GUARDRAILS_FAIL_MODE` | `open` | `closed` blocks when a classifier is down |
| `GUARDRAILS_SAFETY_MODE` | `gated` | `always` / `off` |
| `GUARDRAILS_PROMPT_GUARD_MODEL` / `GUARDRAILS_SAFETY_MODEL` | see above | empty string disables |
| `GUARDRAILS_SAFETY_FALLBACK_MODEL` | `openai/gpt-oss-20b` | used when the safety model is rate-limited |
| `GUARDRAILS_PROMPT_GUARD_THRESHOLD` | `0.9` | injection score cutoff |
| `GUARDRAILS_MAX_INPUT_CHARS` | `6000` | message length cap |
| `GROQ_FAST_MODEL` | `openai/gpt-oss-20b` | fast tier model (empty = no routing) |
| `MODEL_ROUTING` | `on` | `off` sends every turn to `GROQ_MODEL` |
| `RESEARCH_MAX_QUESTIONS` / `RESEARCH_PAGES_PER_QUESTION` / `RESEARCH_PAGE_CHARS` | `4` / `2` / `2500` | deep research size |
| `RESEARCH_PER_10_MIN` | `3` | deep research reports per user per 10 minutes |
| `FETCH_DEADLINE_SECONDS` | `12` | total time limit for one page fetch |
| `RAG_RERANKER` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | reranker model; `off` disables |
| `RAG_CANDIDATES` / `RAG_RERANK_POOL` | `20` / `12` | candidates per retriever / sent to reranker |
| `THREAD_SUMMARY` | `on` | rolling summary of long threads |
| `SUMMARY_TRIGGER_TOKENS` / `SUMMARY_KEEP_TOKENS` / `SUMMARY_MAX_CHARS` | `2500` / `1200` / `2400` | when to fold, what stays verbatim, summary size |
| `DATASET_DIR` | `data/datasets` | saved spreadsheets (Parquet) |
| `DATA_MAX_MB` / `DATA_MAX_ROWS` | `10` / `200000` | spreadsheet upload limits |
| `DATA_SANDBOX_TIMEOUT` / `DATA_SANDBOX_MEMORY_MB` | `20` / `1536` | sandbox limits per run |
| `FEEDBACK_DB_PATH` | `data/feedback.db` | 👍/👎 feedback store |
| `EVAL_DATASET` / `EVAL_SLEEP` | `copilot-evals` / `2` | LangSmith dataset name, pause between eval cases |
| `SEMANTIC_CACHE` | `on` | semantic answer cache |
| `SEMANTIC_CACHE_THRESHOLD` / `SEMANTIC_CACHE_TTL_HOURS` / `SEMANTIC_CACHE_MAX_PER_USER` | `0.93` / `12` / `200` | match cutoff, expiry, size |
| `TOOL_ROUTING` | `on` | bind only relevant tools per turn |
| `TOOL_CACHE` / `TOOL_CACHE_MAX_ENTRIES` | `on` / `512` | tool result cache |
| `TOOLS_REQUIRE_APPROVAL` | `manage_notes` | comma list of tools that need user approval |
| `MAX_PARALLEL_TOOL_CALLS` | `6` | calls allowed in one step |
| `MAX_TOOL_OUTPUT_CHARS` | `6000` | cap on a tool result sent to the model |
| `TOOL_HTTP_TIMEOUT` | `8` | seconds per external API request |
| `ALPHAVANTAGE_API_KEY` | unset | optional stock fallback |

On Streamlit Community Cloud the local disk is ephemeral: for durable chat
history and memory use Postgres (`CHECKPOINT_BACKEND=postgres` + `DATABASE_URL`).

## Security Notes

- Passwords: PBKDF2-SHA256 with 600k iterations; legacy or weaker hashes are
  upgraded at the next login. Minimum 8 characters; 5 failed logins lock an
  email for 5 minutes.
- `auth.db`, `chatbot.db-wal` and `chatbot.db-shm` are currently **tracked in git**.
  They are now in `.gitignore`, but ignoring does not untrack them. Committed
  `-wal`/`-shm` files next to an ignored `chatbot.db` are a likely cause of the
  Cloud "database disk image is malformed" error. Untrack them with
  `git rm --cached auth.db chatbot.db-wal chatbot.db-shm`, and treat the committed
  `auth.db` (emails, phones, password hashes) as exposed in git history.

## Groq Rate Limits And Retry

`groq.RateLimitError` / HTTP 429 means the provider's shared usage limit was
reached, not necessarily a bad API key, network failure, or broken memory store.
The reported Cloud failure was an 8,000 tokens-per-minute limit. The supplied
log included many model calls and growing request sizes; it does not identify
every tool call that contributed. Memory recall itself was completing.

The UI now shows a specific rate-limit message and an error reference matching
`chat_turn_failed error_reference=...` in server logs. After a rate-limit error,
the composer is temporarily blocked to avoid re-appending the same prompt.
Wait about one minute, then click **Retry response** on the latest failed answer.
An early click sends no request. No background wait loop or automatic graph
retry was added; the existing Groq SDK retry settings remain unchanged.

Retry checks for a pending `chat_node` and resumes the saved graph with null
input. It does not duplicate the user's message or replay completed tool work.
New/clear chat remains an explicit alternative. Retries need a still-available
checkpoint, and another user's shared provider usage can still produce a 429.
A single request larger than the provider's limit cannot be fixed by waiting.

To prevent repeated memory-save loops, the model is offered `save_memory` at
most until its first result in each human turn (saved, unchanged, or rejected).
After that, the same model can answer or call the original tools, but is no
longer offered another memory save for that turn. A new human message enables
the memory tool again. No model, temperature, chunking, retrieval, full-history,
or provider-plan changes were made. Lowering history/token budgets or changing
models still requires user approval. Existing checkpoint corruption is separate.

## Cloud SQLite Errors

If saved history cannot load, the app stops chat initialization, keeps the
database unchanged, and offers **Retry storage**. It does not silently replace
SQLite with an in-memory store or treat a failed query as an empty history.

In Streamlit Cloud, open **Manage app > Logs** and find
`checkpoint_database_error`. The log includes the original exception and the
SQLite result name/code when available. The public redacted traceback alone
cannot distinguish a malformed database, incompatible schema, file permission
problem, or lock. Retry is for transient failures; it does not repair corruption.

Back up deployed database files before any repair or replacement. Do not delete
them or edit their schema based only on the redacted traceback. Diagnose the
specific SQLite error first. Repository edits do not repair an existing deployed
database, and Streamlit Cloud local storage should not be treated as durable
long-term storage.

### Confirmed Malformed Database

`DatabaseError: database disk image is malformed` confirms corruption in the
checkpoint database. Retrying, adjusting the model, or reinstalling packages
does not repair that file. The logs do not establish how it became corrupted.

If old chats matter, back up the deployed database before restarting or
redeploying. Obtain a consistent backup with writers stopped, including any
associated WAL files. A separate local database is not a backup of the cloud
database. Recovery should operate on a copy, not the only original.

If you explicitly accept starting with empty chat history, deploy the updated
backend and set this root-level value in Streamlit Cloud app secrets:

```toml
CHATBOT_DB_PATH = "chatbot_fresh.db"
```

Place it outside any TOML table. Streamlit exposes root-level secrets as
environment variables. Choose a filename that does not already exist. Reboot
the app to discard the cached backend and open the new file. Accounts still
use the existing auth database; previous conversations are not migrated to
the fresh checkpoint file. This changes neither the model nor retrieval.

The default remains `chatbot.db` when the variable is unset. No automatic
reset, replacement, or recovery is performed. Changing the path does not
overwrite the damaged file, but Cloud runtime files are still ephemeral:
do not rely on a reboot or redeploy to preserve your only backup.