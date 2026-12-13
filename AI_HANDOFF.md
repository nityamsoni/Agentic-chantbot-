# Resume Chat: AI Handoff

Updated: 2026-12-12.

## Latest Update: Data Analysis, Answer Feedback, Quality Evals + CI (2026-12-13)

- `data_analysis.py` + `sandbox_runner.py`: CSV/TSV/XLSX upload -> `DatasetStore` (Parquet per
  thread) -> schema in system prompt -> `analyze_data(code)` (content_and_artifact) runs pandas
  in a child process: AST rules, `python -I`, empty env, temp cwd, timeout, Linux rlimits (memory
  limit applied after imports, since pyarrow reserves address space), sockets/open disabled,
  allowlisted builtins. Artifact `{kind: "table", columns, rows, chart, code}` rendered by
  `render_table` (frontend). `tool_gate` allows code args up to MAX_CODE_CHARS. Model router:
  `has_data` -> smart. Spreadsheet chats are excluded from the semantic cache. Added `openpyxl`.
- `feedback.py`: `FeedbackStore` (own SQLite at FEEDBACK_DB_PATH) + `send_to_langsmith`
  (background, key `user_thumbs`). Frontend passes `run_id` (uuid) in the stream config,
  then `record_answer` links the saved AI message id to it; `render_feedback` uses `st.feedback`
  with key `fb_<message_id>` (AppTest cannot click it; verified via session state + live LangSmith).
- `run_evals.py` + `evals/cases.jsonl` (22): deterministic checks + gpt-oss-20b judge;
  `--langsmith` syncs dataset `copilot-evals` and records an experiment; `--export-feedback`.
  Reports in `evals/reports/` (gitignored). Live baseline 21-22/22 (flaky: calc-expression, 20b skips the calculator).
- `.github/workflows/ci.yml`: unit tests on push/PR; evals on dispatch / weekly / push when
  `vars.EVALS_ON_PUSH == 'true'` (needs `GROQ_API_KEY` secret; LangSmith optional).
- Tests: `test_data_feedback.py` (13). Full suite 123 OK.

## Earlier Update: Hybrid PDF Search, Thread Summaries, Semantic Answer Cache (2026-12-13)

- `rag_store.py`: retrieval = BM25 (in-memory from saved chunks) + FAISS vector -> RRF ->
  cross-encoder rerank (`RAG_RERANKER`, lazy, warmed on upload, falls back to the fused order
  and stops retrying if it cannot load). `retrieve()` returns `search` (stages that ran). Results
  are in relevance order now (previously page order). No index format change.
- `conversation_summary.py` + `summarizer` node after `output_guard`: rolling summary in state
  `conversation_summary = {text, upto (message id), turns}`; `chat_node` sends only messages after
  `upto`, plus the summary as a SystemMessage marked as background data. The fast model writes it;
  failures are logged and retried next turn. Checkpointed messages are never deleted.
- `semantic_cache.py` + `answer_cache` node (input_guard -> answer_cache -> output_guard | chat_node):
  per-user (and memory-mode) in-process cache, MiniLM cosine >= 0.93, numbers and negation must
  match, 12 h TTL. Stored from `output_guard` only for eligible questions (no live/volatile
  words, no follow-up words with history, no PDF, no research, not redacted), turns with only
  stable tools, and unmodified answers. Stored in a background thread. Config `answer_cache`
  (Settings toggle) disables it per request. Frontend label `♻️ Cached answer · N% match`.
- `chat_node`: Groq `tool_use_failed` (model called an unbound tool) retries once with every
  allowed tool; after the tool budget it retries once with a text-only instruction.
- Tests: `test_rag_summary_cache.py` (18). Full suite 110 OK with `myenv` Python (system Python
  lacks `langgraph-checkpoint-sqlite`).
- Live check (real Groq, MiniLM, cross-encoder): exact code `SAA-C03` found via
  `vector+keyword+rerank`; rerank ~1 s after a one-time ~24 s model download; repeat question
  answered from cache in 0.2 s at 0.994 similarity, a stock question not cached; a summary kept
  name/destination/budget from early turns.

## Earlier Update: Model Routing + Deep Research (2026-12-13)

- `model_router.py`: local heuristic picks fast (gpt-oss-20b) or smart (gpt-oss-120b) per turn;
  configurable `model_mode` (auto/fast/smart) from the Settings UI. `ModelWithBackup` gives
  fast->smart (any error) and smart->fast (rate limit). Do NOT use `Runnable.with_fallbacks` in the
  graph: it breaks LangSmith run tracking ("No indexed run ID"). Fast model has max_retries=0.
- `deep_research.py` + graph nodes research_planner -> researcher (Send, parallel) -> research_writer
  -> output_guard, triggered by configurable `research_mode`. State: research_plan, research_notes
  (reducer `merge_notes`: None resets). Report message carries response_metadata["research"].
- Fixes found live: DDG throttling (retry/backoff, staggered researchers), relative DDG redirect URLs
  filtered, local [S#] tags renumbered/stripped, gpt-oss 【n】 citations normalised, Markdown list
  renumbering avoided (- **[n]**), fetch total deadline.
- Frontend: Deep research toggle, Auto/Fast/Smart control, model badge, live research steps,
  per-user research limit. Tests: 92 passing. Live verified: routing tiers, 3 research reports.

## Earlier Update: Agentic Tools, Approval Interrupts, Routing, Caching (2026-12-13)

- New `agent_tools.py`: web_search, news_search, fetch_url (SSRF-safe), safe AST calculator,
  get_stock_price (Yahoo chart API + chart artifact, Alpha Vantage fallback), currency_convert,
  get_weather, wikipedia_lookup, datetime_tool, manage_notes (store namespace ("notes", user_id)).
- Graph: chat_node -> tool_gate -> tools. tool_gate enforces per-tool guardrails and calls
  `interrupt()` for approval-required calls (TOOLS_REQUIRE_APPROVAL, default manage_notes add/delete),
  then dispatches approved calls with `Send("tools", [calls])` (parallel). Rejected/declined calls
  become error ToolMessages.
- Tool routing per turn (`route_tools`), bound models cached per tool set.
- Tool result cache (TTL + LRU, errors never cached). ToolNode `wrap_tool_call` logs timing and caps output.
- Frontend: live agent steps in st.status, "Agent steps" expander, stock line charts from ToolMessage
  artifacts, Approve/Decline card (composer disabled while pending; restored on thread reload).
- Branding generalised to "Copilot" (general-purpose agent). LangSmith traces redact secrets.
- Tests: 84 passing (new test_agent_tools.py). Live-checked: stocks, weather+time, notes approve/decline.

## Earlier Update: Automatic Cross-Thread Memory, Guardrail Test Script

- Memory is now automatic: graph forks after input_guard into chat_node and
  memory_writer (parallel, no added latency). memory_writer uses
  user_memory.MemoryExtractor (openai/gpt-oss-20b, JSON mode) to learn profile
  facts, forget on user intent, and record a per-thread topic
  (namespace ("episodes", user_id)). Recall injects facts + 5 recent other-thread
  topics. Extractor output is validated and grounded in the user's words.
  MEMORY_AUTO=false restores explicit save_memory-tool mode.
- Frontend: memory_writer tokens are silenced (SILENT_NODES); toast
  "Remembered: ... · Forgot: ..."; sidebar lists recent topics.
- Guardrails: classifiers see "the value" instead of [REDACTED X] markers
  (Prompt Guard false positive); safety falls back to openai/gpt-oss-20b when
  safeguard is rate-limited (2000 TPM is easy to exhaust).
- guardrail_check.py: red-team PASS/FAIL table against real classifiers.
- 68 tests pass. Live run and AppTest of the real script verified with scratch DBs.

## Previous Update: Guardrails, RAG/Memory Fixes, Production Hardening

User asked to add security guardrails (NeMo if efficient), fix flaky RAG and
memory, and make the app production grade. README sections Architecture,
Guardrails, Long-Term Memory, RAG, Efficiency, Configuration and Security Notes
are the current reference; they supersede older notes below where they differ.

- New modules: guardrails.py (input/retrieval/output rails), rag_store.py
  (persisted per-thread FAISS, no pickle). Backend imports without side effects.
- Graph: START -> input_guard -> chat_node <-> tools -> output_guard -> END.
- NeMo Guardrails evaluated and NOT used (extra LLM calls on the same 8k-TPM
  Groq quota, heavy deps, poor fit with tool calling + streaming). Native rails
  use Groq Prompt Guard 2 (every message) and gpt-oss-safeguard-20b (risk-gated,
  its quota is 2000 TPM) with 429 cooldown and fail-open default.
- RAG root causes fixed: there was no system prompt (model skipped rag_tool),
  indexes were RAM-only, top-4 chunks could not cover a full resume.
- Memory root causes fixed: strict regex rejected most facts, toggle reset to
  off each session, RAM store lost on restart. Now intent-based, grounded,
  batch save_memory(memories=[...]), SQLite/Postgres store, toggle persisted.
- Token efficiency: old tool outputs dropped from history, history budget,
  max_tokens cap, tool-round cap, per-user message rate limit.
- Auth: PBKDF2 600k with rehash on login, min 8 chars, login lockout.
- Deliberate quality/behaviour changes the user authorised by asking for
  efficiency: history trimming (MAX_HISTORY_TOKENS), memory default on.
- 57 tests pass (test_frontend, test_memory, test_backend). Live checks against
  real Groq + MiniLM on scratch databases passed (RAG answer, injection block,
  harmful block, 4-fact memory save + cross-thread recall, key redaction).
- An earlier test run accidentally wrote to the real auth.db because the test
  harness patched AUTH_DB_PATH by string match; it was restored from git (it was
  unmodified at session start) and tests now use an env var plus an assertion.
- Open: auth.db, chatbot.db-wal, chatbot.db-shm are tracked in git (likely cause
  of the Cloud malformed-DB error). Not untracked; awaiting user decision.
  Nothing committed or pushed.

## Latest Incident: Groq Rate Limit

The user supplied Cloud logs for the generic "response could not finish" error.
The confirmed exception was `groq.RateLimitError` (HTTP 429), an 8,000
tokens-per-minute quota. Supplied logs contained 18 successful model requests,
20 HTTP 429s, and requested-token values of 2,354 and 6,250. Memory recall was
completing. These logs do not prove which tool caused every repeated call.
Do not diagnose this incident as an invalid key or failed Postgres store.

The frontend now persists a safe rate-limit message and error reference. After
a 60-second cooldown the user can click Retry response. It resumes a pending
`chat_node` with null graph input, rather than appending the same HumanMessage.
The composer is blocked while this failed answer awaits retry; new/clear chat
is still an explicit alternative. Cooldown clicks send no request. There is
no automatic graph retry or sleep loop; existing SDK retries are unchanged.

The backend now stops offering `save_memory` after the first save tool result
in a human turn, including rejection/no-op, to prevent repeated save attempts.
The model and original tools remain available. A new user message re-enables
memory saving. This is a guard against one possible source of repeated calls,
not proof that it was the only source of the supplied quota failure.

Four regression tests were added: sanitized 429 messages, cooldown/resume UI,
one memory-save offer per user turn, and real checkpoint resume without replay
of completed memory writes. The suite now contains 26 tests; consult the most
recent run before claiming a pass. No history trimming, model/temperature
change, paid quota upgrade, or new dependency was introduced.

Deploy both backend and frontend and reboot to load the new cached backend.
RAM-only memory is lost on reboot; Postgres-backed memory is separate from the
chat checkpointer. Waiting cannot solve a single request larger than its limit,
and other users of the same provider account may exhaust shared quota again.

## Latest Update: Opt-In User Memory

The user explicitly requested cross-thread long-term memory after the composer
fix. This authorizes recall prompt/tool additions ONLY while memory is enabled;
default-off behavior and the model, temperature, RAG, chunking, and existing
tools remain unchanged. The earlier historical notes below predate this feature.

- New `user_memory.py` contains the policy, store factory, namespaces, CRUD,
  and recall. Backend graph compilation now passes both checkpointer and store.
- `DATABASE_URL` selects Postgres with setup migrations; otherwise an indexed
  in-process store is used and logged. MiniLM and 384 dimensions are reused.
  Postgres startup failure is explicit, sanitized, and does not fall back to RAM.
- New requirements: `langgraph-checkpoint-postgres>=3.0.0` and
  `psycopg[binary,pool]>=3.2.0` (including binary and pool distributions).
- Accounts gain a backfilled stable `memory_user_id` UUID. This authenticated
  value forms namespace `("memories", user_id)`; thread ownership still uses
  the existing numeric ID prefix. Identity is not in the model tool schema.
- Sidebar Memory is off by default, with list/edit/delete/confirmed clear all,
  persistence notice, and saved-memory toast. Sign out/in after an old session
  to receive the new authenticated memory identity.
- Save tool requires an explicit latest-human `Remember that <exact fact>`.
  Eight single-value categories are supported: name, current_employer,
  target_role, preferred_location, response_style, preferred_language,
  career_goal, skills. Compound requests save each fact (max 4 per message).
  Upserts use the category as a stable key; repeated values are no-ops.
- The bounded first-person schema and conservative privacy filters reject
  sensitive markers, numbers, tokens, health/payment terms, source markers,
  and instruction-like content before embedding/writing. They can reject safe
  facts too and are not an unrestricted multilingual sensitive-data detector.
- Recall searches the latest human message for up to four same-user matches,
  injects a transient Known about the user system message, and logs
  `memory_recall_seconds`. No raw facts or queries are logged by this feature.
- Deleting memories does not scrub chat checkpoints, old answers, or backups.
  Verify forgetting in a fresh thread; the original transcript still exists.
- Test suite now has 22 passing tests: 11 frontend and 11 memory tests, with
  fake embeddings/models plus actual LangGraph store/tool injection. Postgres
  factory/setup behavior is mocked, not a real database connectivity test.
- New `test_memory.py`; existing `test_frontend.py` extended. Run
  `myenv\Scripts\python.exe -m unittest test_frontend test_memory -v`.
- README has full storage setup, privacy limitations, and two-thread manual
  verification steps. Live Groq recall, real MiniLM indexing, and real Postgres
  require manual/environment validation. No paid service was provisioned.

The older SQLite corruption issue remains separate: Postgres memory does not
replace, reset, repair, or migrate the chat checkpoint database.

This document summarizes the preceding coding conversation and current local
implementation. Give it to another AI along with the relevant source files.
It is a context handoff, not an automatically loaded agent skill. Source code
and newer user instructions take precedence if they differ from this snapshot.
No credentials or private resume contents are included here.

## Start Here

The user wanted a cleaner, wider, smoother Streamlit resume chatbot without
changing answer quality. That UI/performance work is implemented locally.
The current deployment blocker is a confirmed corrupted SQLite checkpoint
database on Streamlit Cloud, not a model or retrieval error.

The backend now supports an explicit alternative database path. This provides
a fresh-start option; it does not repair or migrate the corrupt database.
All eight earlier regression tests passed after the composer layout follow-up;
the memory update above expands the passing suite to 22 tests.
Cloud repair, deployment of the latest local changes, and acceptance of empty
history have NOT been verified.

## User Requirements And Decisions

- Diagnose slowness before changing code; do not claim unmeasured speed gains.
- Preserve retrieval, prompts, model choice, and answer quality unless the user
  approves a change. Do not silently shorten LLM history.
- The user selected a clean light theme with a teal accent and selected
  "Preserve answer behavior" when asked about quality-affecting changes.
- Use native Streamlit components and a TOML theme, not large CSS injections.
- Keep authentication, per-user history, PDF uploads, and streaming working.
- Provide useful loading/error states, source previews, copy-friendly answers,
  example questions, and latency measurements.
- Do not add paid services or heavy dependencies. Only the existing Streamlit
  minimum was raised for the native layout APIs used.
- Never hardcode API keys or ask the user to paste secrets into chat.
- Never delete, reset, replace, or migrate existing databases automatically.
- No commits, pushes, or new Git branches were requested or performed by the
  assistant. Do not assume local changes are deployed.

## Project And Environment

- Workspace: `d:\LangGarph-tutorials` on Windows.
- Local environment: `myenv`, with Python 3.13 observed during earlier checks.
- Local Streamlit version observed: 1.63.0.
- Deployment: Streamlit Community Cloud, `https://chat69.streamlit.app/`.
- Cloud repository reported in logs: `nityamsoni/agentic-chantbot-`, branch `main`.
- Cloud working directory: `/mount/src/agentic-chantbot-/`.
- Cloud entry point: `streamlit_frontend_resumechat_feature.py`.
- Provided cloud logs report Python 3.14.10 and Streamlit 1.66.1. These version
  differences are not evidence of the cause of SQLite corruption.
- A local server was started at `http://127.0.0.1:8502` using the VS Code task
  "Resume Chat". Check whether it is still running; do not assume it is.
- Other tutorial notebooks and `streamlit_frontend.py` exist but were not the
  target frontend. Do not edit them without a task-specific reason.

## Relevant Files

- [langchain_backend.py](langchain_backend.py): tools, PDF ingestion, embeddings,
  graph construction, checkpoint configuration, and thread enumeration.
- [streamlit_frontend_resumechat_feature.py](streamlit_frontend_resumechat_feature.py):
  active app, account forms, session state, sidebar, sources, and streaming UI.
- [.streamlit/config.toml](.streamlit/config.toml): native light/teal theme.
- [requirements.txt](requirements.txt): Streamlit minimum is now 1.63.0.
- [test_frontend.py](test_frontend.py): eight isolated regression tests.
- [README.md](README.md): setup, diagnosis, measurement, and cloud recovery notes.
- Local database and WAL files exist. Their presence does not establish their
  integrity or whether they match the deployed database. Do not publish them.

## Backend Behavior To Preserve

- Groq model: `openai/gpt-oss-120b`; temperature: `0.7`.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`.
- PDF parsing: `PyPDFLoader`.
- Splitter: chunk size 1000 characters, overlap 200, existing separators retained.
- Vector store: FAISS; similarity search with `k=4`.
- Graph: START -> chat_node -> conditional tools/end; tools -> chat_node.
- Message reducer: LangGraph `add_messages`; full checkpointed history remains.
- Tools: `web_search`, `get_stock_price`, `calculator`, `rag_tool`.
- `rag_tool` uses the thread ID from `RunnableConfig` and returns query, context,
  document metadata, and source filename. Tool choice is still model-driven.
- `_THREAD_RETRIEVERS` and `_THREAD_METADATA` are process-local. Only the most
  recently indexed PDF is active per thread. Indexes do not survive restart.
- Public helper spelling `retrive_threads` is retained to preserve callers.
- Authentication uses a separate local SQLite database. Thread IDs are
  `u<user_id>:<uuid>`, and the frontend filters history by this prefix.

## Implemented Changes

1. Replaced the active frontend's large injected CSS with native components:
   centered chat, sidebar, account selector, examples, Markdown, expanders,
   status indicators, and file-enabled `st.chat_input`.
2. Added `load_backend()` with `st.cache_resource`, called after authentication.
   Python backend imports were already module-cached on normal reruns; do not
   incorrectly claim the original model reloaded on every Streamlit interaction.
3. Added lazy `get_embeddings()` with `st.cache_resource`. MiniLM construction
   happens on the first PDF upload, not before the login screen.
4. Cached nonempty sidebar titles in session state. Empty titles can still
   refresh after a first question. Checkpoint enumeration is throttled to
   30 seconds per session, with manual refresh available.
5. Kept `st.write_stream`; consume both graph `messages` and `updates` for
   streamed text, earlier tool status, and RAG source previews.
6. Sources include filename, human-readable PDF page, and a display-only snippet.
   These are retrieved evidence, NOT verified per-claim citations. Preview
   truncation does not truncate the context given to the model.
7. Added copy expanders, error and empty-response states, retained partial
   responses on failure, and hid welcome prompts after a valid submission.
8. PDF ingestion uses a content digest per thread, not filename alone, to avoid
   redundant indexing while recognizing changed uploads. Empty/extraction-free
   PDFs receive a clear error.
9. Clear chat creates a new graph thread. It does not merely erase the visible
   transcript and does not delete old checkpoints. Old history remains available.
10. Model, temperature, and top-k settings are read-only to preserve quality.
    Timing details are user-toggleable. No history trimming was introduced.
11. Groq requests use a 60-second timeout and up to two retries. This is not a
    whole-turn deadline: tool loops and retries can take longer. Stock requests
    retain the existing 10-second timeout.
12. Removed the embedded stock API credential in favor of `ALPHAVANTAGE_API_KEY`.
    The previously exposed key should be rotated. Groq uses `GROQ_API_KEY`.
13. Account database access uses `contextlib.closing` and explicit commits.
    SQLite connection context managers do not close connections themselves.
14. Checkpoint read failures are caught at the frontend history/render boundary,
    logged as `checkpoint_database_error` with SQLite codes when available, and
    shown as a storage error with "Retry storage". No empty-history or memory
    fallback is used to conceal a damaged SQLite file.
15. Backend `create_checkpointer()` reads `CHATBOT_DB_PATH`, defaulting to
    `chatbot.db`. SQLite connection still uses `check_same_thread=False`.
    The pre-existing MemorySaver fallback remains only when the SQLite saver
    import is unavailable, not when SQLite data is corrupt.

## Composer Layout Follow-Up

The user subsequently reported that the input stayed above the conversation.
They requested a centered input on an empty chat and bottom-pinned input after
an answer. The active composer had been inside nested containers, where
Streamlit renders it inline rather than pinning it.

`render_chat()` is now called at page level. It creates its own centered
900px content area; `render_composer()` is nested only for empty chats. For
active chats, the composer is called outside all layout containers so Streamlit
uses its native bottom region. New streamed messages target a pre-created
container above the input. After the first answer, one UI rerun changes layouts
without another graph call. Clear/new chat returns to the empty centered layout.
Errors are rendered from saved answer state so that rerun does not hide them.

A regression checks exactly one input, main-to-bottom layout paths, no duplicate
first graph turn, a second message, and reset after clearing. A temporary fake
backend browser preview verified 1440x900 desktop and 390x844 mobile layouts,
including centered empty inputs, pinned active inputs, and no horizontal
overflow. The preview file and task were removed after use. This does not
verify the deployed app or actual Groq latency; deploy the updated frontend.

## Confirmed Cloud Incident

The user initially supplied a redacted traceback and then complete cloud logs.
The decisive exception was repeated:

```text
DatabaseError: database disk image is malformed
```

The failing path was:

```text
main()
  -> sync_threads(user["id"])
  -> backend.retrive_threads()
  -> checkpointer.list(None)
  -> SqliteSaver.list(): cur.execute(query, param_values)
```

This confirms corruption of the checkpoint database being queried. It does
not establish what caused the corruption. It is not evidence that Groq,
MiniLM, Python 3.14, chunk size, or the new theme caused it.

The supplied trace showed the older unguarded frontend, rather than the latest
local error-handling patch. Check the deployed revision before assuming the
latest code is live. No cloud filesystem access or repair was performed.

The cloud logs also show large CUDA/PyTorch downloads and a platform workaround
for PyArrow 26. Those are separate deployment concerns, not a demonstrated
explanation of the SQLite corruption. Do not expand into dependency/model
changes without approval and focused evidence.

## Recovery Decision Still Required

Ask whether old conversations must be recovered or whether the user accepts
starting with empty history. Do not assume permission to lose context.

If old conversations matter:

- Obtain a consistent backup of the DEPLOYED checkpoint database before restart,
  redeployment, or repair. Stop writers and account for associated WAL files.
- A local database with the same name is not a backup of the deployed file.
- Diagnose/recover on a copy. Do not run destructive fixes on the only original.
- No recovery tool or migration has been implemented or verified in this session.

If the user explicitly accepts empty history:

1. Deploy the updated code containing `create_checkpointer()`.
2. Add this root-level value in Streamlit Cloud app settings > Secrets,
   outside any TOML table, choosing a filename that does not already exist:

   ```toml
   CHATBOT_DB_PATH = "chatbot_fresh.db"
   ```

3. Reboot the app so the cached backend opens the configured file.
4. Verify login, new-chat streaming, and reopening newly saved history.

Streamlit exposes root-level secrets as environment variables. The path change
does not overwrite the old file, but does NOT migrate or recover its chats.
The auth database path is unchanged. Cloud local storage is ephemeral, so a
reboot/redeploy is not guaranteed to preserve either database or the only backup.
No automatic path switch was applied locally or remotely.

## Validation Already Performed

- All eight tests passed after the composer follow-up. No external API calls
  or embedding downloads were needed for those tests.
- The suite covers registration/login; streaming and restored sources; title
  caching; clear-chat isolation; stream errors; per-user filtering/logout;
  malformed source payloads; SQLite errors and retry; and explicit selection
  of a fresh SQLite file while preserving a damaged fixture byte-for-byte.
- Most frontend tests use AppTest with a fake graph and temporary auth files.
  The configurable database test uses the real installed SQLite saver.
- Editor diagnostics reported no errors in the changed Python files.
- Live login-page checks at 1440px and 390px found no horizontal overflow.
  Authenticated chat was checked via AppTest, not a real-account browser session.
- A focused backend probe confirmed unchanged embedding model selection and
  RAG result shape/missing-document behavior without loading real embeddings.
- An extra Groq client-configuration probe timed out locally. Do not report
  it as a pass. Real Groq streaming and real PDF ingestion remain unverified.
- No real before/after model latency benchmark or multi-user load test was run.
- No deployed database repair, migration, or successful cloud reboot was verified.

## Commands

Run from the project root using the existing Windows environment:

```powershell
.\myenv\Scripts\python.exe -m unittest test_frontend -v
.\myenv\Scripts\python.exe -m streamlit run streamlit_frontend_resumechat_feature.py --server.port=8502
```

If dependencies need installation:

```powershell
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
```

For performance measurement, enable Settings > Timing details. Server logs use
`ingestion_seconds`, `retrieval_seconds`, `time_to_first_token_seconds`, and
`total_response_seconds`. Compare the same PDF, questions, history, and machine;
separate cold startup/first upload from warm runs. Do not present fake-graph
timings as Groq performance numbers.

## Testing And Tooling Pitfalls

- AppTest uses a 30-second harness timeout because first-use imports can exceed
  the default three seconds. This does not change application API timeouts.
- Do not restore the entire `sys.modules` dictionary around AppTests. Removing
  newly imported NumPy modules caused native-extension reload errors. The test
  harness now restores only the mocked `langchain_backend` entry.
- A PowerShell terminal encountered an interactive publisher-trust prompt for
  VS Code shell integration. Do not silently change execution/trust policy.
  Python checks were subsequently run with the selected-interpreter snippet tool.
- Preserve unrelated user edits. Inspect current files before applying patches.
- Do not read, print, commit, or include local secret values in another handoff.

## Suggested Next Message To The User

"The cloud logs confirm a corrupted checkpoint database. Do you need to
recover the old chats, or do you approve starting with a fresh chat-history
file? I can guide that path without changing the model or retrieval settings."