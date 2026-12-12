import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
import uuid
from collections import deque
from contextlib import closing
from time import monotonic, perf_counter, time
from typing import Any, Iterator

import re

import streamlit as st
from groq import RateLimitError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore


def _refresh_stale_modules() -> None:
    """Streamlit Cloud redeploys re-run this script but keep previously imported
    helper modules. If an old user_memory is loaded, reload the helpers (and drop
    the cached backend) so new code is used without a manual reboot."""
    import importlib
    import sys

    loaded = sys.modules.get("user_memory")
    if loaded is None or hasattr(loaded, "list_episodes"):
        return
    for name in ("guardrails", "rag_store", "user_memory", "langchain_backend"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    st.cache_resource.clear()


_refresh_stale_modules()
from user_memory import list_memories, list_episodes, edit_memory, delete_memory, clear_memories  # noqa: E402

APP_TITLE = "Agentic RAG Chatbot"
APP_SUBTITLE = "Long-Term Memory"

st.set_page_config(
    page_title=f"{APP_TITLE} | {APP_SUBTITLE}", page_icon=":material/description:",
    layout="wide", initial_sidebar_state="expanded",
)

AUTH_DB_PATH = os.getenv("AUTH_DB_PATH", "auth.db")
HISTORY_REFRESH_SECONDS = 30
PBKDF2_ITERATIONS = 600_000
MIN_PASSWORD_LENGTH = 8
MAX_LOGIN_FAILURES = 5
LOGIN_LOCK_SECONDS = 300
USER_MESSAGES_PER_MINUTE = int(os.getenv("USER_MESSAGES_PER_MINUTE", "8"))
MEMORY_DEFAULT_ENABLED = os.getenv("MEMORY_DEFAULT_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
SUGGESTED_PROMPTS = [
    "Review my resume for a GenAI Engineer role",
    "Summarize the skills section",
    "What's missing from this resume?",
    "Rewrite my project bullets to be more impactful",
]
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_backend() -> Any:
    """Import the shared graph once, after authentication."""
    import langchain_backend
    return langchain_backend


class SlidingWindowLimiter:
    """Process-wide per-key limiter shared by every session (login and chat throttling)."""

    def __init__(self) -> None:
        self._events: dict[str, deque] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window: float, *, record: bool = True) -> float:
        """Return seconds to wait (0 = allowed). Records the event when allowed and record=True."""
        now = monotonic()
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and now - events[0] > window:
                events.popleft()
            if len(events) >= limit:
                return window - (now - events[0])
            if record:
                events.append(now)
            return 0.0

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)


@st.cache_resource(show_spinner=False)
def get_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter()


def auth_connection() -> sqlite3.Connection:
    return sqlite3.connect(AUTH_DB_PATH, timeout=30)


def init_auth_db() -> None:
    """Create the existing local account table if needed."""
    with closing(auth_connection()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
                phone TEXT NOT NULL, password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
        if "memory_user_id" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN memory_user_id TEXT")
        if "memory_enabled" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN memory_enabled INTEGER")
        for (user_id,) in conn.execute("SELECT id FROM users WHERE memory_user_id IS NULL").fetchall():
            conn.execute("UPDATE users SET memory_user_id = ? WHERE id = ? AND memory_user_id IS NULL",
                         (str(uuid.uuid4()), user_id))
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_memory_user_id ON users(memory_user_id)")
        conn.commit()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def needs_rehash(stored_hash: str) -> bool:
    """Legacy SHA-256 or low-iteration hashes are upgraded after a successful login."""
    parts = stored_hash.split("$")
    return len(parts) != 4 or parts[0] != "pbkdf2_sha256" or not parts[1].isdigit() or int(parts[1]) < PBKDF2_ITERATIONS


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify salted hashes and supported legacy SHA-256 hashes."""
    try:
        if "$" not in stored_hash:
            return hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), stored_hash)
        algo, iterations, salt, digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(actual, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


def register_user(name: str, email: str, phone: str, password: str) -> tuple[bool, str]:
    name, email, phone = name.strip(), normalize_email(email), phone.strip()
    if not name:
        return False, "Name is required."
    if len(name) > 100:
        return False, "Name is too long."
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Enter a valid email."
    if not re.fullmatch(r"\+?[0-9 ()\-]{7,20}", phone):
        return False, "Enter a valid phone number."
    if len(password) < MIN_PASSWORD_LENGTH or len(password) > 128:
        return False, f"Password must be {MIN_PASSWORD_LENGTH}-128 characters."
    if password.casefold() in {email.casefold(), name.casefold()}:
        return False, "Password must not match your name or email."
    try:
        with closing(auth_connection()) as conn:
            conn.execute(
                "INSERT INTO users (name, email, phone, password_hash, memory_user_id) VALUES (?, ?, ?, ?, ?)",
                (name, email, phone, hash_password(password), str(uuid.uuid4())),
            )
            conn.commit()
        return True, "Registration successful. Please log in."
    except sqlite3.IntegrityError:
        return False, "Email already registered."


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    email = normalize_email(email)
    with closing(auth_connection()) as conn:
        row = conn.execute(
            "SELECT id, name, email, phone, password_hash, memory_user_id, memory_enabled FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if row is None or not verify_password(password, row[4]):
            return None
        if needs_rehash(row[4]):
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), row[0]))
            conn.commit()
    memory_enabled = MEMORY_DEFAULT_ENABLED if row[6] is None else bool(row[6])
    return dict(zip(("id", "name", "email", "phone", "memory_user_id", "memory_enabled"),
                    (*row[:4], row[5], memory_enabled)))


def login(email: str, password: str) -> tuple[dict[str, Any] | None, str]:
    """Authenticate with per-email lockout after repeated failures."""
    key = f"login:{normalize_email(email)}"
    limiter = get_limiter()
    wait = limiter.hit(key, MAX_LOGIN_FAILURES, LOGIN_LOCK_SECONDS, record=False)
    if wait > 0:
        return None, f"Too many failed attempts. Try again in {int(wait // 60) + 1} minutes."
    user = authenticate_user(email, password)
    if user is None:
        limiter.hit(key, MAX_LOGIN_FAILURES, LOGIN_LOCK_SECONDS)
        logger.info("login_failed")
        return None, "Invalid email or password."
    limiter.reset(key)
    return user, ""


def save_memory_preference() -> None:
    """Persist the sidebar memory toggle so it survives sign-out and restarts."""
    user = st.session_state.get("auth_user")
    if not user:
        return
    enabled = st.session_state.get("memory_enabled") is True
    user["memory_enabled"] = enabled
    try:
        with closing(auth_connection()) as conn:
            conn.execute("UPDATE users SET memory_enabled = ? WHERE id = ?", (int(enabled), user["id"]))
            conn.commit()
    except sqlite3.Error:
        logger.exception("memory_preference_save_failed")


def render_auth() -> None:
    """Render account forms without importing embedding or model resources."""
    with st.container(horizontal_alignment="center"):
        with st.container(width=480):
            st.title(APP_TITLE)
            st.caption(APP_SUBTITLE)
            mode = st.segmented_control("Account", ["Login", "Register"], default="Login")
            if mode == "Register":
                with st.form("register_form"):
                    name = st.text_input("Name")
                    email = st.text_input("Email")
                    phone = st.text_input("Phone number")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Create account", use_container_width=True)
                if submitted:
                    ok, message = register_user(name, email, phone, password)
                    (st.success if ok else st.error)(message)
            else:
                with st.form("login_form"):
                    email = st.text_input("Email")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Sign in", use_container_width=True)
                if submitted:
                    user, problem = login(email, password)
                    if user:
                        st.session_state.auth_user = user
                        st.session_state.memory_enabled = user["memory_enabled"]
                        st.rerun()
                    st.error(problem)


def user_thread_prefix(user_id: int) -> str:
    return f"u{user_id}:"


def generate_thread_id(user_id: int) -> str:
    return f"{user_thread_prefix(user_id)}{uuid.uuid4()}"


def is_user_thread(thread_id: str, user_id: int) -> bool:
    return str(thread_id).startswith(user_thread_prefix(user_id))


def build_config(thread_id: str) -> dict[str, Any]:
    user = st.session_state.get("auth_user")
    if not user or not is_user_thread(thread_id, user["id"]):
        raise ValueError("An authenticated owner is required for this conversation.")
    return {
        "configurable": {
            "thread_id": thread_id, "thread_owner_id": str(user["id"]),
            "user_id": user.get("memory_user_id"),
            "memory_enabled": st.session_state.get("memory_enabled", False) is True,
        },
        "metadata": {"thread_id": thread_id}, "run_name": "chat_turn",
    }


def load_converstaion(thread_id: str) -> list[BaseMessage]:
    return backend.chatbot.get_state(build_config(thread_id)).values.get("messages", [])


def extract_sources(message: ToolMessage) -> list[dict[str, Any]]:
    """Read source previews from the existing RAG tool output."""
    if message.name != "rag_tool" or not isinstance(message.content, str):
        return []
    try:
        payload = json.loads(message.content)
    except (ValueError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    sources = []
    metadata = payload.get("metadata", [])
    for index, text in enumerate(payload.get("context", [])):
        meta = metadata[index] if index < len(metadata) else {}
        page = meta.get("page_label")
        if page is None and isinstance(meta.get("page"), int):
            page = meta["page"] + 1
        sources.append({"filename": payload.get("source_file") or "Uploaded PDF",
                        "page": page, "snippet": str(text)[:700]})
    return sources


def format_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Restore visible answers and their retrieved source previews."""
    formatted = []
    sources: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            sources = []
            formatted.append({"role": "user", "content": message.content})
        elif isinstance(message, ToolMessage):
            sources.extend(extract_sources(message))
        elif isinstance(message, AIMessage) and message.content:
            formatted.append({"role": "assistant", "content": message.content,
                              "sources": list(sources)})
    return formatted


def get_thread_title(thread_id: str) -> str:
    titles = st.session_state.setdefault("thread_titles", {})
    if thread_id in titles:
        return titles[thread_id]
    for message in load_converstaion(thread_id):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            content = message.content.strip()
            if content:
                titles[thread_id] = content[:40]
                return titles[thread_id]
    return "New conversation"


def reset_chat(user_id: int) -> None:
    """Start an empty graph thread without deleting saved conversations."""
    thread_id = generate_thread_id(user_id)
    st.session_state.thread_id = thread_id
    st.session_state.chat_thread.append(thread_id)
    st.session_state.message_history = []


def select_thread(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    st.session_state.message_history = format_messages(load_converstaion(thread_id))


def sync_threads(user_id: int, force: bool = False) -> None:
    """Throttle checkpoint enumeration within this user's session."""
    now = perf_counter()
    if not force and now - st.session_state.get("threads_refreshed", -float("inf")) < HISTORY_REFRESH_SECONDS:
        return
    lister = getattr(backend, "list_user_threads", None)
    threads = lister(user_thread_prefix(user_id)) if lister else sorted(backend.retrive_threads())
    for thread_id in threads:
        if is_user_thread(thread_id, user_id) and thread_id not in st.session_state.chat_thread:
            st.session_state.chat_thread.append(thread_id)
    st.session_state.threads_refreshed = now


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Retrieved sources ({len(sources)})"):
        for source in sources:
            page = f" | Page {source['page']}" if source.get("page") is not None else ""
            st.text(f"{source['filename']}{page}")
            st.caption(source["snippet"])


def render_sidebar(user: dict[str, Any]) -> None:
    with st.sidebar:
        st.header(APP_TITLE)
        st.caption(user["name"])
        if st.button("New conversation", icon=":material/add:", use_container_width=True, type="primary"):
            reset_chat(user["id"])
            st.rerun()
        if st.button("Clear current chat", icon=":material/refresh:", use_container_width=True,
                     help="Starts a fresh chat. The previous conversation stays in History."):
            reset_chat(user["id"])
            st.rerun()
        with st.expander("Settings"):
            st.text_input("Model", "openai/gpt-oss-120b", disabled=True)
            st.number_input("Temperature", value=0.7, disabled=True)
            st.number_input("Retrieved chunks", value=4, disabled=True)
            st.toggle("Timing details", key="show_timings")
        render_memory(user)
        with st.expander("About"):
            st.caption("Groq | LangGraph | MiniLM | FAISS | Guardrails")
            st.caption("Messages pass input and output safety checks. PDF indexes are saved per chat; "
                       "on hosts with ephemeral storage they may need re-uploading after a redeploy.")
        st.divider()
        heading, refresh = st.columns([4, 1])
        heading.subheader("History")
        if refresh.button("", icon=":material/sync:", help="Refresh history"):
            sync_threads(user["id"], force=True)
        for thread_id in reversed(st.session_state.chat_thread):
            if st.button(get_thread_title(thread_id), key=f"thread_{thread_id}",
                         use_container_width=True,
                         type="primary" if thread_id == st.session_state.thread_id else "secondary"):
                select_thread(thread_id)
                st.rerun()
        st.divider()
        if st.button("Sign out", icon=":material/logout:", use_container_width=True):
            for key in list(st.session_state):
                del st.session_state[key]
            st.rerun()


def render_memory(user: dict[str, Any]) -> None:
    """Manage only the authenticated user's opt-in cross-thread memories."""
    if st.session_state.get("memory_notice"):
        st.toast(st.session_state.pop("memory_notice"))
    with st.expander("Memory"):
        st.toggle("Enable memory", key="memory_enabled", disabled=not bool(user.get("memory_user_id")),
                  on_change=save_memory_preference,
                  help="Learns stable facts you share about yourself (role, skills, goals, preferences) and "
                       "what each chat was about. Shared across all your conversations. Say 'forget ...' or "
                       "delete below. Passwords, IDs, payment and health details are never stored.")
        if not user.get("memory_user_id"):
            st.caption("Sign out and sign in again to enable memory.")
            return
        store = backend.memory_store
        st.caption("Temporary memory · resets on server restart" if isinstance(store, InMemoryStore)
                   else "Persistent memory")
        config = build_config(st.session_state.thread_id)
        try:
            memories = list_memories(store, config)
            if not memories:
                st.caption("No saved memories yet. Tell me about yourself, e.g. 'I'm a data analyst "
                           "aiming for a data engineer role'.")
            for memory in memories:
                version = hashlib.sha256(memory["fact"].encode()).hexdigest()[:12]
                with st.form(f"memory_{user['memory_user_id']}_{memory['key']}_{version}"):
                    st.caption(memory["category"].replace("_", " ").title())
                    fact = st.text_input("Fact", memory["fact"], max_chars=240)
                    update = st.form_submit_button("Save", icon=":material/save:")
                    remove = st.form_submit_button("Delete", icon=":material/delete:")
                if update:
                    edit_memory(store, config, memory["key"], fact)
                    st.session_state.memory_notice = "Memory updated"
                    st.rerun()
                if remove:
                    delete_memory(store, config, memory["key"])
                    st.session_state.memory_notice = "Memory deleted"
                    st.rerun()
            episodes = list_episodes(store, config, exclude_current=False, limit=8)
            if episodes:
                st.caption("Earlier conversations")
                st.markdown("\n".join(f"- {e['topic']}" for e in episodes))
            confirmed = st.checkbox("Confirm clear all memories", key="confirm_clear_memories")
            if st.button("Clear all memories", icon=":material/delete_sweep:",
                         disabled=not confirmed or not (memories or episodes)):
                clear_memories(store, config)
                st.session_state.memory_notice = "All memories cleared"
                st.rerun()
        except ValueError as error:
            st.warning(str(error))
        except Exception as error:
            logger.error("memory_management_failed error_type=%s", type(error).__name__)
            st.error("Memory storage is unavailable. Try again later.")


def document_info(thread_id: str) -> dict[str, Any] | None:
    """Session cache first, then the backend's persisted index (survives restarts and new sessions)."""
    doc = st.session_state.ingested_docs.get(thread_id)
    if doc is None and hasattr(backend, "get_document_info"):
        try:
            doc = backend.get_document_info(thread_id)
        except Exception:
            logger.exception("document_info_failed")
            doc = None
        if doc:
            st.session_state.ingested_docs[thread_id] = doc
    return doc


def ingest_uploaded_file(uploaded_file: Any, thread_id: str) -> None:
    """Index changed content once per thread, not merely once per filename."""
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    existing = st.session_state.ingested_docs.get(thread_id)
    if existing and existing["digest"] == digest:
        return
    started = perf_counter()
    with st.status("Indexing PDF...", expanded=False) as status:
        try:
            summary = backend.ingest_pdf(data, thread_id, uploaded_file.name)
        except Exception as error:
            status.update(label="PDF could not be indexed", state="error")
            if isinstance(error, ValueError):
                raise PdfRejected(str(error)) from None
            raise
        st.session_state.ingested_docs[thread_id] = {"digest": digest, **summary}
        status.update(label="PDF ready", state="complete")
    logger.info("ingestion_seconds=%.3f", perf_counter() - started)


class PdfRejected(Exception):
    """A PDF failed validation; the message is safe to show."""


GUARD_NODES = {"input_guard", "output_guard"}
# Nodes whose internal model tokens must never be shown as answer text.
SILENT_NODES = GUARD_NODES | {"memory_writer"}


def memory_notice_from_events(events: list[Any]) -> str:
    """Short toast text describing what auto memory learned or forgot this turn."""
    events = [e for e in events if isinstance(e, dict)]
    saved = [str(e.get("fact", "")) for e in events if e.get("op") == "saved"]
    forgot = [str(e.get("fact", "")) for e in events if e.get("op") == "forgot"]
    parts = []
    if saved:
        parts.append("Remembered: " + "; ".join(saved[:3]) + (f" (+{len(saved) - 3})" if len(saved) > 3 else ""))
    if forgot:
        parts.append("Forgot: " + "; ".join(forgot[:3]))
    return " · ".join(parts)


def stream_answer(user_input: str, thread_id: str, *, resume: bool = False) -> dict[str, Any]:
    """Stream the unchanged graph and record client-observed latency."""
    started = perf_counter()
    sources: list[dict[str, Any]] = []
    first_token: float | None = None
    answer_parts: list[str] = []
    memory_saved = False
    memory_problem = ""
    failure: dict[str, Any] = {}
    guard: dict[str, Any] = {}
    status = st.status("Checking message..." if not resume else "Thinking...", expanded=False)
    answer_box = st.empty()

    def tokens() -> Iterator[str]:
        nonlocal first_token, memory_saved, memory_problem
        for mode, event in backend.chatbot.stream(
            None if resume else {"messages": [HumanMessage(content=user_input)]},
            config=build_config(thread_id), stream_mode=["messages", "updates"],
        ):
            if mode == "updates":
                for node, update in event.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "input_guard":
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage) and message.content:
                                guard.update(blocked=True, reason=message.content)
                                answer_parts.append(message.content)
                                yield message.content
                            elif isinstance(message, HumanMessage) and message.additional_kwargs.get("redacted"):
                                guard.update(redacted=message.content)
                        status.update(label="Thinking...")
                        continue
                    if node == "output_guard":
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage):
                                guard.update(replaced=message.content)
                        continue
                    if node == "memory_writer":
                        events = update.get("memory_events") or []
                        notice = memory_notice_from_events(events)
                        if notice:
                            memory_saved = True
                            st.session_state.memory_notice = notice
                        elif any(isinstance(e, dict) and e.get("op") == "topic" for e in events):
                            memory_saved = True  # refresh sidebar topics
                        continue
                    for message in update.get("messages", []):
                        if isinstance(message, AIMessage) and message.tool_calls:
                            names = ", ".join(call["name"] for call in message.tool_calls)
                            status.update(label=f"Using {names}...")
                        elif isinstance(message, ToolMessage):
                            if message.name == "save_memory" and isinstance(message.content, str):
                                try:
                                    result = json.loads(message.content)
                                except ValueError:
                                    result = {"saved": False, "error": "The save request was invalid."}
                                if isinstance(result, dict) and result.get("saved") is True:
                                    memory_saved = True
                                    items = result.get("results") if isinstance(result.get("results"), list) else []
                                    saved_count = sum(1 for r in items if isinstance(r, dict) and r.get("saved")) or 1
                                    skipped = [r.get("error") for r in items if isinstance(r, dict) and r.get("error")]
                                    st.session_state.memory_notice = (
                                        f"Memory saved ({saved_count})" + (f" · not saved: {skipped[0]}" if skipped else ""))
                                elif isinstance(result, dict) and result.get("error"):
                                    memory_problem = str(result["error"])
                                    st.session_state.memory_notice = f"Not saved: {memory_problem}"
                            retrieved = extract_sources(message)
                            sources.extend(retrieved)
                            if message.name == "rag_tool" and not retrieved:
                                st.info("No PDF sources were returned for this question.")
                            status.update(label="Preparing answer...")
            else:
                message, metadata = event
                node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
                if node in SILENT_NODES:
                    continue
                if isinstance(message, AIMessage) and isinstance(message.content, str) and message.content:
                    if first_token is None:
                        first_token = perf_counter() - started
                        logger.info("time_to_first_token_seconds=%.3f", first_token)
                    answer_parts.append(message.content)
                    yield message.content

    error = False
    try:
        with answer_box:
            st.write_stream(tokens())
        if guard.get("replaced") is not None:
            answer_parts[:] = [guard["replaced"]]
            answer_box.markdown(guard["replaced"])
        if guard.get("blocked"):
            status.update(label="Blocked by guardrails", state="error")
        elif answer_parts:
            status.update(label="Complete", state="complete")
        else:
            error = True
            status.update(label="No answer received", state="error")
            if memory_problem:
                failure = {"error_message": f"Memory was not saved: {memory_problem} Try again with a short request such as 'Remember that my target role is Data Engineer'."}
            else:
                st.warning("No answer text was returned. Please try a new conversation.")
    except Exception as failure_error:
        error = True
        reference = uuid.uuid4().hex[:8]
        failure = {"error_reference": reference}
        if isinstance(failure_error, RateLimitError):
            failure.update({
                "error_kind": "rate_limit",
                "error_message": "Groq's rate limit was reached. Wait about a minute, then use Retry response below. Do not repeatedly resend the message.",
                "retry_at": time() + 60,
            })
        logger.exception("chat_turn_failed error_reference=%s", reference)
        status.update(label="Response interrupted", state="error")
    total = perf_counter() - started
    logger.info("total_response_seconds=%.3f success=%s", total, not error)
    return {"role": "assistant", "content": "".join(answer_parts), "sources": sources,
            "timing": {"first_token": first_token, "total": total}, "error": error,
            "memory_saved": memory_saved, "memory_problem": memory_problem,
            "guard_blocked": bool(guard.get("blocked")), "redacted_input": guard.get("redacted"), **failure}


def render_answer_details(message: dict[str, Any], *, allow_retry: bool = False) -> None:
    render_sources(message.get("sources", []))
    if message.get("error"):
        st.error(message.get("error_message", "The response could not finish. Check your connection and API configuration. Start a new conversation if this chat cannot continue."))
        if message.get("error_reference"):
            st.caption(f"Error reference: {message['error_reference']}")
        if allow_retry and message.get("error_kind") == "rate_limit":
            if st.button("Retry response", icon=":material/refresh:",
                         key=f"retry_{st.session_state.thread_id}_{message['error_reference']}"):
                remaining = message.get("retry_at", 0) - time()
                if remaining > 0:
                    st.warning(f"Wait another {int(remaining) + 1} seconds, then click Retry response. No request was sent.")
                else:
                    st.session_state.retry_response = st.session_state.thread_id
    if message.get("content"):
        with st.expander("Copy answer"):
            st.code(message["content"], language=None, wrap_lines=True)
    if st.session_state.get("show_timings") and message.get("timing"):
        timing = message["timing"]
        first = timing["first_token"]
        st.caption(f"First text: {first:.2f}s | Total: {timing['total']:.2f}s" if first is not None
                   else f"Total: {timing['total']:.2f}s | No text received")


def render_composer(thread_id: str, *, disabled: bool = False) -> Any:
    """Render one PDF-enabled composer in the caller's layout context."""
    return st.chat_input(
        "Ask a question or attach a PDF", accept_file=True, file_type=["pdf"],
        key=f"input_{thread_id}", disabled=disabled,
    )


def render_chat() -> None:
    """Center the empty composer and pin it below an active conversation."""
    thread_id = st.session_state.thread_id
    history = st.session_state.message_history
    had_history = bool(history)
    submission = None
    with st.container(horizontal_alignment="center"):
        with st.container(width=900):
            st.title(APP_TITLE)
            st.caption(APP_SUBTITLE)
            doc = document_info(thread_id)
            doc_status = st.empty()
            doc_status.caption(f"{doc['filename']} | {doc['documents']} pages" if doc else "No PDF attached")
            welcome = st.empty()
            if not had_history:
                with welcome.container():
                    with st.container(height=420, border=False, vertical_alignment="center"):
                        st.subheader("What would you like to work on?")
                        submission = render_composer(thread_id)
                        for index, column in enumerate(st.columns(2)):
                            with column:
                                for prompt in SUGGESTED_PROMPTS[index::2]:
                                    if st.button(prompt, use_container_width=True):
                                        st.session_state.pending_prompt = prompt
            for index, message in enumerate(history):
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if message["role"] == "assistant":
                        render_answer_details(message, allow_retry=index == len(history) - 1)
            turn = st.container()
    if had_history:
        waiting_retry = history[-1].get("error_kind") == "rate_limit"
        submission = render_composer(thread_id, disabled=waiting_retry)
    if st.session_state.pop("retry_response", None) == thread_id:
        snapshot = backend.chatbot.get_state(build_config(thread_id))
        if "chat_node" not in snapshot.next:
            turn.warning("This response has no pending model step to retry. Start a new conversation if needed.")
            return
        with turn:
            with st.chat_message("assistant"):
                answer = stream_answer("", thread_id, resume=True)
                render_answer_details(answer)
        history[-1] = answer
        st.rerun()
    pending = st.session_state.pop("pending_prompt", None)
    if submission is None and not pending:
        return
    text = (submission if isinstance(submission, str) else submission.text) if submission is not None else pending
    text = (text or "").strip()
    files = getattr(submission, "files", [])
    if files:
        try:
            with turn:
                ingest_uploaded_file(files[0], thread_id)
        except PdfRejected as rejected:
            turn.error(str(rejected))
            return
        except Exception:
            logger.exception("pdf_ingestion_failed")
            turn.error("Could not read this PDF. Use an unencrypted PDF with selectable text and try again.")
            return
        doc = st.session_state.ingested_docs[thread_id]
        doc_status.caption(f"{doc['filename']} | {doc['documents']} pages")
        text = text or "Please review the uploaded PDF and answer questions based on it."
    if not text:
        turn.info("Enter a message or attach a PDF.")
        return
    user = st.session_state.auth_user
    wait = get_limiter().hit(f"chat:{user['id']}", USER_MESSAGES_PER_MINUTE, 60)
    if wait > 0:
        turn.warning(f"You're sending messages too quickly. Wait {int(wait) + 1} seconds and try again.")
        return
    welcome.empty()
    history.append({"role": "user", "content": text})
    with turn:
        with st.chat_message("user"):
            st.markdown(text)
        with st.chat_message("assistant"):
            answer = stream_answer(text, thread_id)
            render_answer_details(answer)
    if answer.get("redacted_input"):
        history[-1]["content"] = answer["redacted_input"]
        st.session_state.memory_notice = "Sensitive values in your message were redacted"
    history.append(answer)
    st.session_state.thread_titles.setdefault(thread_id, text[:40])
    if (not had_history or answer.get("memory_saved") or answer.get("memory_problem")
            or answer.get("redacted_input") or answer.get("error_kind") == "rate_limit"):
        st.rerun()


def main() -> None:
    """Authenticate, restore user state, then render the native chat interface."""
    global backend
    init_auth_db()
    if not st.session_state.get("auth_user"):
        render_auth()
        return
    try:
        with st.spinner("Connecting..."):
            backend = load_backend()
    except Exception:
        logger.exception("backend_initialization_failed")
        st.error("Could not start the assistant. Check GROQ_API_KEY and the installed dependencies.")
        return
    user = st.session_state.auth_user
    for key, default in {"chat_thread": [], "thread_titles": {}, "ingested_docs": {},
                         "message_history": [], "show_timings": False,
                         "memory_enabled": user.get("memory_enabled", MEMORY_DEFAULT_ENABLED) is True}.items():
        st.session_state.setdefault(key, default)
    try:
        sync_threads(user["id"])
        if not is_user_thread(st.session_state.get("thread_id", ""), user["id"]):
            if st.session_state.chat_thread:
                select_thread(st.session_state.chat_thread[-1])
            else:
                reset_chat(user["id"])
        render_sidebar(user)
        render_chat()
    except sqlite3.DatabaseError as error:
        logger.exception(
            "checkpoint_database_error sqlite_errorname=%s sqlite_errorcode=%s",
            getattr(error, "sqlite_errorname", "unknown"),
            getattr(error, "sqlite_errorcode", "unknown"),
        )
        st.error("Chat storage is unavailable. Saved conversations could not be loaded safely.")
        st.caption("The database has not been reset. The app owner should check Manage app > Logs for checkpoint_database_error before attempting a repair.")
        if st.button("Retry storage", icon=":material/refresh:"):
            st.session_state.pop("threads_refreshed", None)
            st.rerun()


if __name__ == "__main__":
    main()