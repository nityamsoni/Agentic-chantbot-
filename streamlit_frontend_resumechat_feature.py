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
from langgraph.types import Command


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
from feedback import FeedbackStore, send_to_langsmith  # noqa: E402
from user_memory import list_memories, list_episodes, edit_memory, delete_memory, clear_memories  # noqa: E402

APP_TITLE = "Agentic RAG Chatbot"
APP_SUBTITLE = "Long-Term Memory"
BRAND = "Copilot"
AVATARS = {"assistant": ":material/auto_awesome:", "user": ":material/person:"}

APP_CSS = """
<style>
:root {
  --ink: #14201F; --muted: #5E6B69; --faint: #8A9592;
  --paper: #FBFAF7; --card: #FFFFFF; --line: #E7E4DC; --line-strong: #D9D4C8;
  --accent: #0F766E; --accent-deep: #0B4F4A; --accent-soft: #E7F3F0; --glow: #5EEAD4;
  --shadow-sm: 0 1px 2px rgba(20, 32, 31, .05);
  --shadow-md: 0 1px 2px rgba(20, 32, 31, .04), 0 8px 24px -8px rgba(20, 32, 31, .12);
  --shadow-lg: 0 2px 4px rgba(20, 32, 31, .04), 0 24px 48px -16px rgba(11, 79, 74, .22);
}

/* Agent: chart header + steps */
.rc-chart-head { display:flex; gap:.75rem; align-items:baseline; margin:.6rem 0 -.2rem; font-size:.92rem; }
.rc-chart-head b { font-family: "Fraunces", serif; font-size:1.05rem; color: var(--ink); }
.rc-chart-head span { color: var(--muted); }
.rc-chart-head .up { color: var(--accent); font-weight:600; }
.rc-chart-head .down { color: #B42318; font-weight:600; }
[data-testid="stExpander"] code { font-size:.8rem; }

/* Chrome */
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; padding-bottom: 6rem; }
::selection { background: #CDEDE7; }

/* Typography */
h1, h2, h3 { letter-spacing: -0.02em; color: var(--ink); }
[data-testid="stCaptionContainer"] { color: var(--muted); }

/* Buttons */
.stButton button, .stFormSubmitButton button {
  font-weight: 500; transition: transform .12s ease, box-shadow .2s ease, background .2s ease, border-color .2s ease;
}
.stButton button:hover, .stFormSubmitButton button:hover { transform: translateY(-1px); }
.stButton button:active, .stFormSubmitButton button:active { transform: translateY(0); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(180deg, #13877E 0%, var(--accent) 100%);
  border: 1px solid var(--accent-deep); box-shadow: 0 1px 0 rgba(255,255,255,.18) inset, var(--shadow-sm);
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  box-shadow: 0 1px 0 rgba(255,255,255,.18) inset, 0 6px 16px -6px rgba(15,118,110,.55);
}
button:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--glow) !important; outline-offset: 2px;
}

/* Inputs */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"] {
  background: var(--card); transition: border-color .2s ease, box-shadow .2s ease;
}
[data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--accent); box-shadow: 0 0 0 4px rgba(15,118,110,.12);
}

/* Forms and expanders as cards */
[data-testid="stForm"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  box-shadow: var(--shadow-md); padding: 1.6rem 1.6rem 1.2rem;
}
[data-testid="stExpander"] details {
  background: var(--card); border: 1px solid var(--line); border-radius: 12px; box-shadow: var(--shadow-sm);
}
[data-testid="stExpander"] summary { font-weight: 500; }

/* Sidebar */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  background: transparent; border-color: transparent; justify-content: flex-start; color: var(--ink);
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
  background: rgba(20,32,31,.05); border-color: transparent; transform: none;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left;
}
[data-testid="stSidebar"] [data-testid="stForm"] { padding: .8rem; box-shadow: none; }
[data-testid="stSidebar"] hr { margin: .8rem 0; border-color: var(--line); }

/* Chat */
[data-testid="stChatMessage"] { background: transparent; padding: .6rem .2rem; gap: .9rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: .75rem 1rem; box-shadow: var(--shadow-sm);
}
[data-testid="stChatMessageAvatarAssistant"] {
  background: linear-gradient(135deg, var(--accent) 0%, var(--accent-deep) 100%); color: #fff; border-radius: 10px;
}
[data-testid="stChatMessageAvatarUser"] { background: #EFE8DA; color: var(--ink); border-radius: 10px; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { line-height: 1.7; }
[data-testid="stChatMessageContent"] code { border-radius: 6px; }
[data-testid="stChatInput"] {
  border-radius: 18px; box-shadow: var(--shadow-lg); border: 1px solid var(--line-strong); background: var(--card);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); }
[data-testid="stBottomBlockContainer"] { background: linear-gradient(180deg, rgba(251,250,247,0) 0%, var(--paper) 30%); }
[data-testid="stToast"] { border-radius: 12px; box-shadow: var(--shadow-lg); }

/* Custom blocks */
.rc-brand { display: flex; align-items: center; gap: .6rem; font-weight: 600; color: var(--ink); }
.rc-mark {
  width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; color: #fff; font-size: 15px;
  background: conic-gradient(from 210deg, var(--accent-deep), var(--accent), #2BB3A3, var(--accent-deep));
  box-shadow: 0 4px 12px -4px rgba(15,118,110,.6);
}
.rc-brand small { display: block; font-weight: 400; color: var(--faint); font-size: .75rem; letter-spacing: .02em; }
.rc-user { display: flex; align-items: center; gap: .65rem; padding: .55rem .6rem; border-radius: 12px;
  background: var(--card); border: 1px solid var(--line); margin: .9rem 0 .7rem; }
.rc-avatar { width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center;
  background: #EFE8DA; color: var(--accent-deep); font-weight: 600; font-size: .8rem; }
.rc-user b { display: block; font-size: .88rem; color: var(--ink); line-height: 1.2; }
.rc-user span { font-size: .74rem; color: var(--faint); }
.rc-label { font-size: .7rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--faint);
  margin: .2rem 0 .3rem .2rem; }

.rc-topbar { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin-bottom: .4rem; }
.rc-chip { display: inline-flex; align-items: center; gap: .4rem; padding: .3rem .7rem; border-radius: 999px;
  font-size: .78rem; color: var(--muted); background: var(--card); border: 1px solid var(--line); }
.rc-chip.on { color: var(--accent-deep); background: var(--accent-soft); border-color: #CBE6E0; }
.rc-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--faint); }
.rc-chip.on .rc-dot { background: var(--accent); box-shadow: 0 0 0 3px rgba(15,118,110,.15); }

.rc-hero { text-align: center; margin: 1.5rem 0 1.4rem; animation: rc-rise .5s ease both; }
.rc-hero h1 { font-family: "Fraunces", Georgia, serif; font-weight: 500; font-size: clamp(2rem, 4vw, 2.7rem);
  margin: 0 0 .4rem; line-height: 1.15; }
.rc-hero h1 em { font-style: italic; color: var(--accent); }
.rc-hero p { color: var(--muted); margin: 0; font-size: 1rem; }

/* Auth */
.rc-auth-panel { position: relative; overflow: hidden; border-radius: 22px; padding: 2.4rem 2.2rem; min-height: 560px;
  color: #E9F5F2; display: flex; flex-direction: column; justify-content: space-between;
  background:
    radial-gradient(120% 80% at 100% 0%, rgba(94,234,212,.28) 0%, rgba(94,234,212,0) 55%),
    radial-gradient(90% 70% at 0% 100%, rgba(244,233,216,.18) 0%, rgba(244,233,216,0) 60%),
    linear-gradient(160deg, #0E5C56 0%, #0B3F3B 100%);
  box-shadow: var(--shadow-lg); animation: rc-rise .6s ease both; }
.rc-auth-panel::after { content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .5;
  background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
  background-size: 28px 28px; mask-image: radial-gradient(80% 60% at 70% 20%, #000 0%, transparent 75%); }
.rc-auth-panel > * { position: relative; z-index: 1; }
.rc-auth-panel .rc-brand { color: #fff; }
.rc-auth-panel .rc-mark { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); box-shadow: none; }
.rc-auth-panel h2 { font-family: "Fraunces", Georgia, serif; font-weight: 500; color: #fff; font-size: 2.2rem;
  line-height: 1.15; margin: 2.5rem 0 .8rem; }
.rc-auth-panel h2 em { color: var(--glow); font-style: italic; }
.rc-auth-panel p.lead { color: rgba(233,245,242,.8); font-size: 1rem; margin: 0 0 1.8rem; max-width: 30ch; }
.rc-feature { display: flex; gap: .8rem; align-items: flex-start; margin: 0 0 1rem; }
.rc-feature i { flex: none; width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
  font-style: normal; background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.16); font-size: 14px; }
.rc-feature b { display: block; color: #fff; font-weight: 600; font-size: .92rem; }
.rc-feature span { color: rgba(233,245,242,.72); font-size: .84rem; }
.rc-auth-foot { font-size: .76rem; color: rgba(233,245,242,.55); }
.rc-auth-head h3 { font-family: "Fraunces", Georgia, serif; font-weight: 500; font-size: 1.9rem; margin: .6rem 0 .25rem; }
.rc-auth-head p { color: var(--muted); margin: 0 0 1.1rem; }
.rc-fine { text-align: center; font-size: .76rem; color: var(--faint); margin-top: .9rem; }

@keyframes rc-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
@media (max-width: 900px) { .rc-auth-panel { min-height: auto; } .rc-auth-panel h2 { margin-top: 1.4rem; font-size: 1.8rem; } }
</style>
"""


def inject_css() -> None:
    st.html(APP_CSS)


def _initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", (name or "").strip()) if p]
    return ("".join(p[0] for p in parts[:2]) or "?").upper()


def _esc(text: Any) -> str:
    import html as _html
    return _html.escape(str(text or ""), quote=True)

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
    "Compare NVDA and AMD over the last 3 months",
    "What's the weather in Ahmedabad this week?",
    "Latest AI news, with sources",
    "Review my resume for a GenAI Engineer role",
    "Convert 2,500 USD to INR",
    "Add 'renew passport' to my notes",
]
TOOL_LABELS = {
    "web_search": "Searching the web", "news_search": "Checking the news", "fetch_url": "Reading page",
    "calculator": "Calculating", "get_stock_price": "Fetching market data", "currency_convert": "Converting currency",
    "get_weather": "Checking weather", "wikipedia_lookup": "Looking up Wikipedia", "datetime_tool": "Checking the clock",
    "manage_notes": "Notes", "rag_tool": "Searching your PDF", "analyze_data": "Analysing your data", "save_memory": "Saving to memory",
    "research": "Researching",
}
RESEARCH_PER_10_MIN = int(os.getenv("RESEARCH_PER_10_MIN", "3"))
TOOL_ICONS = {
    "research": "🔬",
    "web_search": "🔎", "news_search": "📰", "fetch_url": "🌐", "calculator": "🧮", "get_stock_price": "📈",
    "currency_convert": "💱", "get_weather": "🌤️", "wikipedia_lookup": "📚", "datetime_tool": "🕒",
    "manage_notes": "📝", "rag_tool": "📄", "analyze_data": "📊", "save_memory": "🧠",
}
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
        with st.container(width=1060):
            st.space("small")
            panel, form_column = st.columns([1.05, 1], gap="large", vertical_alignment="center")
            with panel:
                st.html(f"""
                <div class="rc-auth-panel">
                  <div>
                    <div class="rc-brand"><div class="rc-mark">✦</div><div>{BRAND}<small>{APP_TITLE}</small></div></div>
                    <h2>Ask anything.<br>It <em>gets it done</em>.</h2>
                    <p class="lead">An agentic copilot that searches, reads, calculates, tracks markets
                      and weather, reads your PDFs and remembers what matters to you.</p>
                    <div class="rc-feature"><i>⚡</i><div><b>10+ live tools, in parallel</b>
                      <span>Web, news, stocks, FX, weather, Wikipedia, maths, notes, your PDFs.</span></div></div>
                    <div class="rc-feature"><i>∞</i><div><b>Memory across chats</b>
                      <span>Learns your role, skills and goals. Edit or erase any time.</span></div></div>
                    <div class="rc-feature"><i>⛨</i><div><b>You stay in control</b>
                      <span>Actions wait for your approval. Guardrails screen every step.</span></div></div>
                  </div>
                  <div class="rc-auth-foot">Groq · LangGraph · FAISS · LangSmith</div>
                </div>""")
            with form_column:
                mode = st.segmented_control("Account", ["Login", "Register"], default="Login",
                                            label_visibility="collapsed")
                registering = mode == "Register"
                st.html(f"""<div class="rc-auth-head"><h3>{'Create your account' if registering else 'Welcome back'}</h3>
                    <p>{'Your own AI agent, ready in under a minute.' if registering
                        else 'Sign in to pick up where you left off.'}</p></div>""")
                if registering:
                    render_register_form()
                else:
                    render_login_form()
                st.html('<div class="rc-fine">Passwords are hashed with PBKDF2 · your data stays in your account</div>')


def render_register_form() -> None:
    with st.form("register_form", border=False):
        name = st.text_input("Name", placeholder="Asha Patel")
        email = st.text_input("Email", placeholder="you@example.com")
        phone = st.text_input("Phone number", placeholder="+91 98765 43210")
        password = st.text_input("Password", type="password", placeholder="At least 8 characters")
        submitted = st.form_submit_button("Create account", use_container_width=True, type="primary")
    if submitted:
        ok, message = register_user(name, email, phone, password)
        (st.success if ok else st.error)(message, icon=":material/check_circle:" if ok else ":material/error:")


def render_login_form() -> None:
    with st.form("login_form", border=False):
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password", placeholder="Your password")
        submitted = st.form_submit_button("Sign in", use_container_width=True, type="primary")
    if submitted:
        user, problem = login(email, password)
        if user:
            st.session_state.auth_user = user
            st.session_state.memory_enabled = user["memory_enabled"]
            st.rerun()
        st.error(problem, icon=":material/error:")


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
            "model_mode": str(st.session_state.get("model_mode") or "Auto").lower(),
            "research_mode": st.session_state.get("research_mode") is True,
            "answer_cache": st.session_state.get("answer_cache", True) is not False,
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


def tool_step(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args") or {}
    detail = ", ".join(str(v)[:50] for v in args.values() if v not in ("", None, 0))[:90]
    return {"id": call.get("id"), "name": call.get("name", ""), "detail": detail, "status": "running"}


def finish_step(steps: list[dict[str, Any]], message: ToolMessage) -> None:
    content = message.content if isinstance(message.content, str) else ""
    failed = message.status == "error" or '"error"' in content[:200]
    for step in steps:
        if step.get("id") == message.tool_call_id:
            step["status"] = "declined" if "declined" in content[:200] else ("error" if failed else "done")
            step["cached"] = '"cached": true' in content
            return


def extract_chart(message: ToolMessage) -> dict[str, Any] | None:
    artifact = getattr(message, "artifact", None)
    if message.name == "get_stock_price" and isinstance(artifact, dict) and len(artifact.get("history") or []) > 1:
        return artifact
    if message.name == "analyze_data" and isinstance(artifact, dict) and artifact.get("kind") == "table":
        return artifact
    return None


def format_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Restore visible answers with their sources, agent steps and charts."""
    formatted = []
    sources: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    charts: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            sources, steps, charts = [], [], []
            formatted.append({"role": "user", "content": message.content})
        elif isinstance(message, ToolMessage):
            sources.extend(extract_sources(message))
            finish_step(steps, message)
            chart = extract_chart(message)
            if chart:
                charts.append(chart)
        elif isinstance(message, AIMessage):
            steps.extend(tool_step(call) for call in message.tool_calls)
            research = (message.response_metadata or {}).get("research")
            if isinstance(research, dict):
                steps = [{"id": f"r{i}", "name": "research", "detail": q, "status": "done"}
                         for i, q in enumerate(research.get("questions") or [])]
            if message.content:
                formatted.append({"role": "assistant", "content": message.content, "sources": list(sources),
                                  "message_id": message.id,
                                  "steps": list(steps), "charts": list(charts),
                                  "model": model_label(message), "research": bool(research)})
    return formatted


def model_label(message: AIMessage) -> str:
    meta = message.response_metadata or {}
    if meta.get("research"):
        return "🔬 Deep research"
    if meta.get("model_tier") == "cache":
        similarity = (meta.get("semantic_cache") or {}).get("similarity")
        return "♻️ Cached answer" + (f" · {round(float(similarity) * 100)}% match" if similarity else "")
    name = str(meta.get("model_name") or "").split("/")[-1]
    tier = meta.get("model_tier")
    if not tier and not name:
        return ""
    if not tier:
        tier = "fast" if "20b" in name else "smart"
    return f"{'⚡ Fast' if tier == 'fast' else '🧠 Smart'}" + (f" · {name}" if name else "")


def pending_approval(thread_id: str) -> dict[str, Any] | None:
    """The approval request a paused run is waiting on, if any."""
    try:
        snapshot = backend.chatbot.get_state(build_config(thread_id))
    except Exception:  # noqa: BLE001
        return None
    for item in getattr(snapshot, "interrupts", ()) or ():
        value = getattr(item, "value", None)
        if isinstance(value, dict) and value.get("type") == "tool_approval":
            return value
    return None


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
    approval = pending_approval(thread_id)
    if approval:
        st.session_state.message_history.append({"role": "assistant", "content": "", "approval": approval})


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
        st.html(f"""<div class="rc-brand"><div class="rc-mark">✦</div><div>{BRAND}<small>{APP_SUBTITLE}</small></div></div>
            <div class="rc-user"><div class="rc-avatar">{_esc(_initials(user["name"]))}</div>
            <div><b>{_esc(user["name"])}</b><span>{_esc(user.get("email", ""))}</span></div></div>""")
        if st.button("New conversation", icon=":material/add:", use_container_width=True, type="primary"):
            reset_chat(user["id"])
            st.rerun()
        if st.button("Clear current chat", icon=":material/refresh:", use_container_width=True,
                     help="Starts a fresh chat. The previous conversation stays in History."):
            reset_chat(user["id"])
            st.rerun()
        with st.expander("Settings"):
            st.segmented_control("Model", ["Auto", "Fast", "Smart"], default="Auto", key="model_mode",
                                 help="Auto sends simple messages to gpt-oss-20b (fast) and reasoning, writing, "
                                      "code and document work to gpt-oss-120b (smart).")
            st.toggle("Answer cache", value=True, key="answer_cache",
                      help="Reuse earlier answers to the same stable question (never for live data, "
                           "follow-ups or PDF chats). Turn off to always get a fresh answer.")
            st.number_input("Temperature", value=0.7, disabled=True)
            st.number_input("Retrieved chunks", value=4, disabled=True)
            st.toggle("Timing details", key="show_timings")
        render_memory(user)
        with st.expander("About"):
            st.caption("Groq | LangGraph | MiniLM | FAISS | Guardrails")
            st.caption("Messages pass input and output safety checks. PDF indexes are saved per chat; "
                       "on hosts with ephemeral storage they may need re-uploading after a redeploy.")
        st.divider()
        heading, refresh = st.columns([4, 1], vertical_alignment="center")
        heading.html('<div class="rc-label">Recent chats</div>')
        if refresh.button("", icon=":material/sync:", help="Refresh history", type="tertiary"):
            sync_threads(user["id"], force=True)
        for thread_id in reversed(st.session_state.chat_thread):
            if st.button(get_thread_title(thread_id), key=f"thread_{thread_id}",
                         use_container_width=True, icon=":material/chat_bubble:",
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


DATA_SUFFIXES = (".csv", ".tsv", ".xlsx")


def dataset_info(thread_id: str) -> dict[str, Any] | None:
    data = st.session_state.setdefault("ingested_data", {}).get(thread_id)
    if data is None and hasattr(backend, "get_dataset_info"):
        try:
            data = backend.get_dataset_info(thread_id)
        except Exception:
            logger.exception("dataset_info_failed")
            data = None
        if data:
            st.session_state.ingested_data[thread_id] = data
    return data


def ingest_uploaded_data(uploaded_file: Any, thread_id: str) -> None:
    data = uploaded_file.getvalue()
    with st.status("Loading spreadsheet...", expanded=False) as status:
        try:
            summary = backend.ingest_dataset(data, thread_id, uploaded_file.name)
        except Exception as error:
            status.update(label="Spreadsheet could not be loaded", state="error")
            if isinstance(error, ValueError):
                raise PdfRejected(str(error)) from None
            raise
        st.session_state.setdefault("ingested_data", {})[thread_id] = summary
        status.update(label=f"Spreadsheet ready · {summary['rows']} rows, {len(summary['columns'])} columns",
                      state="complete")


def ingest_uploaded_file(uploaded_file: Any, thread_id: str) -> None:
    """Index changed content once per thread, not merely once per filename."""
    if str(uploaded_file.name).lower().endswith(DATA_SUFFIXES):
        ingest_uploaded_data(uploaded_file, thread_id)
        return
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
SILENT_NODES = GUARD_NODES | {"memory_writer", "research_planner", "researcher", "answer_cache", "summarizer"}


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


def render_steps(container: Any, steps: list[dict[str, Any]]) -> None:
    marks = {"running": "⏳", "done": "✓", "error": "⚠", "declined": "✕"}
    lines = []
    for step in steps:
        label = f"{TOOL_ICONS.get(step['name'], '🔧')} **{TOOL_LABELS.get(step['name'], step['name'])}**"
        detail = f" · `{step['detail']}`" if step.get("detail") else ""
        cached = " · _cached_" if step.get("cached") else ""
        lines.append(f"{marks.get(step.get('status'), '•')} {label}{detail}{cached}")
    container.markdown("  \n".join(lines) if lines else "")


def stream_answer(user_input: str, thread_id: str, *, resume: bool = False, command: Any = None) -> dict[str, Any]:
    """Stream the graph, showing live agent steps, and record client-observed latency."""
    started = perf_counter()
    sources: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    charts: list[dict[str, Any]] = []
    approval: dict[str, Any] = {}
    model_info = {"label": ""}
    writing = {"started": False}
    first_token: float | None = None
    answer_parts: list[str] = []
    memory_saved = False
    memory_problem = ""
    failure: dict[str, Any] = {}
    guard: dict[str, Any] = {}
    run_id = str(uuid.uuid4())  # root trace id, so feedback can be attached to this answer in LangSmith
    status = st.status("Thinking..." if resume or command is not None else "Checking message...", expanded=False)
    with status:
        steps_box = st.empty()
    answer_box = st.empty()

    def tokens() -> Iterator[str]:
        nonlocal first_token, memory_saved, memory_problem
        graph_input = command if command is not None else (
            None if resume else {"messages": [HumanMessage(content=user_input)]})
        for mode, event in backend.chatbot.stream(
            graph_input, config={**build_config(thread_id), "run_id": run_id}, stream_mode=["messages", "updates"],
        ):
            if mode == "updates":
                for node, update in event.items():
                    if node == "__interrupt__":
                        for item in update or ():
                            value = getattr(item, "value", None)
                            if isinstance(value, dict) and value.get("type") == "tool_approval":
                                approval.update(value)
                                status.update(label="Waiting for your approval", state="running")
                        continue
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
                    if node == "answer_cache":
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage) and message.content:
                                model_info["label"] = model_label(message)
                                status.update(label="Answered from cache")
                                answer_parts.append(message.content)
                                yield message.content
                        continue
                    if node == "summarizer":
                        continue
                    if node == "research_planner":
                        plan = update.get("research_plan") or {}
                        steps[:] = [{"id": f"r{i}", "name": "research", "detail": q.get("question", ""), "status": "running"}
                                    for i, q in enumerate(plan.get("questions") or [])]
                        status.update(label=f"Researching {len(steps)} questions in parallel...", expanded=True)
                        render_steps(steps_box, steps)
                        continue
                    if node == "researcher":
                        for note in update.get("research_notes") or []:
                            for step in steps:
                                if step["id"] == f"r{note.get('index')}":
                                    step["status"] = "done"
                                    step["detail"] = f"{note.get('question', '')} · {len(note.get('sources') or [])} sources"
                        render_steps(steps_box, steps)
                        continue
                    if node == "research_writer":
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage):
                                guard.update(replaced=message.content)  # adds the deterministic sources list
                                model_info["label"] = model_label(message)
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
                        if node == "chat_node" and isinstance(message, AIMessage) and not message.tool_calls:
                            model_info["label"] = model_label(message)
                        if isinstance(message, AIMessage) and message.tool_calls:
                            steps.extend(tool_step(call) for call in message.tool_calls)
                            labels = sorted({TOOL_LABELS.get(c["name"], c["name"]) for c in message.tool_calls})
                            status.update(label=" · ".join(labels) + "...", expanded=True)
                            render_steps(steps_box, steps)
                        elif isinstance(message, ToolMessage):
                            finish_step(steps, message)
                            render_steps(steps_box, steps)
                            chart = extract_chart(message)
                            if chart:
                                charts.append(chart)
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
                if node == "research_writer" and not writing["started"]:
                    writing["started"] = True
                    status.update(label="Writing the report...", expanded=False)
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
        elif approval:
            status.update(label="Waiting for your approval", state="complete", expanded=False)
        elif answer_parts:
            if any(step["name"] == "research" for step in steps):
                done = f"Research complete · {len(steps)} questions"
            else:
                done = f"Done · {len(steps)} tool call{'s' if len(steps) != 1 else ''}" if steps else "Complete"
            status.update(label=done, state="complete", expanded=False)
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
    result_extra: dict[str, Any] = {"steps": steps, "charts": charts, "model": model_info["label"],
                                    "research": any(step["name"] == "research" for step in steps)}
    if approval:
        result_extra["approval"] = approval
    elif answer_parts and not error and not guard.get("blocked"):
        result_extra.update(record_answer(thread_id, run_id, user_input, "".join(answer_parts), model_info["label"]))
    return {**result_extra, "role": "assistant", "content": "".join(answer_parts), "sources": sources,
            "timing": {"first_token": first_token, "total": total}, "error": error,
            "memory_saved": memory_saved, "memory_problem": memory_problem,
            "guard_blocked": bool(guard.get("blocked")), "redacted_input": guard.get("redacted"), **failure}


@st.cache_resource
def get_feedback_store() -> FeedbackStore:
    return FeedbackStore()


def record_answer(thread_id: str, run_id: str, question: str, answer: str, model: str) -> dict[str, Any]:
    """Link the saved answer message to its trace so a later 👍/👎 reaches the right run."""
    try:
        messages = backend.chatbot.get_state(build_config(thread_id)).values.get("messages", [])
        last = next((m for m in reversed(messages) if isinstance(m, AIMessage) and m.content), None)
        if last is None or not last.id:
            return {}
        user = st.session_state.get("auth_user") or {}
        get_feedback_store().record_turn(thread_id, last.id, run_id=run_id, user_id=str(user.get("id", "")),
                                         question=question, answer=answer, model=model)
        return {"message_id": last.id, "run_id": run_id}
    except Exception:  # noqa: BLE001 - feedback bookkeeping must never break a turn
        logger.warning("feedback_record_failed", exc_info=True)
        return {}


def on_feedback(thread_id: str, message_id: str, question: str, answer: str, model: str) -> None:
    score = st.session_state.get(f"fb_{message_id}")
    if score is None:
        return
    try:
        user = st.session_state.get("auth_user") or {}
        saved = get_feedback_store().rate(thread_id, message_id, int(score), user_id=str(user.get("id", "")),
                                          question=question, answer=answer, model=model)
        send_to_langsmith(saved.get("run_id"), int(score))
        st.toast("Thanks for the feedback" if score else "Thanks. Tell us what went wrong below (optional).")
    except Exception:  # noqa: BLE001
        logger.warning("feedback_save_failed", exc_info=True)


def render_feedback(message: dict[str, Any], question: str = "") -> None:
    message_id = message.get("message_id")
    if not message_id or not message.get("content") or message.get("error") or message.get("approval"):
        return
    thread_id = st.session_state.thread_id
    key = f"fb_{message_id}"
    if key not in st.session_state:
        try:
            existing = get_feedback_store().get(thread_id, message_id)
        except Exception:  # noqa: BLE001
            existing = None
        if existing and existing.get("score") is not None:
            st.session_state[key] = int(existing["score"])
    args = (thread_id, message_id, question, message.get("content", ""), message.get("model", ""))
    st.feedback("thumbs", key=key, on_change=on_feedback, args=args)
    if st.session_state.get(key) == 0:
        with st.form(f"fbc_{message_id}", border=False, clear_on_submit=True):
            comment = st.text_input("What went wrong? (optional)", max_chars=500, label_visibility="collapsed",
                                    placeholder="What went wrong? (optional)")
            if st.form_submit_button("Send feedback") and comment.strip():
                try:
                    saved = get_feedback_store().rate(thread_id, message_id, 0, comment=comment)
                    send_to_langsmith(saved.get("run_id"), 0, comment)
                    st.toast("Feedback sent")
                except Exception:  # noqa: BLE001
                    logger.warning("feedback_comment_failed", exc_info=True)


def render_charts(charts: list[dict[str, Any]]) -> None:
    import pandas as pd

    for chart in charts[:4]:
        if chart.get("kind") == "table":
            render_table(chart)
            continue
        history = chart.get("history") or []
        frame = pd.DataFrame(history).set_index("date")
        first, last = history[0]["close"], history[-1]["close"]
        change = (last - first) / first * 100 if first else 0
        st.html(f'<div class="rc-chart-head"><b>{_esc(chart.get("symbol", ""))}</b>'
                f'<span>{last:,.2f} {_esc(chart.get("currency") or "")}</span>'
                f'<span class="{"up" if change >= 0 else "down"}">{change:+.2f}%</span></div>')
        st.line_chart(frame, y="close", height=200, color="#0F766E" if change >= 0 else "#B42318",
                      x_label="", y_label="")


def render_table(artifact: dict[str, Any]) -> None:
    """Result of analyze_data: optional chart, the table, and the code that produced it."""
    import pandas as pd

    frame = pd.DataFrame(artifact.get("rows") or [], columns=artifact.get("columns") or [])
    spec = artifact.get("chart") or {}
    if spec and not frame.empty:
        if spec.get("title"):
            st.markdown(f"**{_esc(spec['title'])}**")
        draw = {"line": st.line_chart, "bar": st.bar_chart, "scatter": st.scatter_chart,
                "area": st.area_chart}.get(spec.get("type"), st.bar_chart)
        try:
            draw(frame, x=spec.get("x"), y=spec.get("y"), height=280)
        except Exception:  # noqa: BLE001 - a bad chart spec should not hide the table
            logger.warning("chart_render_failed")
    total = artifact.get("total_rows") or len(frame)
    with st.expander(f"Result table · {total} rows" + (f" (first {len(frame)} shown)" if total > len(frame) else ""),
                     expanded=not spec):
        st.dataframe(frame, hide_index=True, width="stretch")
    if artifact.get("code"):
        with st.expander("Code"):
            st.code(artifact["code"], language="python")


def render_approval(message: dict[str, Any], *, active: bool) -> None:
    approval = message.get("approval") or {}
    calls = approval.get("calls") or []
    with st.container(border=True, key=f"approval_{len(calls)}_{calls[0]['id'] if calls else 'x'}"):
        st.markdown("**:material/verified_user: Approval needed**")
        for call in calls:
            st.markdown(f"{TOOL_ICONS.get(call.get('name'), '🔧')} {call.get('description') or call.get('name')}")
        if not active:
            st.caption("This request is no longer pending.")
            return
        approve, decline, _ = st.columns([1, 1, 3])
        if approve.button("Approve", type="primary", icon=":material/check:", key="approve_action"):
            st.session_state.approval_decision = (st.session_state.thread_id, True)
            st.rerun()
        if decline.button("Decline", icon=":material/close:", key="decline_action"):
            st.session_state.approval_decision = (st.session_state.thread_id, False)
            st.rerun()


def render_answer_details(message: dict[str, Any], *, allow_retry: bool = False, question: str = "") -> None:
    if message.get("charts"):
        render_charts(message["charts"])
    if message.get("approval"):
        render_approval(message, active=allow_retry)
    steps = message.get("steps") or []
    if steps and not message.get("approval"):
        with st.expander(f"Agent steps · {len(steps)}", icon=":material/account_tree:"):
            render_steps(st, steps)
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
    if message.get("content") and not message.get("approval"):
        with st.expander("Copy answer"):
            st.code(message["content"], language=None, wrap_lines=True)
    if message.get("model"):
        st.caption(message["model"])
    render_feedback(message, question)
    if st.session_state.get("show_timings") and message.get("timing"):
        timing = message["timing"]
        first = timing["first_token"]
        st.caption(f"First text: {first:.2f}s | Total: {timing['total']:.2f}s" if first is not None
                   else f"Total: {timing['total']:.2f}s | No text received")


def render_composer(thread_id: str, *, disabled: bool = False) -> Any:
    """Render one PDF-enabled composer in the caller's layout context."""
    return st.chat_input(
        "Ask a question or attach a PDF, CSV or Excel file", accept_file=True,
        file_type=["pdf", "csv", "tsv", "xlsx"],
        key=f"input_{thread_id}", disabled=disabled,
    )


def doc_chip_html(doc: dict[str, Any] | None, data: dict[str, Any] | None = None) -> str:
    memory_on = st.session_state.get("memory_enabled") is True
    if doc:
        pdf = (f'<span class="rc-chip on"><span class="rc-dot"></span>{_esc(doc.get("filename", "PDF"))}'
               f' · {_esc(doc.get("documents", "?"))} pages</span>')
    elif not data:
        pdf = '<span class="rc-chip"><span class="rc-dot"></span>No file attached</span>'
    else:
        pdf = ""
    if data:
        pdf += (f'<span class="rc-chip on"><span class="rc-dot"></span>📊 {_esc(data.get("filename", "data"))}'
                f' · {_esc(data.get("rows", "?"))} rows</span>')
    memory = (f'<span class="rc-chip{" on" if memory_on else ""}"><span class="rc-dot"></span>'
              f'Memory {"on" if memory_on else "off"}</span>')
    return (f'<div class="rc-topbar"><div class="rc-brand"><div class="rc-mark">✦</div><div>{BRAND}</div></div>'
            f'<div style="display:flex;gap:.5rem;flex-wrap:wrap">{pdf}{memory}</div></div>')


def render_chat() -> None:
    """Center the empty composer and pin it below an active conversation."""
    thread_id = st.session_state.thread_id
    history = st.session_state.message_history
    had_history = bool(history)
    submission = None
    with st.container(horizontal_alignment="center"):
        with st.container(width=900):
            doc = document_info(thread_id)
            doc_status = st.empty()
            doc_status.html(doc_chip_html(doc, dataset_info(thread_id)))
            st.toggle("🔬 Deep research", key="research_mode",
                      help="Plans sub-questions, researches them in parallel on the web, reads the top pages "
                           "and writes a cited report. Slower and uses more quota.")
            welcome = st.empty()
            if not had_history:
                first_name = _esc((st.session_state.auth_user.get("name") or "there").split()[0])
                with welcome.container():
                    with st.container(height=470, border=False, vertical_alignment="center"):
                        st.html(f"""<div class="rc-hero"><h1>Hi {first_name}, what should we
                            <em>get done</em>?</h1>
                            <p>Live web, news, markets, weather and maths, plus your PDFs. Attach one with the paperclip.</p></div>""")
                        submission = render_composer(thread_id)
                        for index, column in enumerate(st.columns(2)):
                            with column:
                                for prompt in SUGGESTED_PROMPTS[index::2][:3]:
                                    if st.button(prompt, use_container_width=True):
                                        st.session_state.pending_prompt = prompt
            for index, message in enumerate(history):
                with st.chat_message(message["role"], avatar=AVATARS.get(message["role"])):
                    if message["content"]:
                        st.markdown(message["content"])
                    if message["role"] == "assistant":
                        previous = history[index - 1] if index else {}
                        render_answer_details(message, allow_retry=index == len(history) - 1,
                                              question=previous.get("content", "") if previous.get("role") == "user" else "")
            turn = st.container()
    if had_history:
        waiting = history[-1].get("error_kind") == "rate_limit" or bool(history[-1].get("approval"))
        submission = render_composer(thread_id, disabled=waiting)
    decision = st.session_state.pop("approval_decision", None)
    if decision and decision[0] == thread_id and history and history[-1].get("approval"):
        approved = decision[1]
        if not pending_approval(thread_id):
            history[-1] = {"role": "assistant", "content": "_This approval request expired. Ask again if needed._"}
            st.rerun()
        with turn:
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                answer = stream_answer("", thread_id, command=Command(resume={"approved": approved}))
                render_answer_details(answer, allow_retry=bool(answer.get("approval")))
        history[-1] = answer
        st.session_state.memory_notice = "Action approved" if approved else "Action declined"
        st.rerun()
    if st.session_state.pop("retry_response", None) == thread_id:
        snapshot = backend.chatbot.get_state(build_config(thread_id))
        if "chat_node" not in snapshot.next:
            turn.warning("This response has no pending model step to retry. Start a new conversation if needed.")
            return
        with turn:
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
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
        doc = st.session_state.ingested_docs.get(thread_id)
        doc_status.html(doc_chip_html(doc, dataset_info(thread_id)))
        is_data = str(files[0].name).lower().endswith(DATA_SUFFIXES)
        text = text or ("Give me a quick overview of this spreadsheet: what it contains, key totals and anything notable."
                        if is_data else "Please review the uploaded PDF and answer questions based on it.")
    if not text:
        turn.info("Enter a message or attach a PDF.")
        return
    user = st.session_state.auth_user
    wait = get_limiter().hit(f"chat:{user['id']}", USER_MESSAGES_PER_MINUTE, 60)
    if wait > 0:
        turn.warning(f"You're sending messages too quickly. Wait {int(wait) + 1} seconds and try again.")
        return
    if st.session_state.get("research_mode") is True:
        wait = get_limiter().hit(f"research:{user['id']}", RESEARCH_PER_10_MIN, 600)
        if wait > 0:
            turn.warning(f"Deep research is limited to {RESEARCH_PER_10_MIN} reports per 10 minutes. "
                         f"Try again in {int(wait) + 1} seconds or turn it off for a normal answer.")
            return
    welcome.empty()
    history.append({"role": "user", "content": text})
    with turn:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(text)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            answer = stream_answer(text, thread_id)
            render_answer_details(answer, allow_retry=bool(answer.get("approval")), question=text)
    if answer.get("redacted_input"):
        history[-1]["content"] = answer["redacted_input"]
        st.session_state.memory_notice = "Sensitive values in your message were redacted"
    history.append(answer)
    st.session_state.thread_titles.setdefault(thread_id, text[:40])
    if (not had_history or answer.get("memory_saved") or answer.get("memory_problem")
            or answer.get("redacted_input") or answer.get("error_kind") == "rate_limit" or answer.get("approval")):
        st.rerun()


def main() -> None:
    """Authenticate, restore user state, then render the native chat interface."""
    global backend
    inject_css()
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
    for key, default in {"chat_thread": [], "thread_titles": {}, "ingested_docs": {}, "ingested_data": {},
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