"""Streamlit user interface for the UniAssist university chatbot."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from html import escape
from uuid import uuid4

import streamlit as st

from src.chatbot import UniAssistChatbot

st.set_page_config(
    page_title="UniAssist | Northbridge University",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root {
        --navy: #0f294a;
        --blue: #1e3a8a;
        --ink: #0f172a;
        --muted: #64748b;
        --line: #e2e8f0;
        --surface: #f8fafc;
        --green: #16a34a;
    }

    html, body {
        background: #ffffff !important;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                     BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--ink);
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #ffffff;
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        border-bottom: 1px solid #f1f5f9;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding: 1.25rem 1rem 1rem;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.55rem;
    }
    .main .block-container {
        max-width: 1120px;
        padding: 1.1rem 2.2rem 2.5rem;
    }
    h1, h2, h3, p, label {
        color: var(--ink);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin: 0.1rem 0 1.1rem;
    }
    .brand-mark, .assistant-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        background: var(--navy);
        border-radius: 10px;
        flex: 0 0 auto;
    }
    .brand-mark {
        width: 38px;
        height: 38px;
        font-size: 1.15rem;
    }
    .brand-name {
        color: var(--navy);
        font-size: 1.05rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .brand-subtitle {
        display: block;
        color: var(--muted);
        font-size: 0.57rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        margin-top: 0.22rem;
    }
    .section-label {
        color: #94a3b8;
        font-size: 0.64rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        margin: 1.15rem 0 0.35rem;
        text-transform: uppercase;
    }
    .workspace-list {
        display: grid;
        gap: 0.2rem;
    }
    .workspace-item {
        align-items: center;
        border-radius: 8px;
        color: #475569;
        display: flex;
        font-size: 0.81rem;
        gap: 0.65rem;
        padding: 0.48rem 0.55rem;
    }
    .workspace-item.active {
        background: #eff6ff;
        color: var(--navy);
        font-weight: 650;
    }
    .workspace-icon {
        color: #64748b;
        font-size: 0.9rem;
        text-align: center;
        width: 1rem;
    }
    .workspace-item.active .workspace-icon {
        color: var(--blue);
    }
    .sidebar-note {
        color: #94a3b8;
        font-size: 0.67rem;
        line-height: 1.4;
        margin: -0.1rem 0 0.25rem;
    }
    .history-empty {
        background: var(--surface);
        border: 1px solid #eef2f7;
        border-radius: 9px;
        color: var(--muted);
        font-size: 0.73rem;
        line-height: 1.45;
        padding: 0.7rem;
    }
    [data-testid="stSidebar"] .stButton > button {
        border-radius: 8px;
        font-size: 0.76rem;
        min-height: 2.25rem;
        text-align: left;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--navy) !important;
        border: 1px solid var(--navy) !important;
        color: #ffffff !important;
        font-weight: 650;
        min-height: 2.55rem;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
        background: #ffffff;
        border: 1px solid transparent;
        color: #475569;
    }
    [data-testid="stSidebar"] .stButton > button:not([kind="primary"]) p {
        color: #475569 !important;
    }
    [data-testid="stSidebar"] .stButton > button:not([kind="primary"]):hover {
        background: var(--surface);
        border-color: var(--line);
        color: var(--navy);
    }
    .guidance-card {
        background: #f1f6fc;
        border: 1px solid #e3edf8;
        border-radius: 11px;
        margin-top: 1.4rem;
        padding: 0.85rem;
    }
    .guidance-title {
        color: var(--navy);
        font-size: 0.74rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .guidance-copy {
        color: var(--muted);
        font-size: 0.68rem;
        line-height: 1.5;
    }
    .sidebar-footer {
        border-top: 1px solid #eef2f7;
        color: #94a3b8;
        font-size: 0.66rem;
        margin-top: 0.9rem;
        padding-top: 0.75rem;
    }

    .chat-header {
        align-items: center;
        border-bottom: 1px solid var(--line);
        display: flex;
        justify-content: space-between;
        margin: 0 0 1.4rem;
        padding: 0.2rem 0 1rem;
    }
    .chat-header-title {
        color: var(--navy);
        font-size: 1.08rem;
        font-weight: 720;
        letter-spacing: -0.025em;
        line-height: 1.25;
    }
    .online-line {
        align-items: center;
        color: var(--muted);
        display: flex;
        font-size: 0.72rem;
        gap: 0.38rem;
        margin-top: 0.25rem;
    }
    .online-dot {
        background: var(--green);
        border-radius: 50%;
        height: 7px;
        width: 7px;
    }
    .helpdesk-badge {
        background: #f1f5f9;
        border: 1px solid var(--line);
        border-radius: 999px;
        color: #475569;
        font-size: 0.61rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        padding: 0.42rem 0.7rem;
        white-space: nowrap;
    }
    .landing {
        margin: 2.15rem auto 1.1rem;
        max-width: 760px;
        text-align: center;
    }
    .landing-icon {
        align-items: center;
        background: #eff6ff;
        border: 1px solid #e2ecfa;
        border-radius: 15px;
        color: var(--blue);
        display: inline-flex;
        font-size: 1.25rem;
        height: 48px;
        justify-content: center;
        margin-bottom: 0.8rem;
        width: 48px;
    }
    .landing h1 {
        color: var(--navy);
        font-size: clamp(1.7rem, 3vw, 2.25rem);
        font-weight: 760;
        letter-spacing: -0.045em;
        margin: 0 0 0.45rem;
    }
    .landing p {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.55;
        margin: 0 auto;
        max-width: 560px;
    }
    .suggestions-heading {
        color: #64748b;
        font-size: 0.72rem;
        margin: 1.25rem 0 0.4rem;
    }
    .suggestion-card {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 11px;
        min-height: 3.6rem;
        padding: 0.65rem 0.8rem;
        text-align: left;
    }
    .suggestion-card:hover {
        background: #fbfdff;
        border-color: #bfd0e3;
    }
    .suggestion-title {
        color: var(--navy);
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.18rem;
    }
    .suggestion-question {
        color: #475569;
        font-size: 0.77rem;
        line-height: 1.35;
    }
    .stButton > button {
        border-radius: 11px;
    }
    .stButton > button[kind="primary"] {
        background: var(--navy) !important;
        border-color: var(--navy) !important;
        color: #ffffff !important;
    }
    .stButton > button[kind="primary"] p,
    [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }
    [class*="st-key-suggestion_card_"] .stButton > button {
        background: #ffffff;
        border: 1px solid var(--line);
        color: var(--ink);
        min-height: 3.6rem;
        text-align: left;
        white-space: normal;
    }
    [class*="st-key-suggestion_card_"] .stButton > button:hover {
        background: #fbfdff;
        border-color: #bfd0e3;
        color: var(--navy);
    }
    .suggestion-categories {
        color: #94a3b8;
        font-size: 0.66rem;
        margin: 0.75rem 0 1rem;
        text-align: center;
    }

    .today-divider {
        color: #94a3b8;
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        margin: 0.25rem 0 1rem;
        text-align: center;
    }
    [class*="st-key-assistant_message_"] {
        background: var(--surface);
        border: 1px solid #edf1f5;
        border-radius: 12px;
        margin: 0 0 0.95rem;
        padding: 0.75rem 0.9rem 0.55rem;
    }
    .assistant-meta {
        align-items: center;
        color: #334155;
        display: flex;
        font-size: 0.72rem;
        gap: 0.4rem;
        margin-bottom: 0.45rem;
    }
    .assistant-mark {
        border-radius: 7px;
        font-size: 0.78rem;
        height: 25px;
        width: 25px;
    }
    .message-time {
        color: #94a3b8;
        font-size: 0.65rem;
        font-weight: 400;
        margin-left: 0.1rem;
    }
    .assistant-disclaimer {
        border-top: 1px solid #e9eef4;
        color: #94a3b8;
        font-size: 0.62rem;
        line-height: 1.4;
        margin-top: 0.55rem;
        padding-top: 0.45rem;
    }
    .user-meta {
        color: var(--muted);
        font-size: 0.66rem;
        margin: 0.15rem 0 0.3rem;
        text-align: right;
    }
    [class*="st-key-user_bubble_"] {
        background: var(--navy);
        border: 1px solid var(--navy);
        border-radius: 12px 12px 3px 12px;
        color: #ffffff;
        margin: 0 0 0.95rem auto;
        max-width: 100%;
        padding: 0.62rem 0.85rem;
        width: fit-content;
    }
    [class*="st-key-user_bubble_"] p {
        color: #ffffff;
        font-size: 0.84rem;
        line-height: 1.45;
        margin: 0;
    }
    [class*="st-key-assistant_message_"] p {
        color: #334155;
        font-size: 0.84rem;
        line-height: 1.55;
    }
    [class*="st-key-assistant_message_"] ol,
    [class*="st-key-assistant_message_"] ul {
        color: #334155;
        font-size: 0.83rem;
        line-height: 1.55;
        margin-bottom: 0.4rem;
        padding-left: 1.35rem;
    }
    .st-key-chat_composer {
        background: #ffffff;
        border: 1px solid #dce5ef;
        border-radius: 13px;
        box-shadow: 0 4px 18px rgba(15, 41, 74, 0.04);
        margin-top: 1rem;
        padding: 0.35rem 0.4rem 0.35rem 0.9rem;
    }
    .st-key-chat_composer [data-testid="stTextInput"] input {
        background: #ffffff !important;
        border: 0;
        color: var(--ink) !important;
        font-size: 0.82rem;
        min-height: 2.3rem;
        padding-left: 0;
    }
    .st-key-chat_composer [data-baseweb="input"],
    .st-key-chat_composer [data-baseweb="base-input"] {
        background: #ffffff !important;
        border: 0 !important;
    }
    .st-key-chat_composer [data-testid="stTextInput"] input:focus {
        box-shadow: none;
    }
    .st-key-chat_composer [data-testid="stForm"] {
        border: 0;
        padding: 0;
    }
    .st-key-chat_composer [data-testid="stFormSubmitButton"] button {
        background: var(--navy);
        border: 1px solid var(--navy);
        border-radius: 8px;
        color: #ffffff;
        font-size: 0.76rem;
        font-weight: 650;
        min-height: 2.35rem;
    }
    .st-key-chat_composer [data-testid="stFormSubmitButton"] button:hover {
        background: var(--blue);
        border-color: var(--blue);
        color: #ffffff;
    }
    .input-disclaimer {
        color: #94a3b8;
        font-size: 0.61rem;
        margin: 0.4rem 0 0;
        text-align: center;
    }
    .empty-chat-note {
        color: var(--muted);
        font-size: 0.72rem;
        margin: 0.5rem 0 0.9rem;
        text-align: center;
    }
    @media (max-width: 720px) {
        [data-testid="stSidebar"] > div:first-child {
            padding: 1rem 0.8rem;
        }
        .main .block-container {
            padding: 0.85rem 1rem 1.5rem;
        }
        .landing {
            margin-top: 1.35rem;
        }
        .helpdesk-badge {
            font-size: 0.54rem;
            padding: 0.35rem 0.5rem;
        }
    }
    @media (min-width: 769px) {
        section[data-testid="stSidebar"] {
            max-width: 260px !important;
            min-width: 260px !important;
            width: 260px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_chatbot() -> UniAssistChatbot:
    return UniAssistChatbot()


def current_time_label() -> str:
    """Return a short local timestamp for a message."""
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def persist_current_chat() -> None:
    """Save the current conversation in this browser session's history."""
    messages = st.session_state.messages
    first_question = next(
        (message["content"] for message in messages if message["role"] == "user"),
        None,
    )
    if not first_question:
        return

    title = first_question.replace("\n", " ").strip()
    if len(title) > 30:
        title = f"{title[:27].rstrip()}…"
    saved_chat = {
        "id": st.session_state.active_chat_id,
        "title": title,
        "messages": deepcopy(messages),
    }
    history = [
        chat
        for chat in st.session_state.chat_history
        if chat["id"] != saved_chat["id"]
    ]
    st.session_state.chat_history = [saved_chat, *history[:7]]


def start_new_chat() -> None:
    """Clear the current conversation while preserving it in chat history."""
    persist_current_chat()
    st.session_state.active_chat_id = uuid4().hex
    st.session_state.messages = []


def open_saved_chat(chat_id: str) -> None:
    """Switch to a previously saved conversation."""
    persist_current_chat()
    selected_chat = next(
        chat for chat in st.session_state.chat_history if chat["id"] == chat_id
    )
    st.session_state.active_chat_id = selected_chat["id"]
    st.session_state.messages = deepcopy(selected_chat["messages"])


def submit_question(question: str) -> None:
    """Add the student's message and chatbot reply to the active conversation."""
    timestamp = current_time_label()
    st.session_state.messages.append(
        {"role": "user", "content": question, "time": timestamp}
    )
    answer = st.session_state.chatbot.get_response(question)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "time": current_time_label()}
    )
    persist_current_chat()


def render_message(message: dict[str, str], index: int) -> None:
    """Render a chat bubble with a role-specific label and timestamp."""
    timestamp = escape(message.get("time", ""))
    if message["role"] == "user":
        _, right = st.columns([1.1, 4.9])
        with right:
            st.markdown(
                f'<div class="user-meta">You <span class="message-time">{timestamp}</span></div>',
                unsafe_allow_html=True,
            )
            with st.container(key=f"user_bubble_{index}"):
                st.markdown(message["content"])
        return

    with st.container(key=f"assistant_message_{index}"):
        st.markdown(
            (
                '<div class="assistant-meta"><span class="assistant-mark">🎓</span>'
                f'<strong>UniAssist</strong><span class="message-time">{timestamp}</span></div>'
            ),
            unsafe_allow_html=True,
        )
        st.markdown(message["content"])
        st.markdown(
            '<div class="assistant-disclaimer">Information is general guidance. '
            "Confirm important details with your university office.</div>",
            unsafe_allow_html=True,
        )


try:
    chatbot = load_chatbot()
except (FileNotFoundError, RuntimeError) as error:
    st.error(str(error))
    st.stop()

st.session_state.chatbot = chatbot
if "messages" not in st.session_state:
    st.session_state.messages = []
elif not any(
    message.get("role") == "user" for message in st.session_state.messages
):
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = uuid4().hex
persist_current_chat()

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-mark">🎓</span>
            <span class="brand-name">UniAssist
                <span class="brand-subtitle">NORTHBRIDGE UNIVERSITY</span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "＋  New Chat",
        key="new_chat",
        type="primary",
        use_container_width=True,
    ):
        start_new_chat()
        st.rerun()

    st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="workspace-list" aria-label="University service directory">
            <div class="workspace-item active"><span class="workspace-icon">⌂</span>Home</div>
            <div class="workspace-item"><span class="workspace-icon">▤</span>University Information</div>
            <div class="workspace-item"><span class="workspace-icon">▦</span>Academic Services</div>
            <div class="workspace-item"><span class="workspace-icon">♡</span>Help &amp; Support</div>
        </div>
        <div class="sidebar-note">University service directory</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Chat History</div>', unsafe_allow_html=True)
    if st.session_state.chat_history:
        for chat in st.session_state.chat_history:
            if chat["id"] == st.session_state.active_chat_id:
                st.markdown(
                    f'<div class="workspace-item active">◌&nbsp;&nbsp;{escape(chat["title"])}</div>',
                    unsafe_allow_html=True,
                )
            elif st.button(
                chat["title"],
                key=f"history_{chat['id']}",
                use_container_width=True,
            ):
                open_saved_chat(chat["id"])
                st.rerun()
    else:
        st.markdown(
            '<div class="history-empty">Your recent conversations will appear here.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="guidance-card">
            <div class="guidance-title">A little guidance goes a long way</div>
            <div class="guidance-copy">Ask about courses, campus services, or student support.
            For personal matters, contact the relevant university office.</div>
        </div>
        <div class="sidebar-footer">◉ &nbsp; No sign-in required</div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="chat-header">
        <div>
            <div class="chat-header-title">University Assistant</div>
            <div class="online-line"><span class="online-dot"></span>Online · Here to help</div>
        </div>
        <div class="helpdesk-badge">STUDENT HELPDESK</div>
    </div>
    """,
    unsafe_allow_html=True,
)

has_conversation = any(
    message["role"] == "user" for message in st.session_state.messages
)
if not has_conversation:
    st.markdown(
        """
        <div class="landing">
            <div class="landing-icon">✧</div>
            <h1>Your university, simplified.</h1>
            <p>Hi, I'm UniAssist, your university assistant.<br>
            From your first application to your final exam, I'm here to help.</p>
        </div>
        <div class="suggestions-heading">Not sure where to start? Try asking</div>
        """,
        unsafe_allow_html=True,
    )

    suggestions = [
        ("Admissions", "How do I apply for admission?"),
        ("Courses & registration", "When does course registration open?"),
        ("Fees & scholarships", "Are scholarships available?"),
        ("Campus services", "Where is the campus health clinic?"),
    ]
    suggestion_columns = st.columns(2)
    for index, (category, question) in enumerate(suggestions):
        with suggestion_columns[index % 2]:
            with st.container(key=f"suggestion_card_{index}"):
                if st.button(
                    f"{category}  ·  {question}  →",
                    key=f"suggestion_{index}",
                    use_container_width=True,
                ):
                    submit_question(question)
                    st.rerun()
    st.markdown(
        '<div class="suggestion-categories">Admissions&nbsp;&nbsp; · &nbsp;&nbsp;'
        "Courses&nbsp;&nbsp; · &nbsp;&nbsp;Registration&nbsp;&nbsp; · &nbsp;&nbsp;"
        "Exams&nbsp;&nbsp; · &nbsp;&nbsp;Fees&nbsp;&nbsp; · &nbsp;&nbsp;Campus services</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown('<div class="today-divider">TODAY</div>', unsafe_allow_html=True)
    for message_index, message in enumerate(st.session_state.messages):
        render_message(message, message_index)

with st.container(key="chat_composer"):
    with st.form("chat_composer_form", clear_on_submit=True):
        input_column, send_column = st.columns([8, 1.15], vertical_alignment="center")
        with input_column:
            question = st.text_input(
                "Your message",
                key="message_input",
                placeholder="Ask about admissions, courses, fees, and more...",
                label_visibility="collapsed",
            )
        with send_column:
            submitted = st.form_submit_button(
                "Send  ➤",
                type="primary",
                use_container_width=True,
            )
        if submitted:
            if question.strip():
                submit_question(question.strip())
                st.rerun()
st.markdown(
    '<div class="input-disclaimer">UniAssist can make mistakes. '
    "Confirm important details with your university office.</div>",
    unsafe_allow_html=True,
)
