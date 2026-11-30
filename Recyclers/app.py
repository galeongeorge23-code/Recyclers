import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import errors, types

# ---------- config ----------
APP_TITLE = "Gemini Chat"
CHAT_DIR = Path("chats")
MODELS = ["gemini-3.5-flash-lite"]  # first is preferred, the rest are fallbacks
RETRYABLE_CODES = {429, 500, 503}
DEFAULT_SYSTEM = "You are a helpful and friendly assistant."

st.set_page_config(page_title=APP_TITLE, page_icon="🤖", layout="centered")
CHAT_DIR.mkdir(exist_ok=True)


# ---------- storage ----------
def load_chats():
    chats = [json.loads(p.read_text(encoding="utf-8")) for p in CHAT_DIR.glob("*.json")]
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def save_chat(chat):
    chat["updated"] = datetime.now().isoformat(timespec="seconds")
    path = CHAT_DIR / f"{chat['id']}.json"
    path.write_text(json.dumps(chat, ensure_ascii=False, indent=2), encoding="utf-8")


def make_chat():
    now = datetime.now().isoformat(timespec="seconds")
    return {"id": uuid.uuid4().hex, "title": "New chat", "created": now,
            "updated": now, "messages": []}


def current_chat():
    chats = load_chats()
    if not chats:
        chat = make_chat()
        save_chat(chat)
        chats = [chat]
    chat_map = {c["id"]: c for c in chats}
    if st.session_state.get("chat_id") not in chat_map:
        st.session_state.chat_id = chats[0]["id"]
    return chat_map[st.session_state.chat_id]


def to_markdown(chat):
    parts = [f"# {chat['title']}"]
    for m in chat["messages"]:
        who = "You" if m["role"] == "user" else "Assistant"
        parts.append(f"**{who}:**\n\n{m['content']}")
    return "\n\n".join(parts)


# ---------- API ----------
@st.cache_resource
def get_client(api_key):
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))


def secret_key():
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def stream_reply(client, models, contents, config, meta, retries=3):
    """Yield text chunks. Retries only happen before the first chunk arrives,
    so the user never sees a half-finished answer restart."""
    last_error = None
    for model in models:
        for attempt in range(retries):
            got_text = False
            try:
                stream = client.models.generate_content_stream(
                    model=model, contents=contents, config=config
                )
                for chunk in stream:
                    if chunk.candidates:
                        reason = chunk.candidates[0].finish_reason
                        meta["finish"] = getattr(reason, "name", None)
                    if chunk.text:
                        got_text = True
                        yield chunk.text
                meta["model"] = model
                return
            except Exception as e:
                last_error = e
                if got_text:
                    raise  # partial answer already shown, don't restart it
                if isinstance(e, errors.APIError) and e.code not in RETRYABLE_CODES:
                    break  # e.g. bad key or unknown model: try the next model
                if attempt < retries - 1:
                    st.toast(f"Retrying {model} ({attempt + 2}/{retries})...")
                    time.sleep(2 ** attempt)
    raise RuntimeError(f"All models failed. Last error: {last_error}")


# ---------- session ----------
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

chat = current_chat()

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    typed_key = st.text_input(
        "Gemini API key", type="password",
        help="Leave empty to use GEMINI_API_KEY from secrets or environment.",
    )
    model = st.selectbox("Model", MODELS)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.number_input("Max reply tokens", 64, 8192, 1024, step=64)
    context_n = st.slider("Messages sent as context", 2, 50, 20, 2)
    system_prompt = st.text_area("System prompt", DEFAULT_SYSTEM, height=120)

    st.divider()
    st.header("💬 Chats")
    if st.button("➕ New chat", use_container_width=True):
        new = make_chat()
        save_chat(new)
        st.session_state.chat_id = new["id"]
        st.rerun()

    for c in load_chats()[:20]:
        is_current = c["id"] == chat["id"]
        if st.button(
            c["title"][:32], key=f"open_{c['id']}", use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            st.session_state.chat_id = c["id"]
            st.rerun()

    st.divider()
    chars = sum(len(m["content"]) for m in chat["messages"])
    st.caption(f"{len(chat['messages'])} messages · ~{chars // 4} tokens (estimate)")
    st.download_button(
        "⬇️ Download chat (.md)", to_markdown(chat),
        file_name=f"{chat['title']}.md", mime="text/markdown",
        use_container_width=True,
    )
    if st.button("🧹 Clear this chat", use_container_width=True):
        chat["messages"] = []
        chat["title"] = "New chat"
        save_chat(chat)
        st.rerun()
    if st.button("🗑️ Delete this chat", use_container_width=True):
        (CHAT_DIR / f"{chat['id']}.json").unlink(missing_ok=True)
        st.session_state.pop("chat_id", None)
        st.rerun()

# ---------- API key gate ----------
api_key = typed_key or secret_key() or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.info("Add your Gemini API key in the sidebar to start chatting.")
    st.stop()
client = get_client(api_key)

# ---------- chat ----------
st.title(APP_TITLE)
st.caption(f"Model: {model}")

for m in chat["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("has_image"):
            st.caption("📎 Image attached")

image = st.file_uploader(
    "Attach an image (optional, applies to your next message)",
    type=["png", "jpg", "jpeg", "webp"],
    key=f"upload_{st.session_state.upload_key}",
)
prompt = st.chat_input("Ask me anything...")

if prompt:
    image_bytes = image.getvalue() if image else None
    image_mime = image.type if image else None

    if chat["title"] == "New chat":
        chat["title"] = prompt[:40]
    chat["messages"].append({"role": "user", "content": prompt, "has_image": bool(image)})
    save_chat(chat)
    st.session_state.upload_key += 1

    with st.chat_message("user"):
        st.markdown(prompt)
        if image_bytes:
            st.image(image_bytes, width=300)

    # Build context: last N messages, starting on a user turn.
    history = chat["messages"][-context_n:]
    while history and history[0]["role"] != "user":
        history = history[1:]
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]
    if image_bytes:  # image goes only with the current message, not stored in history
        contents[-1].parts.append(
            types.Part.from_bytes(data=image_bytes, mime_type=image_mime)
        )

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=int(max_tokens),
    )

    with st.chat_message("assistant"):
        meta = {}
        try:
            reply = st.write_stream(stream_reply(client, MODELS, contents, config, meta))
        except Exception as e:
            chat["messages"].pop()  # drop the unanswered question so history stays valid
            save_chat(chat)
            st.error(f"Couldn't get a reply: {e}. Your message wasn't saved, so please send it again.")
            st.stop()

        if not reply:
            reply = "(The model returned no text. It may have been blocked by a safety filter.)"
            st.markdown(reply)
        if meta.get("finish") == "MAX_TOKENS":
            st.caption("⚠️ Reply hit the token limit and was cut off. Raise Max reply tokens in settings.")

    chat["messages"].append({"role": "assistant", "content": reply, "model": meta.get("model")})
    save_chat(chat)
