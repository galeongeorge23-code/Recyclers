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
APP_TITLE = "Irminsul"
MODELS = ["gemini-3.5-flash-lite"]  # first is preferred, the rest are fallbacks
RETRYABLE = {429, 500, 503}
NOTEBOOK_FILE = Path("notebook.json")

ERAS = [
    "Any era",
    "Ancient (before 500 CE)",
    "Medieval (500–1500)",
    "Early modern (1500–1800)",
    "Modern (1800–1945)",
    "Contemporary (1945–today)",
]
REGIONS = ["World", "Europe", "Asia", "Africa", "Americas", "Middle East", "Oceania"]
MODES = {
    "📖 Explain": "Explain the topic with context: causes, key people, and consequences.",
    "🗓️ Timeline": "Answer as a chronological timeline, one line per event, in the form **YEAR**: event. Then say why it matters.",
    "⚖️ Compare": "Compare the subjects in the question. Start with a markdown table, then summarize similarities and differences.",
    "👤 Biography": "Write a concise biography: early life, role in history, and legacy.",
}
STARTERS = [
    "What caused the French Revolution?",
    "Timeline of the Spanish Colonization in the Philippines",
    "Compare Napoleon and Alexander the Great",
    "Who was Dr Jose Rizal?",
]
BASE_SYSTEM = (
    "You are Irminsul, a history tutor. Always state dates and places when relevant. "
    "If you are unsure of a date or fact, say so rather than guessing. "
    "Where historians disagree, present the main interpretations. "
    "End every answer with 2 or 3 reputable sources the student can check, such as "
    "named books, national archives, or museum collections."
)

st.set_page_config(page_title=APP_TITLE, page_icon="🏛️", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;700&family=Lora:wght@400;600&display=swap');
:root {
  --bark: #3b2415; --walnut: #5c3a21; --latte: #a0724a;
  --parchment: #f4e9d8; --cream: #fbf5ea; --gold: #c9a25b;
}
.stApp {
  background:
    radial-gradient(circle at 12% 8%, rgba(201,162,91,.16), transparent 40%),
    radial-gradient(circle at 88% 92%, rgba(0,0,0,.35), transparent 45%),
    linear-gradient(160deg, #5c3a21 0%, #3b2415 100%);
  color: var(--parchment);
  font-family: 'Lora', Georgia, serif;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 860px; padding-top: 2rem; }
h1, h2, h3 { font-family: 'Cormorant Garamond', Georgia, serif !important; color: var(--gold) !important; }
p, li, label, .stCaption, [data-testid="stMarkdownContainer"] { color: var(--parchment); }
.hero { text-align: center; padding: .5rem 0 1.2rem; border-bottom: 1px solid rgba(201,162,91,.3); margin-bottom: 1.2rem; }
.hero h1 { font-size: 3rem; margin-bottom: 0; }
.hero p { color: #d9c6a5; font-style: italic; margin-top: .3rem; }
[data-testid="stChatMessage"] {
  background: rgba(251,245,234,.06);
  border: 1px solid rgba(201,162,91,.22);
  border-radius: 14px;
}
[data-testid="stChatInput"] { background: var(--cream); border-radius: 14px; }
[data-testid="stChatInput"] textarea { color: var(--bark) !important; }
.stButton > button {
  background: var(--latte); color: var(--cream); border: none; border-radius: 10px;
  font-family: 'Lora', serif;
}
.stButton > button:hover { background: var(--gold); color: var(--bark); border: none; }
.stButton > button:focus { box-shadow: none; }
[data-baseweb="select"] > div, [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
  background: var(--cream) !important; color: var(--bark) !important;
}
[data-testid="stExpander"] {
  background: rgba(251,245,234,.05); border-radius: 12px;
  border: 1px solid rgba(201,162,91,.25);
}
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(201,162,91,.3); }
.stTabs [data-baseweb="tab"] { color: #d9c6a5; font-family: 'Lora', serif; }
.stTabs [aria-selected="true"] { color: var(--gold) !important; }
[data-testid="stForm"] { background: rgba(251,245,234,.05); border-radius: 14px; border: 1px solid rgba(201,162,91,.25); }
.tag {
  display: inline-block; padding: 2px 10px; border-radius: 999px; margin-right: 6px;
  background: rgba(201,162,91,.2); color: var(--gold); font-size: .8rem;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f'<div class="hero"><h1>🏛️ {APP_TITLE}</h1>'
    '<p>Ask about the past, trace timelines, build a notebook, and test yourself.</p></div>',
    unsafe_allow_html=True,
)


# ---------- storage ----------
def load_notebook():
    if NOTEBOOK_FILE.exists():
        return json.loads(NOTEBOOK_FILE.read_text(encoding="utf-8"))
    return []


def save_notebook(entries):
    NOTEBOOK_FILE.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def notebook_markdown(entries):
    parts = ["# Chronicle Notebook"]
    for e in entries:
        parts.append(
            f"## {e['question']}\n*{e['era']} · {e['region']} · {e['mode']} · saved {e['saved']}*\n\n{e['answer']}"
        )
    return "\n\n---\n\n".join(parts)


# ---------- API ----------
@st.cache_resource
def get_client(api_key):
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))


def secret_key():
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def stream_reply(client, contents, config, meta, retries=3):
    """Yield text as it arrives. Retries only happen before any text is shown,
    so an answer never restarts midway through."""
    for model in MODELS:
        for attempt in range(retries):
            got_text = False
            try:
                for chunk in client.models.generate_content_stream(
                    model=model, contents=contents, config=config
                ):
                    if chunk.candidates and chunk.candidates[0].finish_reason:
                        meta["finish"] = chunk.candidates[0].finish_reason.name
                    if chunk.text:
                        got_text = True
                        meta["model"] = model
                        yield chunk.text
                return
            except errors.APIError as e:
                if got_text:
                    raise
                if e.code not in RETRYABLE:
                    break  # bad key or unknown model: try the next model
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
    raise RuntimeError("Gemini is unavailable right now. Please try again shortly.")


def generate_once(client, contents, config, retries=3):
    last = None
    for model in MODELS:
        for attempt in range(retries):
            try:
                return client.models.generate_content(model=model, contents=contents, config=config)
            except errors.APIError as e:
                last = e
                if e.code not in RETRYABLE:
                    break
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Request failed: {last}")


# ---------- API key (top of page, not a sidebar) ----------
with st.expander("🔑 Gemini API key"):
    typed_key = st.text_input(
        "Paste your key", type="password",
        help="Leave empty to use GEMINI_API_KEY from secrets or environment.",
    )
api_key = typed_key or secret_key() or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.info("Add your Gemini API key above to start.")
    st.stop()
client = get_client(api_key)

# ---------- focus filters ----------
c1, c2 = st.columns(2)
era = c1.selectbox("Era", ERAS)
region = c2.selectbox("Region", REGIONS)

focus_parts = []
if era != ERAS[0]:
    focus_parts.append(f"the era {era}")
if region != "World":
    focus_parts.append(f"the region {region}")
focus = f"Focus on {' and '.join(focus_parts)}." if focus_parts else ""

st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)

tab_ask, tab_quiz, tab_notes = st.tabs(["🏛️ Ask", "📝 Quiz", "📓 Notebook"])

# ---------- ASK TAB ----------
with tab_ask:
    mode = st.radio("Answer style", list(MODES), horizontal=True)

    clicked_starter = None
    if not st.session_state.messages:
        st.caption("Try a starter, or type your own question below.")
        for col, starter in zip(st.columns(len(STARTERS)), STARTERS):
            if col.button(starter, use_container_width=True, key=f"starter_{starter}"):
                clicked_starter = starter

    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if st.button("💾 Save to notebook", key=f"save_{i}"):
                    question = st.session_state.messages[i - 1]["content"]
                    entries = load_notebook()
                    entries.insert(0, {
                        "id": uuid.uuid4().hex,
                        "question": question,
                        "answer": m["content"],
                        "era": era,
                        "region": region,
                        "mode": mode,
                        "saved": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    })
                    save_notebook(entries)
                    st.toast("Saved to your notebook")

    with st.expander("🖼️ Analyze a source (photo, map, document page)"):
        st.caption("Upload a source and ask about it. The image is only sent with your next question.")
        image_file = st.file_uploader(
            "Upload", type=["png", "jpg", "jpeg", "webp"],
            key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed",
        )

    typed_prompt = st.chat_input("Ask about any period, event, or person...")
    prompt = typed_prompt or clicked_starter

    if prompt:
        image_bytes = image_file.getvalue() if image_file else None
        image_mime = image_file.type if image_file else None

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            if image_bytes:
                st.image(image_bytes, width=300)

        history = st.session_state.messages[-20:]
        while history and history[0]["role"] != "user":
            history = history[1:]
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in history
        ]
        if image_bytes:
            contents[-1].parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
            contents[-1].parts.append(types.Part(text=(
                "This is a historical source. Describe what it shows, then assess its date, origin, "
                "purpose, and reliability."
            )))

        system = " ".join(filter(None, [BASE_SYSTEM, focus, f"Answer style: {MODES[mode]}"]))
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.5,  # lower than chat defaults: history answers should be steady
            max_output_tokens=1500,
        )

        ok = False
        meta = {}
        with st.chat_message("assistant"):
            try:
                reply = st.write_stream(stream_reply(client, contents, config, meta))
                ok = True
            except Exception as e:
                st.error(f"Couldn't get a reply: {e}. Your question wasn't saved, so please send it again.")

            if ok:
                if not reply:
                    reply = "The model returned no text. It may have been blocked by a safety filter."
                    st.markdown(reply)
                if meta.get("finish") == "MAX_TOKENS":
                    st.caption("⚠️ The reply was cut off by the length limit. Ask a follow-up to continue.")

        if ok:
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            st.session_state.messages.pop()
        if image_bytes:
            st.session_state.uploader_key += 1
        st.rerun()

    if st.session_state.messages:
        if st.button("🧹 Start a new conversation"):
            st.session_state.messages = []
            st.rerun()

# ---------- QUIZ TAB ----------
with tab_quiz:
    st.markdown("Test yourself on a topic. Questions follow the era and region you chose above.")
    quiz_topic = st.text_input("Quiz topic", placeholder="e.g. The Cold War, The Meiji Restoration")
    if st.button("Generate quiz") and quiz_topic.strip():
        quiz_config = types.GenerateContentConfig(
            system_instruction=BASE_SYSTEM,
            temperature=0.8,
            response_mime_type="application/json",
        )
        quiz_prompt = (
            f"Create 5 multiple-choice quiz questions about: {quiz_topic}. {focus} "
            "Return a JSON list. Each item has: question (string), options (4 strings), "
            "answer_index (integer 0-3), explanation (one or two sentences)."
        )
        with st.spinner("Writing questions..."):
            try:
                resp = generate_once(client, [quiz_prompt], quiz_config)
                st.session_state.quiz = {"topic": quiz_topic, "questions": json.loads(resp.text)}
            except Exception as e:
                st.session_state.pop("quiz", None)
                st.error(f"Couldn't build the quiz: {e}")

    quiz = st.session_state.get("quiz")
    if quiz:
        st.subheader(f"Quiz: {quiz['topic']}")
        with st.form("quiz_form"):
            picks = [
                st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"quiz_{i}")
                for i, q in enumerate(quiz["questions"])
            ]
            submitted = st.form_submit_button("Check answers")
        if submitted:
            score = 0
            for i, (q, pick) in enumerate(zip(quiz["questions"], picks)):
                correct = q["options"][q["answer_index"]]
                if pick == correct:
                    score += 1
                    st.success(f"{i + 1}. Correct. {q['explanation']}")
                else:
                    st.error(f"{i + 1}. The answer is {correct}. {q['explanation']}")
            st.markdown(f"### Score: {score} / {len(quiz['questions'])}")

# ---------- NOTEBOOK TAB ----------
with tab_notes:
    entries = load_notebook()
    if not entries:
        st.markdown("Your notebook is empty. Save useful answers from the Ask tab and they'll appear here.")
    else:
        search = st.text_input("Search your notebook", placeholder="Filter by keyword")
        st.download_button(
            "⬇️ Export notebook (.md)", notebook_markdown(entries),
            file_name="chronicle_notebook.md", mime="text/markdown",
        )
        shown = [e for e in entries if search.lower() in (e["question"] + e["answer"]).lower()]
        st.caption(f"{len(shown)} of {len(entries)} entries")
        for e in shown:
            with st.expander(f"{e['saved']} · {e['question'][:70]}"):
                st.markdown(
                    f'<span class="tag">{e["era"]}</span><span class="tag">{e["region"]}</span>'
                    f'<span class="tag">{e["mode"]}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(e["answer"])
                if st.button("🗑️ Delete", key=f"del_{e['id']}"):
                    save_notebook([x for x in entries if x["id"] != e["id"]])
                    st.rerun()
