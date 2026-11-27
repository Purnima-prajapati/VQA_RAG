import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai

from rag import KnowledgeBase, answer

load_dotenv()
st.set_page_config(page_title="Visual Question Answering", page_icon="🖼️", layout="centered")

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 760px; }
      .hero {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        border-radius: 18px; padding: 30px 32px; margin-bottom: 26px; color: #fff;
        box-shadow: 0 10px 30px rgba(79, 70, 229, .25);
      }
      .hero h1 { margin: 0; font-size: 2rem; color: #fff; }
      .hero p  { margin: 8px 0 0; font-size: 1.02rem; opacity: .92; }
      [data-testid="stFileUploaderDropzone"] {
        background: #fff; border: 2px dashed #C7CBE8; border-radius: 14px;
      }
      [data-testid="stFileUploaderDropzone"]:hover { border-color: #4F46E5; }
      .stTextInput input { background: #fff; border-radius: 10px; }
      .stButton > button {
        border-radius: 10px; padding: .55rem 1.6rem; font-weight: 600;
        background: #4F46E5; color: #fff; border: 0;
      }
      .stButton > button:hover { background: #4338CA; color: #fff; }
      [data-testid="stSidebar"] { background: #E9ECF8; }
    </style>
    <div class="hero">
      <h1>Visual Question Answering</h1>
      <p>Upload an image, ask a question, and get an answer grounded in what the model sees and your own notes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Reading your notes…")
def build_knowledge_base(api_key: str, notes: tuple):
    """Cached so notes are only embedded once, not on every click."""
    return KnowledgeBase(genai.Client(api_key=api_key), dict(notes))


def load_notes(uploads) -> tuple:
    notes = {p.name: p.read_text(encoding="utf-8") for p in Path("knowledge").glob("*.[tm][xd]*")}
    for f in uploads or []:
        notes[f.name] = f.read().decode("utf-8", errors="ignore")
    return tuple(sorted(notes.items()))


# ---- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    api_key = os.getenv("GOOGLE_API_KEY") or st.text_input("Gemini API key", type="password")
    uploads = st.file_uploader("Extra notes (.txt / .md)", type=["txt", "md"],
                               accept_multiple_files=True)

# ---- main page -------------------------------------------------------------
image = st.file_uploader("Image", type=["jpg", "jpeg", "jfif", "png", "webp"])
if image:
    st.image(image, use_container_width=True)
question = st.text_input("Your question", placeholder="What is happening in this picture?")

if st.button("Ask", type="primary", disabled=not (image and question)):
    if not api_key:
        st.error("Add your Gemini API key in the sidebar first.")
        st.stop()

    try:
        kb = build_knowledge_base(api_key, load_notes(uploads))
        with st.spinner("Thinking…"):
            result = answer(kb.client, kb, image.getvalue(), image.type, question)
    except Exception as err:
        st.error(f"Something went wrong: {err}")
        st.stop()

    with st.container(border=True):
        st.subheader("Answer")
        st.write(result["answer"])
    with st.expander("What the model saw"):
        st.write(result["description"])
    st.caption("Notes used: " + (", ".join(result["sources"]) or "none"))
