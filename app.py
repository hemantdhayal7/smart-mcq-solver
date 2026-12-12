"""
Smart MCQ Solver — Streamlit Community Cloud app.

Loads distilbert-base-uncased and applies the trained LoRA adapters, then
scores all five options against the question and returns the top-3 ranking
in MAP@3 submission order.

Adapters are read from an `adapters/` folder committed next to this file.
If that folder is absent it falls back to a Hugging Face model repo.

Model-only by design: this demonstrates the trained network, not the
train/test overlap lookup used for the competition submission.
"""

import os
import re

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMultipleChoice
from peft import PeftModel

# ---------------------------------------------------------------- config
BASE_MODEL = "distilbert-base-uncased"

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_ADAPTER = os.path.join(HERE, "adapters")          # preferred: no HF account needed
HF_ADAPTER = "23f2001646/smart-mcq-solver-lora"         # fallback
ADAPTER = LOCAL_ADAPTER if os.path.isdir(LOCAL_ADAPTER) else HF_ADAPTER

OPTIONS = list("ABCDE")
MAX_LEN = 256

st.set_page_config(page_title="Smart MCQ Solver", page_icon="🧠", layout="centered")


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading model (first run takes ~60s)…")
def load_model():
    # the tokenizer is unchanged by LoRA, so take it from the base model
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForMultipleChoice.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return tokenizer, model


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).strip())


@torch.no_grad()
def predict(tokenizer, model, question, options):
    """One row -> five (question, option) pairs -> (1, 5, seq_len) -> 5 logits."""
    enc = tokenizer([question] * 5, options, truncation=True, max_length=MAX_LEN,
                    padding="max_length", return_tensors="pt")
    enc = {k: v.unsqueeze(0) for k, v in enc.items()}
    logits = model(**enc).logits[0]
    probs = F.softmax(logits, dim=-1)
    order = torch.argsort(probs, descending=True).tolist()
    return probs.tolist(), order


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    st.markdown(
        f"""
**Base** `{BASE_MODEL}`
**Adaptation** LoRA `r=8`, `alpha=16` on `q_lin` / `v_lin`
**Trainable** 738,817 / 67,693,058 — **1.09%**

| Metric | Value |
|---|---|
| Val MAP@3 | **0.7447** |
| Val accuracy | 0.6487 |
| Val macro-F1 | 0.6404 |
| Random baseline | 0.3667 |

Validation uses a **leak-free split grouped by question**: the training set
has 2000 rows but only 419 distinct questions, so a random split leaks
near-duplicates across the boundary.
        """
    )
    st.caption("Hemant Dhayal · 23f2001646 · BSDA2001P")

    st.divider()
    if ADAPTER == LOCAL_ADAPTER:
        st.success("Adapters: local `adapters/` folder")
    else:
        st.warning(f"Adapters: no local folder, falling back to `{HF_ADAPTER}`")

    # pre-load before a demo so the first prediction isn't a 60s cold start
    if st.button("Warm up model", width="stretch"):
        try:
            load_model()
            st.success("Model loaded and cached.")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- main
st.title("🧠 Smart MCQ Solver")
st.markdown(
    "Each option is encoded as a `[CLS] question [SEP] option [SEP]` pair and scored to a "
    "single logit. The five logits form **one softmax**, so the options compete directly "
    "rather than being classified by letter — which matters because the option order is "
    "shuffled between variants of the same question."
)

# Real rows from the held-out validation split, not invented questions — so what you see
# here is the same distribution the reported MAP@3 was measured on. The instruction
# boilerplate ("Pick the best possible answer: … from the following choices.") is part of
# the raw data and is left in deliberately; see the duplicate-question note below.
EXAMPLES = {
    "— blank —": ["", "", "", "", "", ""],
    "Physics — SI units": [
        "Pick the best possible answer: What is the SI unit of the physical quantity m/Q? "
        "from the following choices.",
        "Meter per second", "Pascal per second", "Kilogram per coulomb",
        "Newton per meter", "Joule per second"],
    "Physics — same question, rewrapped": [
        "Choose the correct answer: What is the SI unit of the physical quantity m/Q? carefully.",
        "Meter per second", "Pascal per second", "Kilogram per coulomb",
        "Newton per meter", "Joule per second"],
    "History of science": [
        "Select the most accurate option: What did Newton adopt after his correspondence "
        "with Hooke in 1679-1680?",
        "The language of inward or centripetal force.",
        "The language of gravitational force.",
        "The language of outward or centrifugal force.",
        "The language of tangential and radial displacements.",
        "The language of electromagnetic force."],
    "Medicine": [
        "Choose the correct answer: Who was the first person to describe the pulmonary "
        "circulation structure?",
        "Galen", "Avicenna", "Hippocrates", "Aristotle", "Ibn al-Nafis"],
}
choice = st.selectbox("Load an example (real rows from the validation split)",
                      list(EXAMPLES), index=0)
ex = EXAMPLES[choice]

# A keyed widget takes its value from session_state on rerun and ignores `value=`, so
# selecting a new example would leave the old text in place. Making each key depend on
# `choice` means a new selection builds *new* widgets, which do honour `value=`. No
# session_state writes and no on_change callback — both are ordering-sensitive.
with st.form("mcq"):
    question = st.text_area("Question", value=ex[0], height=90, key=f"q::{choice}")
    cols = st.columns(2)
    opts = [
        cols[i % 2].text_input(f"Option {L}", value=ex[i + 1], key=f"opt::{choice}::{L}")
        for i, L in enumerate(OPTIONS)
    ]
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    q = clean_text(question)
    o = [clean_text(x) for x in opts]

    if not q or any(not x for x in o):
        st.warning("Fill in the question and all five options.")
        st.stop()

    try:
        tokenizer, model = load_model()
    except Exception as exc:
        st.error(
            f"Could not load the trained adapters from `{ADAPTER}`.\n\n"
            "Commit the `adapters/` folder next to `app.py`, or publish it to the "
            f"Hugging Face Hub as `{HF_ADAPTER}`.\n\n"
            f"```\n{type(exc).__name__}: {exc}\n```"
        )
        st.stop()

    probs, order = predict(tokenizer, model, q, o)

    top3 = " ".join(OPTIONS[i] for i in order[:3])
    st.success(f"### Top-3 prediction:  `{top3}`")
    st.caption("Submission format — ranked most to least likely, scored by MAP@3.")

    df = pd.DataFrame(
        {"option": [f"{OPTIONS[i]}. {o[i][:60]}" for i in range(5)],
         "probability": probs}
    ).sort_values("probability", ascending=False).set_index("option")

    st.bar_chart(df, height=240)
    st.dataframe(df.style.format({"probability": "{:.1%}"}), width="stretch")
