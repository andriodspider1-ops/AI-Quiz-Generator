import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption("Powered by Groq free-tier inference (`llama-3.1-8b-instant`)")

# Get API key from environment variable or sidebar input
api_key = os.getenv("GROQ_API_KEY", "").strip()
with st.sidebar:
    st.header("Settings")
    user_key = st.text_input(
        "Groq API Key",
        value=api_key,
        type="password",
        help="Get a free key at console.groq.com. Stored only for this session.",
    )
    if user_key:
        api_key = user_key.strip()

    model_name = st.selectbox(
        "Model",
        options=["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
        index=0,
        help="llama-3.1-8b-instant has a generous free daily token quota.",
    )


def parse_quiz_json(raw_text: str) -> list[dict]:
    """Extract and validate a JSON list of quiz questions from model output."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("Model did not return a non-empty list of questions.")

    validated = []
    for item in data:
        options = item.get("options", [])
        answer = item.get("answer", "")
        if (
            isinstance(item.get("question"), str)
            and isinstance(options, list)
            and len(options) == 4
            and answer in options
        ):
            validated.append(
                {
                    "question": item["question"].strip(),
                    "options": [str(o).strip() for o in options],
                    "answer": str(answer).strip(),
                    "explanation": str(item.get("explanation", "")).strip(),
                }
            )
    if not validated:
        raise ValueError("No valid 4-option multiple-choice questions found.")
    return validated


def generate_quiz(client: Groq, model: str, topic: str, difficulty: str, num_questions: int) -> list[dict]:
    prompt = f"""Create a {difficulty.lower()} multiple-choice quiz on "{topic}" with {num_questions} questions.
Return ONLY valid JSON (no extra commentary) as a list of objects with this exact schema:
[
  {{
    "question": "Question text?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "answer": "Exact matching string from options",
    "explanation": "Brief reason why this option is correct."
  }}
]
Rules:
- Every item must have exactly 4 distinct options.
- "answer" must match one of the 4 strings in "options" character-for-character.
"""
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise quiz creator that outputs strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=2048,
    )
    content = completion.choices[0].message.content or ""
    return parse_quiz_json(content)


# Session state setup
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "submitted" not in st.session_state:
    st.session_state.submitted = False

with st.form("quiz_config_form"):
    topic = st.text_input("Quiz Topic", placeholder="e.g., Python decorators, World War II, Human Anatomy")
    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    with col2:
        num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

    generate_clicked = st.form_submit_button("Generate Quiz", type="primary")

if generate_clicked:
    if not api_key:
        st.error("Please enter your `GROQ_API_KEY` in the sidebar or a `.env` file.")
    elif not topic.strip():
        st.warning("Please enter a quiz topic.")
    else:
        with st.spinner("Generating your quiz..."):
            try:
                groq_client = Groq(api_key=api_key)
                st.session_state.quiz = generate_quiz(
                    groq_client, model_name, topic.strip(), difficulty, num_questions
                )
                st.session_state.submitted = False
            except Exception as exc:
                st.error(f"Could not generate quiz: {exc}")

# Render active quiz
if st.session_state.quiz:
    st.divider()
    st.subheader("Your Quiz")
    user_answers = {}

    for idx, q in enumerate(st.session_state.quiz):
        st.markdown(f"**Q{idx + 1}. {q['question']}**")
        choice = st.radio(
            label=f"Select answer for Q{idx + 1}",
            options=q["options"],
            key=f"q_{idx}",
            label_visibility="collapsed",
        )
        user_answers[idx] = choice

    if st.button("Submit Answers"):
        st.session_state.submitted = True

    if st.session_state.submitted:
        score = sum(
            1 for idx, q in enumerate(st.session_state.quiz) if user_answers.get(idx) == q["answer"]
        )
        total = len(st.session_state.quiz)
        st.success(f"Score: **{score} / {total}**")

        for idx, q in enumerate(st.session_state.quiz):
            picked = user_answers.get(idx)
            is_correct = picked == q["answer"]
            status = "✅ Correct" if is_correct else f"❌ Incorrect (Your pick: {picked})"
            st.markdown(f"**Q{idx + 1} — {status}**")
            st.markdown(f"- **Correct Answer:** {q['answer']}")
            if q["explanation"]:
                st.markdown(f"- **Explanation:** {q['explanation']}")