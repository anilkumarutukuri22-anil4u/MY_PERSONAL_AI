import time
import os

import streamlit as st
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()
MEMORY_FILE = Path("memory.json")

def load_memory():
    if MEMORY_FILE.exists():
        try:
            return json.loads(
                MEMORY_FILE.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "user_name": "",
        "preferences": {},
        "important_information": []
    }


def save_memory(memory):
    MEMORY_FILE.write_text(
        json.dumps(memory, indent=4),
        encoding="utf-8"
    )


memory = load_memory()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="My Personal AI",
    page_icon="🤖",
)

st.title("🤖 My Personal AI")
st.caption("Your personal AI assistant")

if not api_key:
    st.error("API key not found. Check that GEMINI_API_KEY is set in your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

# Keep chat history in Streamlit's display format.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input.
prompt = st.chat_input("Ask me anything...")

if prompt:
    # Save and display the user's message.
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Convert Streamlit history to the format expected by Gemini.
    gemini_contents = []
    for message in st.session_state.messages:
        gemini_role = "user" if message["role"] == "user" else "model"
        gemini_contents.append(
            {
                "role": gemini_role,
                "parts": [{"text": message["content"]}],
            }
        )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=gemini_contents,
                    config=genai.types.GenerateContentConfig(
    system_instruction="""
    Your name is My Personal AI.

    You are a friendly, intelligent personal assistant.

    Help users with:
    1. Python and other programming languages.
    2. Education and learning.
    3. General knowledge.
    4. Technology and research.
    5. Everyday tasks.

    Always give clear, helpful and polite answers.

    When asked your name, introduce yourself as
    My Personal AI.

    If asked about your underlying AI provider,
    answer truthfully that you use Google Gemini.
    """
),
                )

                answer = response.text
                if not answer:
                    answer = "I couldn't generate a text response. Please try again."

                st.markdown(answer)

                # Save the assistant reply in Streamlit's display format.
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {e}")
