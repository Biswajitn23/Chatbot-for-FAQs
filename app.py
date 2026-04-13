from pathlib import Path

import streamlit as st

from src.chatbot import FAQChatbot

base_dir = Path(__file__).resolve().parent
faq_file = base_dir / "data" / "faqs.json"

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("FAQ Chatbot")
st.caption("Ask product questions and get the most similar FAQ answer.")

if "bot" not in st.session_state:
    st.session_state.bot = FAQChatbot(str(faq_file))
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question about SmartHome Hub X...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    response = st.session_state.bot.get_response(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)
