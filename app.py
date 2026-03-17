import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage

# ---------- Backend: Gemini + memory ----------

# Load environment variables
load_dotenv()

# Read API key
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

# Initialize model
llm = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai",
    api_key=google_api_key,
)

# ---------- Streamlit UI ----------

st.set_page_config(
    page_title="Gemini Chatbot with Memory",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Gemini Chatbot with Memory")
st.caption("Powered by LangChain + Gemini 2.5 Flash")

# Initialize memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar
with st.sidebar:
    st.header("Session")

    if st.button("🧹 Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Model:** `gemini-2.5-flash`")
    st.markdown("Chat history is sent every turn so the bot remembers context.")

# Show chat history
for msg in st.session_state.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"

    with st.chat_message(role):
        st.markdown(msg.content)

# Input box
user_input = st.chat_input("Ask me anything...")

if user_input:
    # Add user message
    user_msg = HumanMessage(content=user_input)
    st.session_state.chat_history.append(user_msg)

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(st.session_state.chat_history)
            bot_text = response.content

            # Save response
            bot_msg = AIMessage(content=bot_text)
            st.session_state.chat_history.append(bot_msg)

            # Display response
            st.markdown(bot_text)
