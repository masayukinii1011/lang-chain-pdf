import streamlit as st
from langchain.memory import ConversationBufferMemory
from utils import qa_agent
from openai import AuthenticationError

st.title("PDF Chatbot")

with st.sidebar:
  openai_api_key = st.text_input("OpenAI API Key", type="password")
  st.markdown("[OpenAI API Key](https://platform.openai.com/account/account)")

st.session_state["api_key"] = openai_api_key

if "memory" not in st.session_state:
  st.session_state["memory"] = ConversationBufferMemory(memory_key="chat_history", return_messages=True,output_key="answer")

file = st.file_uploader("Upload a PDF file", type="pdf")
question = st.text_input("Enter a question",disabled=not file)

if file and question:
  if not openai_api_key:
    st.info("Enter OpenAI API key")
    st.stop()
  else:
    try:
      with st.spinner("Generating answer..."):
        response = qa_agent(openai_api_key, file, st.session_state["memory"], question)
    except AuthenticationError:
      st.info("Invalid OpenAI API key")
      st.stop()
    st.write("Answer:")
    st.write(response["answer"])
    st.session_state["chat_history"] = response["chat_history"]

if "chat_history" in st.session_state:
  with st.expander("Chat History"):
    for i in range(0,len(st.session_state["chat_history"]),2):
      human_msg = st.session_state["chat_history"][i]
      ai_msg = st.session_state["chat_history"][i+1]
      st.write(human_msg.content)
      st.write(ai_msg.content)
      if i < len(st.session_state["chat_history"]) - 2:
        st.divider()