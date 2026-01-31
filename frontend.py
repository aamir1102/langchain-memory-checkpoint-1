import streamlit as st
import requests
from typing import Dict, List
import json
import uuid

# API configuration
API_BASE_URL = "http://localhost:8000"  # Update this if your FastAPI server runs on a different port

# Initialize session ID
if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Page configuration
st.set_page_config(page_title="AI Chatbot", page_icon="🤖")

def load_chat_history() -> List[Dict]:
    """Load chat history from session state"""
    return st.session_state.get("messages", [])

def save_message(role: str, content: str):
    """Save a message to the chat history"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    st.session_state.messages.append({"role": role, "content": content})

def display_chat():
    """Display chat messages from history"""
    messages = load_chat_history()
    
    # Display chat messages
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

def main():
    st.title("🤖 AI Chatbot")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages from history
    display_chat()
    
    # Chat input
    if prompt := st.chat_input("What's on your mind?"):
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        save_message("user", prompt)
        
        # Get AI response
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/chat?session_id={st.session_state.session_id}",
                    json={"user_query": prompt}
                )
                response.raise_for_status()
                response_text = response.text
            except requests.RequestException as e:
                response_text = f"Error: {str(e)}"
        
        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response_text)
        save_message("assistant", response_text)

if __name__ == "__main__":
    main()