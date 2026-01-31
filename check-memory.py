import uuid

from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_postgres import PostgresChatMessageHistory
import psycopg

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from fastapi import FastAPI
from typing import Dict


# Load environment variables
load_dotenv()

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")


DB_USER = "postgres"
DB_PASSWORD = "Aamir%400786"  # @ is URL-encoded as %40
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "chat_db"  # or your database name if different

import os

# Construct connection string
CONN_STR = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
from dotenv import load_dotenv
load_dotenv()

sync_connection = psycopg.connect(CONN_STR)

# Create the table schema (only needs to be done once)
table_name = "chat_history"
PostgresChatMessageHistory.create_tables(sync_connection, table_name)



# def get_chat_history(session_id: str) -> PostgresChatMessageHistory:
#     """Get or create chat history for a session"""
#     if session_id not in active_chats:
#         active_chats[session_id] = PostgresChatMessageHistory(
#             table_name,
#             session_id,
#             sync_connection=sync_connection
#         )
#     return active_chats[session_id]

chat_history = PostgresChatMessageHistory(
    table_name,
    "2bab040d-bb9c-4b8e-9210-3757c0e4ef2b",
    sync_connection=sync_connection
)

question_answer_dict = {}

# Process messages in pairs (question, answer)
for i in range(0, len(chat_history.messages) - 1, 2):
    if i + 1 < len(chat_history.messages):  # Ensure there's a pair
        question = chat_history.messages[i].content
        answer = chat_history.messages[i + 1].content
        question_answer_dict[question] = answer

print("Question-Answer Pairs:")
for question, answer in question_answer_dict.items():
    print(f"Q: {question}")
    print(f"A: {answer}")
    print("*****************************")



# for message in chat_history.messages:
#     print(message)
#     print("*****************************")