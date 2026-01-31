from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv
load_dotenv()

app = FastAPI()
# model = ChatOpenAI(model="gpt-4o-mini")

from langchain_google_genai import ChatGoogleGenerativeAI , GoogleGenerativeAIEmbeddings
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

# 1. In-memory store for sessions (In production, use Redis or Postgres)
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 2. Wrap the model to make it "stateful"
with_message_history = RunnableWithMessageHistory(
    llm,
    get_session_history,
)

@app.get("/ask")
async def ask_llm(prompt: str, session_id: str):
    # 3. Invoke with a specific session_id
    config = {"configurable": {"session_id": session_id}}
    
    response = await with_message_history.ainvoke(
        [HumanMessage(content=prompt)],
        config=config
    )

    print(store)
    
    return {
        "session_id": session_id,
        "response": response.content
    }