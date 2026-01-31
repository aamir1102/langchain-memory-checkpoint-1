import os
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import List, Dict, Any
import asyncio

load_dotenv()

# Create the rewrite prompt template
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful query rewriter. Your task is to rephrase the user's current query to be more explicit by incorporating relevant context from the chat history.
    
    Rewrite rules:
    1. Replace pronouns with actual entities from chat history
    2. Make follow-up questions explicit
    3. Keep it concise and clear
    4. Return original if no changes needed
    5. If already clear, return as is
    
    Only return the rewritten query, nothing else.
    
    Chat History (most recent first):
    {chat_history}
    
    Current Query: {query}
    
    Rewritten Query:""")
])

async def rewrite_query(query: str, chat_history: List[Any], llm) -> str:
    """Rewrite the query using context from chat history if needed."""
    if not chat_history:
        return query
        
    # Get the last 5 messages and format them
    formatted_history = "\n".join(
        f"{'User' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
        for msg in chat_history[-5:]
    )
    
    # Create and run the chain
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    
    try:
        rewritten = await chain.ainvoke({
            "chat_history": formatted_history,
            "query": query
        })
        return rewritten.strip('\"\' ')
    except Exception as e:
        print(f"Error rewriting query: {e}")
        return query

async def test_query_rewriter():
    # Initialize LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Sample chat history
    chat_history = [
        HumanMessage(content="Who is Elias?"),
        AIMessage(content="Elias Thorne is the main character in the given context. He is a captain of a spaceship called the Aethelgard and is the one who sent the last transmission in the story.")
    ]
    
    # Test query that references previous context
    test_query = "Where is she travelling?"
    
    print("\n=== Testing Query Rewriter ===")
    print(f"Original query: {test_query}")
    
    # Get rewritten query
    rewritten = await rewrite_query(test_query, chat_history, llm)
    print(f"Rewritten query: {rewritten}")

if __name__ == "__main__":
    asyncio.run(test_query_rewriter())
