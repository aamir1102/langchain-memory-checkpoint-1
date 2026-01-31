import os
import uuid
from fastapi import FastAPI, HTTPException
from langchain_openai import ChatOpenAI
from langchain_postgres import PostgresChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from psycopg_pool import AsyncConnectionPool
import psycopg
from psycopg import sql
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Load environment variables
load_dotenv()

# Database Configuration
DB_USER = "postgres"
DB_PASSWORD = "Aamir%400786"  # @ is URL-encoded as %40
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "chat_db"  # or your database name if different

# Construct connection string
CONN_STR = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def create_chat_history_table():
    """Create the chat history table if it doesn't exist."""
    try:
        with psycopg.connect(CONN_STR) as conn:
            with conn.cursor() as cur:
                # Create the table with appropriate schema
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS chat_history (
                        id SERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        message JSONB NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_chat_history_session_id ON chat_history(session_id);
                """)
                conn.commit()
        print("✅ Chat history table verified/created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create chat history table: {e}")
        return False

# Initialize FastAPI
app = FastAPI()

# Initialize LLM
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

# Generate a session ID for this conversation
session_id = str(uuid.uuid4())

# Create database connection pool
try:
    pool = AsyncConnectionPool(
        conninfo=CONN_STR,
        min_size=1,
        max_size=10,
        timeout=10,
        kwargs={"autocommit": True}
    )
    print("✅ Connection pool created successfully")
    # Create the table when the application starts
    create_chat_history_table()
except Exception as e:
    print(f"❌ Failed to create connection pool: {e}")
    raise
    print("✅ Connection pool created successfully")
    # Create the table when the application starts
    create_chat_history_table()
except Exception as e:
    print(f"❌ Failed to create connection pool: {e}")
    raise

async def verify_connection():
    """Verify database connection is working."""
    if not pool:
        print("❌ Connection pool not initialized")
        return False
        
    try:
        async with pool.connection() as conn:
            await conn.execute("SELECT 1")
        print("✅ Successfully connected to the database")
        return True
    except Exception as e:
        print(f"❌ Failed to connect to the database: {e}")
        print(f"Connection string: {CONN_STR}")
        print("Please check if:")
        print("1. PostgreSQL is running")
        print("2. The database exists")
        print("3. The user has the correct permissions")
        print("4. The connection details are correct")
        return False

# Verify database connection on startup
@app.on_event("startup")
async def startup_event():
    if not await verify_connection():
        raise HTTPException(
            status_code=500,
            detail="Failed to connect to the database. Please check the server logs for details."
        )

async def get_session_history(session_id: str):
    """Get chat history for a session."""
    try:
        # Create an async connection for this session
        conn = await psycopg.AsyncConnection.connect(CONN_STR)
        
        # Create the history instance with async connection
        history = PostgresChatMessageHistory(
            "chat_history",
            session_id, 
            sync_connection=None,
            async_connection=conn
        )
        
        # Initialize the history by getting messages
        await history.aget_messages()
        return history
        
    except Exception as e:
        print(f"❌ Error in get_session_history: {e}")
        if 'conn' in locals():
            await conn.close()
        raise

# 3. Create a custom async-compatible history handler
class AsyncHistoryHandler:
    def __init__(self):
        self.pool = None
        self._create_pool()
    
    def _create_pool(self):
        """Create a connection pool for the history handler."""
        if not self.pool:
            self.pool = AsyncConnectionPool(
                conninfo=CONN_STR,
                min_size=1,
                max_size=10,
                timeout=10,
                kwargs={"autocommit": True}
            )
    
    async def get_history(self, session_id: str):
        """Get or create chat history for a session using persist.py implementation"""
        if not self.pool:
            self._create_pool()
            
        try:
            async with self.pool.connection() as conn:
                # Create the history instance with async connection
                history = PostgresChatMessageHistory(
                    "chat_history",
                    session_id, 
                    sync_connection=None,
                    async_connection=conn
                )
                # Initialize the history
                await history.aget_messages()
                return history
        except Exception as e:
            print(f"❌ Error in get_history: {e}")
            raise

# Initialize the async history handler
history_handler = AsyncHistoryHandler()

# 4. Create a synchronous wrapper for the history handler
def get_session_history(session_id: str):
    """Synchronous wrapper for the async history handler."""
    import asyncio
    
    # Get the current event loop or create a new one if none exists
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    # If the loop is running, use a task to run the coroutine
    if loop.is_running():
        async def get_history():
            return await history_handler.get_history(session_id)
        future = asyncio.run_coroutine_threadsafe(get_history(), loop)
        return future.result()
    else:
        # If no loop is running, we can run it directly
        return loop.run_until_complete(history_handler.get_history(session_id))

# 5. Wrap model with history logic
with_message_history = RunnableWithMessageHistory(
    llm,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

@app.post("/chat")
async def chat(prompt: str):
    config = {"configurable": {"session_id": session_id}}
    
    try:
        # Create a new event loop for this request
        import asyncio
        
        # Get the current event loop
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        # Run the chain in the event loop
        if loop.is_running():
            # If the loop is already running, create a task
            async def run_chain():
                return await with_message_history.ainvoke(
                    {"input": [HumanMessage(content=prompt)]},
                    config=config
                )
            
            # Create a new task and wait for it to complete
            task = loop.create_task(run_chain())
            response = await task
        else:
            # If no loop is running, run it directly
            response = await with_message_history.ainvoke(
                {"input": [HumanMessage(content=prompt)]},
                config=config
            )
            
        return {"response": response.content}
        
    except Exception as e:
        print(f"❌ Error in chat endpoint: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error processing your request: {str(e)}"
        )

# Ensure the pool is closed when the app stops
@app.on_event("shutdown")
async def shutdown():
    await pool.close()