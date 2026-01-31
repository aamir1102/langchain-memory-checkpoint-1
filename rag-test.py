import os
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda

from dotenv import load_dotenv
load_dotenv()

# 1. Setup API Keys

def ingest_documents(file_path, index_name):
    # --- PHASE 1: INGESTION ---
    # Load Word Document
    loader = Docx2txtLoader(file_path)
    data = loader.load()

    # Split into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)

    # --- PHASE 2: INDEXING ---
    # Initialize Google Embeddings (Gemini)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    # Store in Pinecone (Note: Ensure index exists with 768 dimensions for Google models)
    vectorstore = PineconeVectorStore.from_documents(
        chunks, 
        embeddings, 
        index_name=index_name
    )
    print(f"Successfully ingested {len(chunks)} chunks into index '{index_name}'.")


# def get_rag_chain(index_name):
#     # --- PHASE 3: RETRIEVAL & GENERATION ---
#     # Initialize Google Embeddings (Gemini)
#     # embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

#     embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
#     # Connect to existing Pinecone index
#     vectorstore = PineconeVectorStore.from_existing_index(
#         index_name=index_name,
#         embedding=embeddings
#     )

#     # Setup LLM
#     # llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
#     llm = ChatGroq(model="llama-3.1-8b-instant",api_key=os.getenv("GROQ_API_KEY"))

#     # Define a clean Prompt Template
#     template = """
#     You are an expert assistant. Use the following context to answer the user's question.
#     If you don't know the answer based on the context, say you don't know.
    
#     Context: {context}
    
#     Question: {question}
    
#     Helpful Answer:"""
    
#     custom_prompt = PromptTemplate.from_template(template)

#     # Build the RAG Chain
#     retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

#     rag_chain = (
#         {"context": retriever, "question": RunnablePassthrough()}
#         | custom_prompt
#         | llm
def get_rag_chain(index_name):
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )

    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))
    
    template = """
    Use the following context to answer the question.
    If you don't know the answer based on the context, say you don't know.
    Context: {context}
    Question: {question}
    Answer:"""
    
    custom_prompt = PromptTemplate.from_template(template)
    
    # Custom retriever that includes scores
    def retrieve_with_scores(question: str):
        # Get documents with scores using similarity_search_with_score
        docs_with_scores = vectorstore.similarity_search_with_score(question, k=3)
        # Format the documents to include scores in the metadata
        for doc, score in docs_with_scores:
            doc.metadata['similarity_score'] = float(score)
        return [doc for doc, _ in docs_with_scores]
    
    # Create a runnable that uses our custom retriever
    retriever_runnable = RunnableLambda(retrieve_with_scores)

    # Build the RAG chain with sources and scores
    rag_chain_with_sources = RunnableParallel(
        {"context": retriever_runnable, "question": RunnablePassthrough()}
    ) | {
        "answer": custom_prompt | llm | StrOutputParser(),
        "sources": lambda x: x["context"]  # This extracts the chunks with scores
    }
    
    return rag_chain_with_sources

# --- Execution ---
if __name__ == "__main__":
    INDEX_NAME = "my-vector-db"  # Must exist in your Pinecone dashboard
    FILE_PATH = "Ronaldo.docx"
    
    # Uncomment to ingest data
    # ingest_documents(FILE_PATH, INDEX_NAME)
    
    # Create the chain
    chain = get_rag_chain(INDEX_NAME)
    
    # # Example query
    response = chain.invoke("When was Cristiano Ronaldo born ?")
    
    # # Print the AI's answer
    print(f"\nAI Response:\n{response['answer']}")
    
    # Print retrieved chunks with similarity scores
    print("\n--- RETRIEVED CHUNKS WITH SIMILARITY SCORES ---")
    for i, doc in enumerate(response['sources']):
        score = doc.metadata.get('similarity_score', 'N/A')
        print(f"\nChunk {i+1} (Similarity Score: {score:.4f}):")
        print(f"Metadata: {doc.metadata}")
        print(f"Content: {doc.page_content}")