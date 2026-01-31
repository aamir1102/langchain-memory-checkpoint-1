def ingest_documents(file_path, index_name):
    loader = Docx2txtLoader(file_path)
    data = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)

    # --- ADD METADATA HERE ---
    for chunk in chunks:
        chunk.metadata["category"] = "flood_stories"  # Custom metadata
        chunk.metadata["ingested_at"] = "2024-05-20"
        # The 'source' is already there from Docx2txtLoader

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    vectorstore = PineconeVectorStore.from_documents(
        chunks, 
        embeddings, 
        index_name=index_name
    )
    print(f"Successfully ingested {len(chunks)} chunks with metadata.")


from langchain_core.runnables import RunnableParallel

def get_rag_chain(index_name):
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )

    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

    template = """
    Use the following context to answer the question.
    Context: {context}
    Question: {question}
    Answer:"""
    
    custom_prompt = PromptTemplate.from_template(template)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # --- MODIFIED CHAIN ---
    # This captures the retrieved docs so we can print them later
    rag_chain_with_sources = RunnableParallel(
        {"context": retriever, "question": RunnablePassthrough()}
    ) | {
        "answer": custom_prompt | llm | StrOutputParser(),
        "sources": lambda x: x["context"]  # This extracts the chunks
    }
    
    return rag_chain_with_sources

# --- Execution ---
if __name__ == "__main__":
    INDEX_NAME = "my-vector-db"
    chain = get_rag_chain(INDEX_NAME)
    
    # Now the result is a dictionary
    result = chain.invoke("Where was Elias travelling?")
    
    print(f"\nAI Response:\n{result['answer']}")
    
    print("\n--- RETRIEVED CHUNKS ---")
    for i, doc in enumerate(result['sources']):
        print(f"\nChunk {i+1}:")
        print(f"Metadata: {doc.metadata}")
        print(f"Content: {doc.page_content[:200]}...") # Print first 200 chars


