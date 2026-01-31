from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

# Initialize the embeddings model
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# First, connect to your Pinecone index
vectorstore = PineconeVectorStore.from_existing_index(
    index_name="chatbot-qa",
    embedding=embeddings
)

# Prepare your data
rewritten_query = "My name is Aamir"
response = "Hey there aamir how are you"

# Add documents with metadata
# The metadata should be a list of dictionaries, one per text
# vectorstore.add_texts(
#     texts=[rewritten_query],
#     metadatas=[{
#         "question": rewritten_query,
#         "answer": response,
#         "type": "qa_pair"  # Adding a type can help with filtering later
#     }]
# )

# Now retrieve and print all documents
print("Fetching all documents from Pinecone...")
results = vectorstore.similarity_search("", k=100)

# Print all chunks with their metadata
for i, doc in enumerate(results):
    print(f"\n--- Chunk {i+1} ---")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print("---")