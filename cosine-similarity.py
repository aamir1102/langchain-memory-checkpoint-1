import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

def cosine_similarity(v1, v2):
    # The mathematical formula: (A · B) / (||A|| * ||B||)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

# Your local "Cache" (likely stored in your session object)
# Format: {"embedding": [...], "response": "..."}
session_cache = [] 

def get_cached_response(current_query_embedding, threshold=0.90):
    best_match = None
    highest_score = -1
    
    for entry in session_cache:
        score = cosine_similarity(current_query_embedding, entry["embedding"])
        if score > highest_score:
            highest_score = score
            best_match = entry["response"]
            
    if highest_score >= threshold:
        return best_match
    return None


if __name__ == "__main__":
    s1="Who Cristiano Ronaldo"
    s2="who is cristiano ronaldo ?"
    
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    print(cosine_similarity(embeddings.embed_query(s1),embeddings.embed_query(s2)))
