
import time
import uuid
import httpx
import chromadb

from chromadb.utils import embedding_functions
from app.config import (
    CHROMA_DB_PATH,
    SIMILARITY_THRESHOLD,
    CACHE_BYPASS_KEYWORDS,
    HF_TOKEN
)


# Hugging Face embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

HF_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"


# Connect to ChromaDB
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Local embedding model (used if Hugging Face API fails)
embedding_model = embedding_functions.DefaultEmbeddingFunction()


# Create or access the cache collection
cache = client.get_or_create_collection(
    name="semantic_cache",
    metadata={"hnsw:space": "cosine"}
)


# Generate embedding for a given text
def get_embedding(text: str) -> list[float]:

    if HF_TOKEN:
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}"
        }

        try:
            with httpx.Client(timeout=10.0) as session:

                response = session.post(
                    HF_URL,
                    headers=headers,
                    json={
                        "inputs": text,
                        "options": {"wait_for_model": True}
                    }
                )

                if response.status_code == 200:
                    result = response.json()

                    if isinstance(result[0], list):
                        return result[0]

                    return result

        except Exception as error:
            print(f"Hugging Face API error: {error}")

    # Use local model if API is unavailable
    return embedding_model([text])[0]


# Check whether the prompt should skip caching
def should_skip_cache(prompt: str) -> bool:

    prompt = prompt.lower()

    for keyword in CACHE_BYPASS_KEYWORDS:
        if keyword in prompt:
            return True

    return False


# Search for a similar question in the cache
def get_cached_response(prompt: str, threshold: float = SIMILARITY_THRESHOLD) -> dict | None:

    if should_skip_cache(prompt):
        return None

    if cache.count() == 0:
        return None

    start_time = time.perf_counter()

    prompt_embedding = get_embedding(prompt)

    result = cache.query(
        query_embeddings=[prompt_embedding],
        n_results=1,
        include=["documents", "metadatas", "distances"]
    )

    if not result["distances"] or not result["distances"][0]:
        return None

    distance = result["distances"][0][0]
    similarity = 1 - distance

    if similarity >= threshold:

        data = result["metadatas"][0][0]

        latency = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        return {
            "response": data["response"],
            "matched_prompt": result["documents"][0][0],
            "similarity": round(similarity, 4),
            "original_model": data["model"],
            "prompt_tokens_saved": data["prompt_tokens"],
            "completion_tokens_saved": data["completion_tokens"],
            "total_tokens_saved": data["total_tokens"],
            "latency_ms": latency
        }

    return None


# Save the LLM response in ChromaDB
def store_response(
    prompt: str,
    response: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int
) -> None:

    if should_skip_cache(prompt):
        return

    prompt_embedding = get_embedding(prompt)

    cache.add(
        ids=[str(uuid.uuid4())],
        embeddings=[prompt_embedding],
        documents=[prompt],
        metadatas=[{
            "response": response,
            "model": model,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(total_tokens)
        }]
    )
