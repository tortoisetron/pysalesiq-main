import os
import chromadb
from chromadb.utils import embedding_functions

def predownload_model():
    print("Pre-downloading embedding model 'all-MiniLM-L6-v2'...")
    # This triggers the download and caching of the model
    # It will be stored in the default cache directory (usually ~/.cache/chroma or similar)
    # In Docker, we'll ensure this persists in the image layer.
    model_name = "all-MiniLM-L6-v2"
    _ = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    print("Model download complete.")

if __name__ == "__main__":
    predownload_model()
