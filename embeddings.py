"""Sentence embeddings with all-MiniLM-L6-v2 (384 dimensions)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_model():
    return SentenceTransformer(MODEL_NAME)


def embed_texts(model, texts, batch_size=32):
    """Encode texts into an (n, 384) array of unit-length vectors.

    normalize_embeddings=True scales every vector to length 1, so cosine
    similarity and dot product give the same ranking."""
    return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True)


def max_input_tokens(model):
    """Longest input (in tokens) the model reads; anything beyond is cut off."""
    return model.max_seq_length  # 256 for all-MiniLM-L6-v2
