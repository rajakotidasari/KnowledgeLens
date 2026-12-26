"""Persistent vector storage and search with ChromaDB."""
import time
from collections import defaultdict
from pathlib import Path

import chromadb

import document_loader
import embeddings

DB_PATH = Path(__file__).parent / "chroma_db"   # stored on disk, survives restarts
COLLECTION = "enterprise_docs"


def get_collection(path=DB_PATH):
    """Open (or create) the collection. Cosine distance is set once at
    creation and saved with the collection."""
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        name=COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,  # we always supply our own embeddings
    )


def distance_metric(collection):
    return collection.configuration_json["hnsw"]["space"]


def is_ingested(collection, doc_hash):
    return len(collection.get(where={"doc_hash": doc_hash}, limit=1)["ids"]) > 0


def ingest_document(collection, model, filename, data):
    """Load -> chunk -> embed -> store. Skips files that are already stored
    (same SHA-256 hash), even if they were uploaded under another name."""
    doc_hash = document_loader.file_hash(data)
    if is_ingested(collection, doc_hash):
        return {"file": filename, "status": "skipped (already ingested)", "chunks": 0}

    start = time.perf_counter()
    chunks = document_loader.chunk_document(filename, data, model.tokenizer)
    limit = embeddings.max_input_tokens(model)
    too_long = [c["id"] for c in chunks if c["metadata"]["token_count"] > limit]
    if too_long:
        raise ValueError(f"{len(too_long)} chunks exceed the model limit of {limit} tokens.")
    chunk_seconds = time.perf_counter() - start

    start = time.perf_counter()
    vectors = embeddings.embed_texts(model, [c["text"] for c in chunks])
    embed_seconds = time.perf_counter() - start

    start = time.perf_counter()
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[c["metadata"] for c in chunks],
    )
    store_seconds = time.perf_counter() - start

    pages = {c["metadata"].get("page") for c in chunks} - {None}
    return {
        "file": filename, "status": "ingested", "chunks": len(chunks),
        "pages": str(len(pages) or "-"),
        "max_tokens": max(c["metadata"]["token_count"] for c in chunks),
        "chunk_s": round(chunk_seconds, 2), "embed_s": round(embed_seconds, 2),
        "store_s": round(store_seconds, 2),
    }


def search(collection, model, question, k=5):
    """Embed the question and return the k nearest chunks.
    Chroma returns cosine *distance*; similarity = 1 - distance."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if collection.count() == 0:
        raise ValueError("The vector database is empty. Ingest a document first.")

    start = time.perf_counter()
    q_vec = embeddings.embed_texts(model, [question])[0]
    embed_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    res = collection.query(query_embeddings=[q_vec.tolist()], n_results=k,
                           include=["documents", "metadatas", "distances"])
    query_ms = (time.perf_counter() - start) * 1000

    hits = [{"id": i, "text": doc, "metadata": meta, "similarity": 1 - dist}
            for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                          res["metadatas"][0], res["distances"][0])]
    return hits, embed_ms, query_ms


def list_documents(collection):
    """One row per stored document, built from chunk metadata."""
    docs = defaultdict(lambda: {"chunks": 0, "pages": set()})
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        d = docs[(meta["source"], meta["doc_hash"])]
        d["chunks"] += 1
        if "page" in meta:
            d["pages"].add(meta["page"])
    return [{"document": src, "doc_hash": h[:12], "chunks": d["chunks"],
             "pages": str(len(d["pages"]) or "-")} for (src, h), d in sorted(docs.items())]


def delete_document(collection, short_hash):
    ids = [i for i in collection.get()["ids"] if i.startswith(short_hash)]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def db_size_mb(path=DB_PATH):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6
