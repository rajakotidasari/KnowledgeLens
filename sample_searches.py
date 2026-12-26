"""Command-line sample searches against the persistent Chroma database.

    python sample_searches.py --ingest   # ingest files in data/ (duplicates skipped), then search
    python sample_searches.py            # search only: reads whatever is already on disk
"""
import sys
from pathlib import Path

import embeddings
import vector_store as vs

SAMPLE_QUESTIONS = [
    "How long do I have to hand in my travel receipts?",
    "What should I do if someone steals my work computer?",
    "How fast do we have to react when the whole product is down?",
    "Can we deploy to production over the Christmas holidays?",
    "How much time off do new parents get?",
    "Why does my login keep getting blocked?",
]


def main():
    model = embeddings.load_model()
    collection = vs.get_collection()
    print(f"Database: {vs.DB_PATH}  |  collection '{vs.COLLECTION}'  |  "
          f"metric: {vs.distance_metric(collection)}")
    print(f"Chunks already on disk at startup: {collection.count()}\n")

    if "--ingest" in sys.argv:
        for path in sorted(Path("data").glob("*")):
            if path.suffix.lower() in (".pdf", ".txt"):
                print(vs.ingest_document(collection, model, path.name, path.read_bytes()))
        print(f"Chunks after ingestion: {collection.count()}\n")

    for question in SAMPLE_QUESTIONS:
        hits, embed_ms, query_ms = vs.search(collection, model, question, k=5)
        print(f'Q: "{question}"   (embed {embed_ms:.1f} ms, Chroma query {query_ms:.1f} ms)')
        for rank, h in enumerate(hits, 1):
            m = h["metadata"]
            print(f"  {rank}. {h['similarity']:.4f}  {m['source']}  p.{m.get('page', '-')}  "
                  f"[{m['section']}]")
        best = " ".join(hits[0]["text"].split())
        print(f"     top passage: {best[:160]}...\n")


if __name__ == "__main__":
    main()
