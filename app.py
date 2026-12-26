"""KnowledgeLens AI - semantic search over enterprise documents.

Run with:  streamlit run app.py
"""
import inspect
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import document_loader
import embeddings
import vector_store as vs
from sample_searches import SAMPLE_QUESTIONS

st.set_page_config(page_title="KnowledgeLens AI", page_icon="🔎", layout="wide")
DATA_DIR = Path(__file__).parent / "data"


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_model():
    return embeddings.load_model()


@st.cache_resource
def get_collection():
    return vs.get_collection()


try:
    model = get_model()
    collection = get_collection()
except Exception as exc:
    st.error(f"Could not start KnowledgeLens: {exc}")
    st.stop()

# ---------- Sidebar ----------
st.sidebar.title("🔎 KnowledgeLens AI")
st.sidebar.caption("Enterprise document search")
st.sidebar.metric("Chunks in vector DB", collection.count())
st.sidebar.metric("Documents", len(vs.list_documents(collection)))
st.sidebar.caption(f"Model: `{embeddings.MODEL_NAME}`  \n"
                   f"Chunking: {document_loader.CHUNK_TOKENS} tokens, "
                   f"{document_loader.OVERLAP_TOKENS} overlap  \n"
                   f"Distance: {vs.distance_metric(collection)}")

tab_ingest, tab_search, tab_db, tab_docs = st.tabs(
    ["📥 Ingest", "🔎 Search", "🗄️ Vector DB", "📘 How It Works"])


def show_ingest_results(results):
    st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")
    if any(r["status"] == "ingested" for r in results):
        st.success("Done. The new chunks are saved on disk in `chroma_db/`.")


# ==================== Ingest ====================
with tab_ingest:
    st.header("Document upload and ingestion")
    st.write("Upload PDF or TXT files. Each file is split into ~200-token chunks, "
             "embedded into 384-dimensional vectors and stored in ChromaDB. A file "
             "that is already stored (same content) is skipped.")

    uploads = st.file_uploader("PDF or TXT files", type=["pdf", "txt"],
                               accept_multiple_files=True)
    if st.button("Ingest uploaded files", type="primary", disabled=not uploads):
        results = []
        with st.spinner("Chunking and embedding..."):
            for f in uploads:
                try:
                    results.append(vs.ingest_document(collection, model, f.name, f.getvalue()))
                except ValueError as exc:
                    results.append({"file": f.name, "status": f"error: {exc}", "chunks": 0})
        show_ingest_results(results)

    st.divider()
    samples = sorted(p for p in DATA_DIR.glob("*") if p.suffix in (".pdf", ".txt"))
    st.write("Or load the included synthetic sample documents:")
    for p in samples:
        st.caption(f"• {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    if st.button("Ingest sample documents"):
        with st.spinner("Chunking and embedding..."):
            show_ingest_results([vs.ingest_document(collection, model, p.name, p.read_bytes())
                                 for p in samples])

# ==================== Search ====================
with tab_search:
    st.header("Semantic document search")
    st.write("Ask a question in plain language. The five most similar passages are "
             "returned. This is retrieval only: no answer is generated.")

    sample = st.selectbox("Sample questions", ["-"] + SAMPLE_QUESTIONS)
    question = st.text_input("Your question", value="" if sample == "-" else sample,
                             placeholder="e.g. How many days of annual leave do I get?")

    hits = []
    if st.button("Search", type="primary"):
        try:
            hits, embed_ms, query_ms = vs.search(collection, model, question, k=5)
        except ValueError as exc:
            st.warning(str(exc))  # warn, but keep rendering the other tabs

    if hits:
        c1, c2, c3 = st.columns(3)
        c1.metric("Question embedding", f"{embed_ms:.1f} ms")
        c2.metric("ChromaDB query", f"{query_ms:.1f} ms")
        c3.metric("Chunks searched", collection.count())

        for rank, h in enumerate(hits, 1):
            m = h["metadata"]
            with st.container(border=True):
                st.markdown(f"**#{rank} · Similarity {h['similarity']:.4f}**")
                st.progress(max(0.0, min(1.0, h["similarity"])))
                st.caption(f"📄 {m['source']} · page {m.get('page', '-')} · "
                           f"§ {m['section'] or '-'} · chunk `{h['id']}`")
                st.write(" ".join(h["text"].split()))

# ==================== Vector DB inspection ====================
with tab_db:
    st.header("Vector database inspection")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collection", vs.COLLECTION)
    c2.metric("Distance metric", vs.distance_metric(collection))
    c3.metric("Stored chunks", collection.count())
    c4.metric("Size on disk", f"{vs.db_size_mb():.2f} MB")
    st.caption(f"Persistent path: `{vs.DB_PATH}`. Restart the app and the count stays "
               "the same, because the data is read back from disk.")

    docs = vs.list_documents(collection)
    st.subheader("Stored documents")
    if docs:
        st.dataframe(pd.DataFrame(docs), hide_index=True, width="stretch")
    else:
        st.info("No documents yet. Use the Ingest tab.")

    if collection.count():
        st.subheader("Sample records")
        n = st.slider("Records to show", 1, 10, 3)
        rec = collection.get(limit=n, include=["documents", "metadatas", "embeddings"])
        st.write(f"Each record has an ID, the chunk text, metadata and a vector of "
                 f"**{len(rec['embeddings'][0])}** numbers.")
        st.dataframe(pd.DataFrame({
            "id": rec["ids"],
            "source": [m["source"] for m in rec["metadatas"]],
            "page": [str(m.get("page", "-")) for m in rec["metadatas"]],
            "section": [m["section"] for m in rec["metadatas"]],
            "tokens": [m["token_count"] for m in rec["metadatas"]],
            "text (start)": [" ".join(d.split())[:90] + "..." for d in rec["documents"]],
            "embedding (first 6 of 384)": [[round(float(x), 4) for x in e[:6]]
                                           for e in rec["embeddings"]],
        }), hide_index=True, width="stretch")

        st.subheader("Remove a document")
        choice = st.selectbox("Document", [f"{d['document']} ({d['doc_hash']})" for d in docs])
        if st.button("Delete its chunks"):
            removed = vs.delete_document(collection, choice.rsplit("(", 1)[1].rstrip(")"))
            st.success(f"Deleted {removed} chunks. Refresh to update the counts.")

# ==================== How It Works ====================
with tab_docs:
    st.header("How it works")
    st.graphviz_chart("""
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff"];
          file [label="PDF / TXT"]; load [label="Extract text\\n+ page numbers"];
          split [label="Chunk\\n200 tokens, 40 overlap"]; emb [label="Embed\\nall-MiniLM-L6-v2\\n384-d"];
          db [label="ChromaDB\\n(persistent, cosine)", shape=cylinder, fillcolor="#dcfce7"];
          q [label="Question"]; qemb [label="Embed question"]; res [label="Top 5 passages\\n+ sources"];
          file -> load -> split -> emb -> db; q -> qemb -> db -> res;
        }""")

    st.subheader("1. Document ingestion")
    st.write("`pypdf` extracts the text of each PDF page, so every chunk remembers its "
             "page number. TXT files are read as one block. Numbered headings such as "
             "*4.2 Severity Levels* are detected and stored as section metadata.")
    st.code(inspect.getsource(document_loader.extract_pages), language="python")

    st.subheader("2. Chunking")
    st.write("Embedding models read a limited number of tokens: all-MiniLM-L6-v2 cuts "
             "input off at 256 tokens. Documents are therefore split into chunks of "
             "about 200 tokens, measured with the model's own tokenizer. Neighbouring "
             "chunks share 40 tokens so that a sentence cut at a boundary still appears "
             "whole in one chunk. The recursive splitter tries paragraph breaks first, "
             "then lines, sentences and words.")
    st.code(inspect.getsource(document_loader.make_splitter), language="python")

    st.subheader("3. Embeddings")
    st.write("Each chunk becomes a vector of 384 numbers that captures its meaning. "
             "Texts about the same topic get vectors that point in similar directions, "
             "even when they use different words, such as *'someone steals my computer'* "
             "and *'lost or stolen devices'*.")
    st.code(inspect.getsource(embeddings.embed_texts), language="python")

    st.subheader("4. Vector collections, metadata and persistent storage")
    st.write("A ChromaDB **collection** is like a table. Every record holds an ID, a "
             "vector, the original text, and **metadata** (source file, page, section, "
             "token count, file hash). `PersistentClient` writes everything to the "
             "`chroma_db/` folder, so the data survives restarts. The file hash is used "
             "to skip files that were already ingested.")
    st.code(inspect.getsource(vs.get_collection), language="python")

    st.subheader("5. Similarity search")
    st.write("The question is embedded with the same model, and ChromaDB finds the "
             "stored vectors with the smallest **cosine distance** (1 − cosine "
             "similarity). Cosine compares the angle between vectors and ignores their "
             "length. ChromaDB uses an HNSW index, which finds near neighbours quickly "
             "without comparing against every vector.")
    st.code(inspect.getsource(vs.search), language="python")

    st.subheader("6. From retrieval to RAG")
    st.write("Retrieval-Augmented Generation (RAG) adds one step to this pipeline: the "
             "retrieved passages are placed in a prompt and a large language model writes "
             "an answer grounded in them, citing the sources. The quality of a RAG answer "
             "depends heavily on this retrieval step, because the model can only use the "
             "passages it is given. KnowledgeLens stops at retrieval on purpose and shows "
             "the raw evidence.")
