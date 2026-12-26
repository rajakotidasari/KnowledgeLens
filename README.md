# 🔎 KnowledgeLens AI – Enterprise Document Search Engine

KnowledgeLens AI takes in PDF and TXT documents, splits them into chunks, embeds each chunk with an open-source model and stores the result in a **persistent ChromaDB** vector database. You can then ask questions in plain language and get back the five most relevant passages, each with its source file, page, section and similarity score.

Everything runs locally and for free. It uses no paid APIs and no LLM: it retrieves passages, it doesn't generate answers.

> The sample documents in `data/` are **synthetic**. Altora Dynamics is a fictional company.

## Business problem

Engineers and other employees lose time digging through manuals, policies and runbooks. Keyword search only works if you already know the exact term the author used. People ask *"what if someone steals my laptop?"*, while the policy is titled *"Lost or Stolen Devices"*. KnowledgeLens matches questions to passages by meaning instead.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        F[PDF / TXT upload] --> L[document_loader.py<br/>pypdf text + page numbers<br/>section headings]
        L --> S[RecursiveCharacterTextSplitter<br/>200 tokens, 40 overlap]
        S --> E[embeddings.py<br/>all-MiniLM-L6-v2<br/>384-d, normalized]
        E --> DB[(ChromaDB PersistentClient<br/>cosine distance<br/>chroma_db/)]
    end
    subgraph Retrieval
        Q[Natural-language question] --> QE[Same embedding model]
        QE --> DB
        DB --> R[Top 5 chunks<br/>text + source + page + section + similarity]
    end
    R -. future step .-> LLM[LLM answer generation = RAG]
```

| File | Purpose |
|---|---|
| [app.py](app.py) | Streamlit UI with four tabs: **Ingest**, **Search**, **Vector DB** inspection, **How It Works** |
| [document_loader.py](document_loader.py) | PDF/TXT text extraction, section detection, token-based chunking, file hashing |
| [embeddings.py](embeddings.py) | Loads all-MiniLM-L6-v2 and produces 384-dimensional vectors |
| [vector_store.py](vector_store.py) | ChromaDB collection (cosine), ingestion with duplicate check, search, inspection |
| [sample_searches.py](sample_searches.py) | Command-line ingestion and sample searches; used to verify persistence |
| [data/](data/) | Sample documents: `altora_engineering_handbook.pdf` and `it_service_desk_faq.txt` |

## Tech stack

Python 3.11 · Streamlit · pypdf · LangChain text splitters · Sentence Transformers (`all-MiniLM-L6-v2`) · ChromaDB

## Setup (Windows PowerShell)

```powershell
cd KnowledgeLens

# Create and activate a virtual environment (Python 3.11)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install -r requirements.txt

# Start the app (http://localhost:8501)
streamlit run app.py
```

In the app, open **Ingest** and click **Ingest sample documents**, then go to **Search**.

From the command line instead:

```powershell
python sample_searches.py --ingest   # ingest data/ (duplicates skipped) and run sample searches
python sample_searches.py            # search only, reading the database from disk
```

The first run downloads the model (~90 MB) from Hugging Face. After that it runs offline.

## Sample documents

| File | Size | Content |
|---|---|---|
| `altora_engineering_handbook.pdf` | **46.7 KB**, 24 pages, ~8,900 words | 15 chapters: security policy, access management, incident management, change management, deployments, infrastructure, databases, monitoring, remote work, travel and expenses, leave, privacy, procurement, glossary |
| `it_service_desk_faq.txt` | 3.8 KB | Short IT help-desk FAQ, included to demonstrate TXT ingestion |

The brief targeted 512 KB to 1 MB. The handbook is smaller because it contains only distinct, written content with no repeated filler. Making it bigger would have meant padding it.

## How it works

### 1. Document ingestion
`pypdf` extracts text page by page, so every chunk keeps its **page number**. TXT files have no pages and are read as one block. Numbered headings such as `4.2 Severity Levels` are detected with a regular expression and stored as **section** metadata.

```python
if suffix == ".pdf":
    reader = PdfReader(io.BytesIO(data))
    pages = [{"page": i, "text": page.extract_text() or ""}
             for i, page in enumerate(reader.pages, start=1)]
```

### 2. Chunking
An embedding model only reads a limited number of tokens. all-MiniLM-L6-v2 silently cuts input off after **256 tokens**. So the text is split into chunks of about **200 tokens with 40 tokens of overlap**, measured with the model's own tokenizer. The overlap means a sentence cut at a chunk boundary still appears whole in one of the two chunks. The recursive splitter tries paragraph breaks first, then line breaks, sentences, words and finally single characters.

```python
RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer, chunk_size=200, chunk_overlap=40,
    separators=["\n\n", "\n", ". ", " ", ""])
```

Before storing anything, `ingest_document` checks every chunk's token count against the model limit. On the sample handbook, chunks range from 32 to 202 tokens (average 171), all within the 256 limit.

A 200-token chunk can span the end of one section and the start of the next. The `section` metadata therefore lists every section a chunk touches, for example `5.5 Change Freeze Periods | 5.6 Change Windows`.

### 3. Embeddings
Each chunk becomes a vector of **384 numbers** that represents its meaning. Texts about the same topic produce vectors that point in similar directions, even with different wording. The vectors are normalized to length 1.

```python
model.encode(texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
```

### 4. Vector collections, metadata and persistent storage
A ChromaDB **collection** works like a table. Each record has an **ID**, a **vector**, the original **text** and **metadata**:

```python
{"source": "altora_engineering_handbook.pdf", "page": 21,
 "section": "12.3 Sick Leave | 12.4 Parental Leave | 12.5 Other Leave",
 "doc_hash": "6ebd03f750c0c6b0...", "chunk_index": 65, "token_count": 202}
# ID: "6ebd03f750c0-0065" (actual stored record)
```

`PersistentClient` saves the collection to the `chroma_db/` folder, so it survives restarts. Cosine distance is set when the collection is created:

```python
client = chromadb.PersistentClient(path=str(path))
client.get_or_create_collection(
    name="enterprise_docs",
    configuration={"hnsw": {"space": "cosine"}},
    embedding_function=None)  # we supply our own embeddings
```

**Duplicate prevention:** each file is identified by the SHA-256 hash of its bytes. If any stored chunk already has that `doc_hash`, ingestion is skipped, even when the same file is uploaded under a different name. Chunk IDs are derived from the hash too (`6ebd03f750c0-0042`).

### 5. Similarity search
The question is embedded with the same model. ChromaDB returns the stored vectors with the smallest **cosine distance**, and the app shows **similarity = 1 − distance**. Cosine compares the angle between vectors and ignores their length. ChromaDB uses an **HNSW** index, a graph structure that finds near neighbours without comparing the query to every stored vector.

### 6. How this becomes RAG
Retrieval-Augmented Generation adds one step: the top passages are inserted into a prompt, and an LLM writes an answer grounded in them, citing the sources. The answer can only be as good as the passages it's given, so this retrieval pipeline is the foundation of any RAG system. KnowledgeLens stops at retrieval on purpose and shows the raw evidence.

## Verified results

All numbers below come from actual runs on a Windows laptop CPU.

### Ingestion

| Document | Chunks | Pages | Chunk time | Embed time | Store time |
|---|---|---|---|---|---|
| altora_engineering_handbook.pdf | 76 | 24 | 0.42 s | 2.90 s | 0.21 s |
| it_service_desk_faq.txt | 5 | – | 0.01 s | 0.16 s | 0.04 s |

81 chunks in total; the `chroma_db/` folder is 1.47 MB on disk.

### Persistence and duplicate check
I ran `sample_searches.py` as three separate Python processes:

1. Fresh database, `--ingest`: `Chunks already on disk at startup: 0`, then both files were ingested (81 chunks).
2. New process, `--ingest` again: `Chunks already on disk at startup: 81`, and both files reported `skipped (already ingested)`.
3. New process, search only: `Chunks already on disk at startup: 81`, and all searches returned results without any ingestion.

The Streamlit app showed the same 81 chunks right after starting.

### Sample searches
"Answer rank" is the rank of the first returned chunk whose text actually contains the answer. I checked it by searching the chunk text for the answer sentence.

| Question | Top result (similarity) | Answer rank |
|---|---|---|
| How much time off do new parents get? | Handbook p.21, 12.4 Parental Leave (0.5547) | **1** |
| Why does my login keep getting blocked? | FAQ, 1.2 Why does my account keep locking? (0.4740) | **1** |
| How long do I have to hand in my travel receipts? | Handbook p.22, 13.2 Retention Periods (0.5170) | 2 (11.4 Submitting Expense Claims, 0.4449) |
| How fast do we have to react when the whole product is down? | Handbook p.10, 5.5 Change Freeze Periods (0.2714) | 2 (4.3 Response Time Targets, 0.2371) |
| What should I do if someone steals my work computer? | Handbook p.19, 10.3 Company Laptops (0.4734) | 3 (10.4 Lost or Stolen Devices, 0.4143) |
| Can we deploy to production over the Christmas holidays? | Handbook p.12, 6.3 Deployment Pipeline (0.3176) | 4 (5.5 Change Freeze Periods, 0.2422) |

The answer was in the top 5 for **6 of 6** questions and at rank 1 for **2 of 6**. Latency per search was about **16–40 ms** to embed the question and **3–4 ms** for the ChromaDB query.

These results show both the strength and the limits of pure semantic retrieval:
- "steals my work computer" found *Lost or Stolen Devices* with no exact wording in common.
- "travel receipts" ranked a passage about keeping *financial records* above the expense-claims rule, because "receipts" and "records" are close in meaning.
- "whole product is down" scored low across the board (0.27 at best). The model doesn't link that phrase strongly to "SEV1 … acknowledge the page within 5 minutes".

## Limitations

- **Small general-purpose model.** all-MiniLM-L6-v2 is fast but sometimes misses domain-specific phrasing (see above). Larger or domain-tuned models usually retrieve better.
- **Chunks mix topics.** A 200-token chunk often spans two short sections, which blurs its embedding.
- **No keyword component.** Exact terms such as "SEV1" or "AGPL" may rank better with hybrid (keyword + vector) search.
- **Text-only PDFs.** Scanned PDFs need OCR, and tables or images aren't interpreted.
- **Simple section detection.** It relies on numbered headings like `4.2 Title`.
- **Small synthetic corpus.** The results show the pipeline working; they don't measure production accuracy.

## Enterprise use cases

- Policy and HR handbook search for employees
- Searching runbooks and postmortems during incidents
- IT help-desk self-service
- Onboarding assistants for engineering documentation
- The retrieval layer for a future RAG chatbot

## Next steps

Hybrid search, re-ranking with a cross-encoder, a labeled evaluation set (Hit Rate@K, MRR), heading-aware chunking, metadata filters (by document or section), and an LLM answer step with citations (RAG).

## License

Provided for educational and portfolio purposes.
