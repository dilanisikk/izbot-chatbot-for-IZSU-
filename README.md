# izbot – Internal Chatbot for İZSU

A chatbot for internal institutional use, developed during my internship at **İZSU** (İzmir Water and Sewerage Administration). It uses a **hybrid architecture** that combines **Retrieval-Augmented Generation (RAG)** over institutional documents with **Text-to-SQL** over a relational database, so it can answer both document-based questions and data questions.

<p align="center">
  <img width="1280" height="581" alt="image" src="https://github.com/user-attachments/assets/83f90e76-ff38-4b81-8f1b-be5a375696f7" />

  <img width="800" alt="izbot screenshot" src="https://github.com/user-attachments/assets/31e26b7c-9f4b-4f82-a912-1ffbb39d3a8b" />
</p>

## Why a hybrid architecture?

Staff questions at a water utility fall into two very different groups:

| Question type | Example | Best source |
|---|---|---|
| **Document questions** | *"What does the regulation say about late payment?"* | Regulations, contracts, reports, announcements → **RAG** |
| **Data questions** | *"What was this customer's total bill last month?"* | Customer, consumption and invoice tables → **Text-to-SQL** |

A pure RAG system cannot reliably answer numerical questions over tables, and a pure SQL system cannot answer questions about documents. izbot uses a **router (intent classifier)** that sends each question to the right engine.

## Architecture

```
                        ┌──────────────────────┐
   User question  ───►  │  Router (intent      │
                        │  classifier)         │
                        └─────────┬────────────┘
                     document     │      data
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
     ┌───────────────────────┐        ┌───────────────────────┐
     │  RAG engine            │        │  Text-to-SQL engine    │
     │  BGE-M3 dense + sparse │        │  LLM → SQL query       │
     │  hybrid search         │        │                        │
     │  in Qdrant             │        │  PostgreSQL            │
     └───────────┬───────────┘        └───────────┬───────────┘
                 └────────────────┬────────────────┘
                                  ▼
                     LLM (Ollama) generates the answer
                                  ▼
                          Streamlit chat UI
```

## Tech stack

| Layer | Technology |
|---|---|
| Vector database | **Qdrant** (dense + sparse named vectors) |
| Relational database | **PostgreSQL** |
| Embeddings | **BGE-M3** (FlagEmbedding): 1024-dim dense + sparse vectors from a single model |
| LLM | **Ollama** on a remote server *(model: [MODEL NAME])* |
| Chunking | tiktoken (`cl100k_base`), ~400-token chunks |
| Configuration / logging | pydantic-settings, centralized logging |
| Interface | **Streamlit** |
| Infrastructure | Docker Compose |
| Language | Python |

## Document ingestion pipeline

<p align="center">
  <img width="800" alt="izbot screenshot" src="https://github.com/user-attachments/assets/230dc09c-3e6c-4d39-b3f9-0e00fd6a7ec4" />
</p>

1. **Collection:** 150 real İZSU documents in 10 categories (contracts, laws, announcements, reports, plans, FAQs, corporate, financial structure, policies, programs). The category is read from the file name prefix.
2. **Validation:** `check_documents.py` flags corrupt, encrypted or scanned (image-only) PDFs, with a 15-second timeout per file (`ThreadPoolExecutor`), so a single broken file cannot block the pipeline. 136 documents passed.
3. **Loading and chunking:** `ingestion/loader.py` reads `.docx` and `.pdf` files; `ingestion/chunker.py` splits them into token-based chunks → **37,778 chunks**, ~334 tokens on average.
4. **Embedding and upload:** BGE-M3 produces **both dense and sparse embeddings in one call**, uploaded to Qdrant in batches for hybrid (semantic + keyword) search.
5. **Resilience:** a chunk cache (`chunks_cache.json`), batch checkpointing (`embed_progress.json`) and a gap-fill step that scans Qdrant and re-uploads any missing chunks, so a long embedding run can be interrupted and resumed safely.

## Database

A relational schema for customer data, with foreign keys (`ON DELETE CASCADE`) and indexes:

- `musteriler` (customers)
- `adresler` (addresses, 1:N with customers)
- `su_tuketimi` (water consumption / meter readings)
- `faturalar` (invoices)

The database is filled with **synthetic data** (`generate_data.py`, Faker `tr_TR`): 500 customers and 12,000 consumption and invoice records over 24 months, with seasonal consumption patterns and outliers. Invoice amounts follow İZSU's billing logic: **tiered water pricing**, wastewater fee, **VAT (1% water / 10% wastewater)** and late payment charges. No real customer data is used.

<p align="center">
  <img width="800" alt="izbot screenshot" src="https://github.com/user-attachments/assets/dccd5cf7-7851-4f02-99c1-0e7a68d2c205" />
</p>

## Project structure

```
rag-app/
├── app.py                 # Streamlit chat interface
├── config.py              # pydantic-settings configuration
├── logging_config.py      # centralized logging
├── docker-compose.yml     # PostgreSQL + Qdrant
├── init-db/               # database schema (init.sql)
├── data_generation/       # synthetic customer / invoice data
├── db/                    # database connection
├── ingestion/             # document loading, chunking, embedding, upload
├── retrieval/             # hybrid search over Qdrant
├── sql_engine/            # Text-to-SQL
├── router/                # intent classifier
└── requirements.txt
```

## Getting started

```bash
# 1. Start PostgreSQL and Qdrant
docker compose up -d

# 2. Create the environment
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env         # then fill in the settings

# 3. Generate the synthetic database
python -m data_generation.generate_data

# 4. Ingest documents (put them in documents/ first)
python -m ingestion.embed_and_upload

# 5. Run the chatbot
streamlit run app.py
```

All scripts are run as modules (`python -m ...`) from the project root.

## Known limitations

- **PDF tables:** text extraction with `pypdf` flattens tables, so row/column relationships are lost.
- **Encoding:** some PDFs have a Turkish "İ" character encoding issue in the extracted text.
- **Documents not included:** the İZSU documents used for ingestion are institutional material and are not part of this repository. *[edit if this is not the case]*

## Development notes

- The first embedding approach used the Gemini API, but its free-tier rate limits stopped the upload after a few hundred chunks. The pipeline was rebuilt to run **fully locally with BGE-M3**, which removed the API dependency and cost.
- Paid APIs (e.g. OpenAI) were avoided by design, to keep the system free to run and the data inside the institution.
