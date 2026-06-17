# PostgreSQL pgvector RAG Pipeline with Gemini

A small Retrieval-Augmented Generation (RAG) example that stores document chunks in PostgreSQL with `pgvector`, embeds text with Gemini, and answers questions using the closest matching chunk as context.

## Features

* Persistent vector storage in PostgreSQL.
* Gemini embeddings reduced to 768 dimensions with `EmbedContentConfig`.
* Cosine-distance retrieval with the pgvector `<=>` operator.
* Context-bound answers from `gemini-2.5-flash`.
* Idempotent seed data insertion by replacing chunks with the same title.

## Prerequisites

* Python 3.8+
* PostgreSQL with the `pgvector` extension available
* A Gemini API key

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` or set these environment variables in your shell:

```bash
GEMINI_API_KEY=your-gemini-api-key
POSTGRES_DB=mydb
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your-postgres-password
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
```

## Database Setup

The ingestion script creates the extension and table if they do not exist:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL
);
```

## Usage

Seed the database:

```bash
python insert_knowledge.py
```

Expected output:

```text
Upserted: Office WiFi
Upserted: Leave Policy
Upserted: Cafeteria Hours
```

Run the RAG query:

```bash
python ragpost.py
```

Expected output:

```text
User Question: What is the password to log into the visitor internet?
Retrieved Source: Office WiFi
Gemini Answer: The visitor WiFi password is "Welcome!2026".
```

## Architecture Flow

1. Input text is sent to `gemini-embedding-001`.
2. The embedding is stored in a `VECTOR(768)` column.
3. The question embedding is compared with stored embeddings using `ORDER BY embedding <=> %s::vector LIMIT 1`.
4. The closest chunk is sent to Gemini as the answer context.
