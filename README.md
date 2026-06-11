# PostgreSQL (pgvector) RAG Pipeline with Gemini

A robust Retrieval-Augmented Generation (RAG) pipeline that uses **PostgreSQL** as a vector database to store document knowledge and **Gemini** to embed and answer queries. 

Unlike memory-based vector stores, this setup persists your knowledge chunks directly into PostgreSQL, making it scalable for production-like environments.

## Features

* **Persistent Vector Storage:** Utilizes PostgreSQL with the `pgvector` extension to handle vector similarity searches.
* **Dimensionality Reduction:** Cleanly truncates Gemini embeddings to 768 dimensions using `EmbedContentConfig` to optimize storage and performance.
* **Cosine Distance Matching:** Uses the `pgvector` cosine operator (`<=>`) to reliably find the best matching context for any user query.
* **Context-Bound Answers:** Feeds the exact retrieved database matching text to `gemini-2.5-flash` to eliminate AI hallucinations.

## Prerequisites

Before running the scripts, make sure you have:
* Python 3.8+
* A running **PostgreSQL** instance with the `pgvector` extension installed.
* A valid **Google Gemini API Key**.

### PostgreSQL Database Setup
Log into your PostgreSQL instance (via `psql` or pgAdmin) and run the following queries to enable the vector extension and create your table:

```sql
-- 1. Enable the pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create a table tailored for 768-dimension Gemini embeddings
CREATE TABLE document_chunks (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255),
    content TEXT,
    embedding VECTOR(768)
);



Installation
Make sure your Python virtual environment (.venv-1) is activated.

Install the necessary libraries:

Bash
pip install psycopg2-binary google-genai
Setup & Configuration
API Key Setup: Update the GEMINI_API_KEY placeholder variable in both scripts with your actual Gemini API key.

Database Credentials: Modify the psycopg2.connect() parameters (dbname, user, password, host, port) to match your local PostgreSQL configuration.

How to Use
The pipeline operates in two distinct phases:

Phase 1: Ingestion (Seeding the Database)
Run the script to generate embeddings for your knowledge base and save them into PostgreSQL:

Bash
python insert_knowledge.py
Expected Output:

Plaintext
Successfully added: Office WiFi
Successfully added: Leave Policy
Successfully added: Cafeteria Hours
Phase 2: Querying (Running the RAG Pipeline)
Run the main script to ask questions against your database. The script converts your question into a vector, queries PostgreSQL for the nearest text block using cosine distance, and passes it to Gemini for a grounded answer.

Bash
python ragpost.py
Expected Output:

Plaintext
User Question: What is the password to log into the visitor internet?
Retrieved Source: Office WiFi
Gemini Answer: The visitor WiFi password is "Welcome!2026".
Architecture Flow
Document Embedding: Input text is sent to gemini-embedding-001, returning a 768-dimensional array.

SQL Storage: The array is injected directly into a VECTOR(768) typed column.

Semantic Querying: The user question embedding is evaluated against the database using ORDER BY embedding <=> %s::vector LIMIT 1.

Generation: The text from the closest matching record fills the LLM prompt context slot.