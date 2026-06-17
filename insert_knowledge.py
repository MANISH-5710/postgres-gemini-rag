import os

import psycopg2
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg2 import register_vector

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

load_dotenv()


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set the {name} environment variable before running this script.")
    return value


client = genai.Client(api_key=required_env("GEMINI_API_KEY"))

conn = psycopg2.connect(
    dbname=os.environ.get("POSTGRES_DB", "mydb"),
    user=os.environ.get("POSTGRES_USER", "postgres"),
    password=required_env("POSTGRES_PASSWORD"),
    host=os.environ.get("POSTGRES_HOST", "localhost"),
    port=os.environ.get("POSTGRES_PORT", "5432"),
)
cursor = conn.cursor()


def ensure_table():
    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cursor.execute(
        f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id SERIAL PRIMARY KEY,
            title VARCHAR(255) NOT NULL,
            content TEXT NOT NULL,
            embedding VECTOR({EMBEDDING_DIMENSIONS}) NOT NULL
        );
        """
    )


def add_document(title, content):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=content,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS),
    )
    vector = Vector(response.embeddings[0].values)

    cursor.execute("DELETE FROM document_chunks WHERE title = %s;", (title,))
    cursor.execute(
        "INSERT INTO document_chunks (title, content, embedding) VALUES (%s, %s, %s);",
        (title, content, vector),
    )
    print(f"Upserted: {title}")


try:
    ensure_table()
    register_vector(conn)
    add_document('Office WiFi', 'The visitor WiFi password is "Welcome!2026".')
    add_document('Leave Policy', 'Employees get 20 days of paid annual leave.')
    add_document('Cafeteria Hours', 'Lunch is served from 12 PM to 2 PM.')

    conn.commit()
finally:
    cursor.close()
    conn.close()
