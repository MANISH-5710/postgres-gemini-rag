import os

import psycopg2
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg2 import register_vector

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash"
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
register_vector(conn)
cursor = conn.cursor()


def get_gemini_embedding(text: str):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS),
    )
    return Vector(response.embeddings[0].values)


def run_rag_pipeline(user_question: str):
    print(f"\nUser Question: {user_question}")

    # Step A: Convert the user's question into vector numbers using Gemini
    question_vector = get_gemini_embedding(user_question)

    # Step B: Query PostgreSQL to find the closest document text
    search_query = """
        SELECT title, content 
        FROM document_chunks 
        ORDER BY embedding <=> %s::vector 
        LIMIT 1;
    """
    cursor.execute(search_query, (question_vector,))
    row = cursor.fetchone()

    if not row:
        print("No context found in database.")
        return

    matched_title, matched_content = row[0], row[1]
    print(f"Retrieved Source: {matched_title}")

    # Step C: Send the retrieved text to Gemini's LLM to formulate an answer
    prompt = f"""
    You are a helpful assistant. Answer the question using ONLY the provided context.
    If you don't know the answer based on the context, say you don't know.

    Context: {matched_content}
    Question: {user_question}
    """

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )

    print(f"Gemini Answer: {response.text}")


try:
    run_rag_pipeline("What is the password to log into the visitor internet?")
finally:
    cursor.close()
    conn.close()
