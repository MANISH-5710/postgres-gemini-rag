import os
import psycopg2
from google import genai
from google.genai import types

# 1. Setup Gemini Client (Replace with your actual API key)
GEMINI_API_KEY = "your api key"
client = genai.Client(api_key=GEMINI_API_KEY)

# 2. Connect to your PostgreSQL database
conn = psycopg2.connect(
    dbname="mydb",
    user="postgres",
    password="YOUR_DATABASE_PASSWORD_HERE", # Put your pgAdmin login password here
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

def get_gemini_embedding(text: str):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768) # <--- Add here too!
    )
    return response.embeddings[0].values

def run_rag_pipeline(user_question: str):
    print(f"\nUser Question: {user_question}")
    
    # Step A: Convert the user's question into vector numbers using Gemini
    question_vector = get_gemini_embedding(user_question)
    
    # Step B: Query PostgreSQL to find the closest document text
    # Note: We use <=> for cosine distance, which works beautifully with text-embedding-004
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
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    print(f"Gemini Answer: {response.text}")

# --- Test the RAG system ---
try:
    run_rag_pipeline("What is the password to log into the visitor internet?")
finally:
    cursor.close()
    conn.close()