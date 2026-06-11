import psycopg2
from google import genai
from google.genai import types  # <--- Added this to handle configuration properties

# Setup Gemini Client
GEMINI_API_KEY = "your api key"
client = genai.Client(api_key=GEMINI_API_KEY)

# Connect to PostgreSQL
conn = psycopg2.connect(
    dbname="mydb",
    user="postgres",
    password="YOUR_DATABASE_PASSWORD_HERE", 
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

def add_document(title, content):
    # Pass the config to truncate the vector size cleanly down to 768
    response = client.models.embed_content(
        model="gemini-embedding-001", 
        contents=content,
        config=types.EmbedContentConfig(output_dimensionality=768) # <--- Added this line!
    )
    vector = response.embeddings[0].values
    
    # Insert text and its real embedding into PostgreSQL
    sql = "INSERT INTO document_chunks (title, content, embedding) VALUES (%s, %s, %s);"
    cursor.execute(sql, (title, content, vector))
    print(f"Successfully added: {title}")

try:
    # Seed your database with real vector knowledge chunks
    add_document('Office WiFi', 'The visitor WiFi password is "Welcome!2026".')
    add_document('Leave Policy', 'Employees get 20 days of paid annual leave.')
    add_document('Cafeteria Hours', 'Lunch is served from 12 PM to 2 PM.')
    
    conn.commit()
finally:
    cursor.close()
    conn.close()