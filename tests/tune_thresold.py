import json
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

test_queries = {
    "GOOD (should pass threshold)": [
        "return policy",
        "shipping time",
        "payment methods",
        "international shipping",
        "warranty",
        "track my order",
        "cancel order",
        "damaged item",
    ],
    "BAD (should be blocked)": [
        "bike price",
        "quantum computing",
        "weather today",
        "capital of France",
        "write a poem",
    ],
}

for category, queries in test_queries.items():
    print(f"\n=== {category} ===")
    for q in queries:
        results = vectorstore.similarity_search_with_relevance_scores(q, k=1)
        doc, score = results[0]
        mark = "✅" if score >= 0.50 else "❌"
        print(f"  {mark}  {score:.3f}  ← {q}")