from langchain.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from pathlib import Path
from rag.ingest import ingest_documents

CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"

def ensure_chroma():
    if not CHROMA_PATH.exists():
        print("ChromaDB not found — ingesting knowledge base...")
        ingest_documents()
        
@tool
def search_knowledge_base(query: str) -> str:
    """Use this to answer questions about policies, FAQs, shipping, returns, warranties, and any general product information. Check this FIRST before escalating. Do NOT use this for order-specific lookups."""
    ensure_chroma()
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings
    )
    results = vectorstore.similarity_search_with_relevance_scores(query, k=3)

    if not results:
        return "No relevant information found in the knowledge base."
    relevant = [doc for doc,score in results if score >= 0.5]
    if not relevant:
      return "I couldn't find relevant information on that topic."
    return "\n\n".join([doc.page_content for doc in relevant])

@tool
def lookup_order(order_id: str) -> str:
    """Use this to look up the status, delivery date, or tracking of a customer order. Input must be the order ID number only (e.g. '4521'). Do NOT use this for policy questions about returns or shipping timelines."""
    mock_orders = {
        "4521": {"status": "Shipped", "expected": "July 3, 2026", "date": "June 25, 2026"},
        "1234": {"status": "Delivered", "expected": "N/A", "date": "June 10, 2026"},
        "9999": {"status": "Processing", "expected": "July 8, 2026", "date": "June 30, 2026"},
    }
    order = mock_orders.get(order_id.strip())
    if not order:
        return f"Order #{order_id} not found. Please check the order number."
    return (
        f"Order #{order_id}: Status = {order['status']}, "
        f"Order date = {order['date']}, "
        f"Expected delivery = {order['expected']}"
    )

@tool
def escalate_to_human(reason: str) -> str:
    """Use this ONLY as a last resort. Before escalating, ALWAYS try search_knowledge_base and lookup_order first. Escalate when the customer is frustrated, the question is too complex, or you are not confident despite having checked your available tools."""
    print(f"[ESCALATION] Reason: {reason}")
    return (
        "I've flagged this conversation for our support team. "
        "A human agent will reach out within 2 business hours. "
        "Your ticket ID is #SUP-" + str(hash(reason))[-4:] + "."
    )

tools = [search_knowledge_base, lookup_order, escalate_to_human]
