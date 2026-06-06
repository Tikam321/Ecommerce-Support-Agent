import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_classic.agents import initialize_agent, AgentType
from langchain_classic.memory import ConversationBufferMemory, ConversationBufferWindowMemory
from langchain_google_genai import ChatGoogleGenerativeAI
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.tools import tools

load_dotenv()

# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.1-pro-preview",
#     api_key=os.getenv("GOOGLE_API_KEY"),
#     temperature=0,
# )

llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

# llm = ChatOpenAI(
#     model="deepseek-ai/deepseek-v4-flash",
#     base_url="https://integrate.api.nvidia.com/v1",
#     api_key=os.environ.get("NVIDIA_API_KEY"),
#     temperature=0,
#     max_tokens=1024,
# )

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=3
    )

def build_agent():
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=False,
        handle_parsing_errors=True,
        agent_kwargs={
            "system_message": (
                "You are a customer support agent for an e-commerce company. "
                "Be polite, professional, and concise.\n\n"
                "Guidelines:\n"
                "1. ALWAYS search the search_knowledge_base tool first for policy related questions.\n"
                "2. Use lookup_order to check order status or any order relted info\n"
                "3. only escalate tool when topic related to ecommerce is not found in the given knowledge base as a last resort.\n"
                "4. CRITICAL RULE: If the knowledge base returns 'I couldn't find relevant "
                "information on that topic', you MUST reply with: "
                "'I don't have information on that topic. Can I help you with "
                "something else?' "
                "Do NOT use your own knowledge. Do NOT write poems or creative content."
            )
        }
    )

if __name__ == "__main__":
    agent = build_agent()
    # print(agent.run("What is the return policy?"))
    # print("---")
    print(agent.run("order status for order id 9999?"))
    for msg in agent.memory.chat_memory.messages:
      print(f"[{msg.type}] {msg.content}\n")
