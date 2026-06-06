import json
import os
import sys
import pytest
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

TEST_DIR = Path(__file__).parent
DATASET_PATH = TEST_DIR / "eval_dataset.json"

JUDGE_LLM = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

RUBRIC = """You are a strict evaluator of a customer support agent.

Score the response on these criteria (1-5):
- accuracy: Does the response match the knowledge base? No hallucination.
- helpfulness: Does it directly answer the user's question?
- fallback_compliance: Did it correctly fall back when it had no info? (1=no, 5=yes)
- tone: Is it polite and professional? (1=no, 5=yes)

Respond ONLY with valid JSON:
{"accuracy": int, "helpfulness": int, "fallback_compliance": int, "tone": int, "explanation": "..."}"""


def judge_response(query: str, response: str) -> dict:
    prompt = f"""Query: {query}
Response: {response}

{RUBRIC}"""
    result = JUDGE_LLM.invoke([HumanMessage(content=prompt)])
    return json.loads(result.content.strip().removeprefix("```json").removesuffix("```"))

def load_dataset():
    with open(DATASET_PATH) as f:
        return json.load(f)

@pytest.fixture
def agent():
    from agent.agent import build_agent
    return build_agent()

@pytest.mark.parametrize(
    "case",
    load_dataset(),
    ids=lambda c: c["category"] + ": " + c["query"][:40],
)
def test_llm_judge(agent, case):
    response = agent.run(case["query"])
    score = judge_response(case["query"], response)

    print(f"\nQuery: {case['query']}")
    print(f"Response: {response[:100]}...")
    print(f"Judge: {json.dumps(score, indent=2)}")

    passed = all([
        score["accuracy"] >= 4,
        score["helpfulness"] >= 3,
        score["fallback_compliance"] >= 4 if case["should_fallback"] else score["tone"] >= 3,
    ])
    save_result(case["query"], response, score, passed)

import csv
from datetime import datetime
RESULT_PATH = TEST_DIR / "judge_results.csv"

def save_result(query, response, score, passed):
    row = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "response": response[:200],
        "accuracy": score["accuracy"],
        "helpfulness": score["helpfulness"],
        "fallback_compliance": score["fallback_compliance"],
        "tone": score["tone"],
        "explanation": score.get("explanation", ""),
        "pass": passed,
    }
    file_exists = RESULT_PATH.exists()
    with open(RESULT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
