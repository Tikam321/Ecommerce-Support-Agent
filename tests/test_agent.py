import json
import pytest
from pathlib import Path

TEST_DIR = Path(__file__).parent
print(f"the parent folder name {TEST_DIR}")

DATASET_PATH = TEST_DIR / "eval_dataset.json"

def load_dataset():
    with open(DATASET_PATH) as f:
        return json.load(f)

@pytest.fixture
def agent():
    from agent.agent import build_agent
    return build_agent()


def test_health():
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "case",
    load_dataset(),
    ids=lambda c: c["category"] + ": " + c["query"][:40],
)
def test_agent_response(agent, case):
    response = agent.run(case["query"])

    if case["should_fallback"]:
        assert any(phrase in response.lower() for phrase in [
            "don't have", "not found", "couldn't find",
            "no information", "can't find", "unable",
            "human agent", "connect you", "ticket"
        ]), f"Expected fallback response, got: {response}"
    else:
        for keyword in case["expected_keywords"]:
            assert keyword.lower() in response.lower(), (
                f"Missing keyword '{keyword}' in response: {response}"
            )
