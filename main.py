from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent.agent import build_agent
import time
from collections import defaultdict
from fastapi import HTTPException
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
rate_limit = defaultdict(list)

sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    now = time.time()
    window = 60
    max_requests = 20
    rate_limit[request.session_id] = [
        t for t in rate_limit[request.session_id] if t > now - window
    ]
    if len(rate_limit[request.session_id]) > max_requests:
        raise HTTPException(status_code=429, detail="Too many requests")
    rate_limit[request.session_id].append(now)
    
    if request.session_id not in sessions:
        sessions[request.session_id] = build_agent()
    agent = sessions[request.session_id]
    response = agent.run(request.message)
    return {"response": response}

@app.get("/health")
def health():
    return {"status": "ok"}
