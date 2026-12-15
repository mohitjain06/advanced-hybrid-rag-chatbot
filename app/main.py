from fastapi import FastAPI
from pydantic import BaseModel
import ollama
from chatbot import initialize_rag, answer_question
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_system = initialize_rag("RAG_training.pdf")
    app.state.chat_history = []

    yield

app = FastAPI(
    title="Advanced Hybrid RAG Chatbot",
    description="Document-based AI Question Answering API",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
def home():
    return{"message":"Advanced RAG API is running" }

@app.get("/health")
def health_check():
    return{"status":"healthy"}

class ChatRequest(BaseModel):
    question : str

@app.post("/chat")
def chat(request: ChatRequest):

    result = answer_question(
        request.question,
        app.state.rag_system,
        app.state.chat_history
    )

    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"]
    }
