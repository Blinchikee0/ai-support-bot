from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import Assistant
from .knowledge import KnowledgeBase

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="AI Support Bot")
assistant = Assistant(KnowledgeBase.from_folder(ROOT / "knowledge"))
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Message] = []


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.post("/api/chat")
def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.history if m.role in ("user", "assistant")]
    return assistant.answer(req.message, history)


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(assistant.kb.chunks), "llm": assistant.llm is not None}
