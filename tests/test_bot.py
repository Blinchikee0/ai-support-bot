from fastapi.testclient import TestClient

from app.assistant import FALLBACK_NO_MATCH, Assistant
from app.knowledge import KnowledgeBase, split_markdown
from app.main import ROOT, app

KB = KnowledgeBase.from_folder(ROOT / "knowledge")


def top_title(question: str) -> str:
    return KB.search(question)[0][1].title


def test_sections_become_chunks():
    chunks = split_markdown("x", "# Title\n\nintro\n\n## A\none\n\n## B\ntwo")
    assert [c.title for c in chunks] == ["x", "A", "B"]


def test_finds_the_right_section():
    assert top_title("When are you open on Saturday?") == "Opening hours"
    assert top_title("how much does whitening cost") == "Prices"
    assert top_title("can I bring my 5 year old child") == "Children"
    assert top_title("I need to cancel my appointment") == "Cancel or reschedule"
    assert top_title("do you take kaspi") == "Payment"


def test_unrelated_question_has_no_match():
    assert KB.search("best pizza recipe") == []


def test_without_api_key_returns_best_section():
    bot = Assistant(KB, llm=None)
    bot.llm = None
    result = bot.answer("where can I park?")
    assert "parking" in result["answer"].lower()
    assert result["sources"] == ["Address and parking"]


def test_prompt_contains_only_relevant_context():
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "We are open 9 to 20 on weekdays."

    bot = Assistant(KB, llm=fake_llm)
    result = bot.answer("opening hours?", history=[{"role": "user", "content": "hi"}])
    system = seen["messages"][0]["content"]
    assert "Monday to Friday" in system
    assert seen["messages"][-1] == {"role": "user", "content": "opening hours?"}
    assert result["answer"].startswith("We are open")


def test_no_match_uses_fallback_without_calling_llm():
    bot = Assistant(KB, llm=lambda m: (_ for _ in ()).throw(AssertionError("should not be called")))
    assert bot.answer("best pizza recipe")["answer"] == FALLBACK_NO_MATCH


def test_api_endpoint():
    client = TestClient(app)
    r = client.post("/api/chat", json={"message": "How much is a filling?", "history": []})
    assert r.status_code == 200
    assert "Prices" in r.json()["sources"]
    assert client.get("/").status_code == 200
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
