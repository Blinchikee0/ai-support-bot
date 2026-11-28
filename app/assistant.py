"""Builds the prompt from the knowledge base and asks the model."""
import os

from .knowledge import Chunk, KnowledgeBase

SYSTEM_PROMPT = """You are the support assistant of {business}.
Answer only from the information below. If the answer isn't there, say you're not sure
and offer to pass the question to a human manager. Keep answers short and friendly.
Reply in the language the customer writes in.

Information:
{context}"""

FALLBACK_NO_MATCH = (
    "I'm not sure about that one. Leave your contact and a manager will get back to you."
)


def build_context(found: list[tuple[float, Chunk]]) -> str:
    return "\n\n".join(f"[{c.title}]\n{c.text}" for _, c in found)


class Assistant:
    def __init__(self, kb: KnowledgeBase, business: str = "Green Leaf Dental Clinic", llm=None):
        self.kb = kb
        self.business = business
        self.llm = llm  # any callable(messages) -> str, so tests can pass a fake one
        if self.llm is None and os.getenv("OPENAI_API_KEY"):
            self.llm = self._openai

    @staticmethod
    def _openai(messages: list[dict]) -> str:
        from openai import OpenAI

        client = OpenAI()
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=messages,
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        found = self.kb.search(question)
        sources = [c.title for _, c in found]
        if not found:
            return {"answer": FALLBACK_NO_MATCH, "sources": []}

        if self.llm is None:
            # No API key: still useful, returns the best matching section as is.
            return {"answer": found[0][1].text, "sources": sources[:1]}

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(business=self.business, context=build_context(found))},
            *(history or [])[-6:],
            {"role": "user", "content": question},
        ]
        return {"answer": self.llm(messages), "sources": sources}
