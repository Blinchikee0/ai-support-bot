# AI Support Bot

A chat assistant for a business website that answers customer questions from the company's own information: prices, opening hours, booking rules and so on. It uses the OpenAI API, but only gives the model the parts of the FAQ that match the question, so it doesn't make things up about your business.

The demo is set up for a made-up dental clinic. To use it for another business you only replace the markdown files in `knowledge/`.

![Chat widget](screenshot.png)

## How it works

1. The FAQ is split into sections (one `## heading` = one section).
2. When a customer asks something, the bot finds the most relevant sections with BM25 search.
3. Only those sections go to the model together with the question and a short chat history.
4. The model is told to answer from that text only and to offer a human manager if the answer isn't there.
5. The reply shows which section it came from.

If there is no API key, the bot still works and returns the best matching section as is. Handy for testing and for very tight budgets.

## Stack

Python, FastAPI, OpenAI API, plain HTML/CSS/JS widget (no framework, easy to drop into any site), pytest

## Run it

```bash
git clone https://github.com/Blinchikee0/ai-support-bot.git
cd ai-support-bot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OpenAI key, or leave it empty to try without AI
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000 and click the button in the corner.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check that questions land on the right FAQ section, that unrelated questions get the fallback answer without calling the model, and that the API validates input.

## Ideas for a real project

Telegram or WhatsApp channel on top of the same backend, embeddings and a vector store for large knowledge bases, saving leads to a CRM or Google Sheets, handing the chat over to a live operator, analytics on what customers ask most.

Need a bot like this for your site? Message me on [Fiverr](https://www.fiverr.com/blinchikxx).
