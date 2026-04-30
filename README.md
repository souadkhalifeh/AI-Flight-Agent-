# AI Flight Agent

A conversational AI agent that helps passengers search for flights, book tickets, and submit complaints — powered by [Groq](https://console.groq.com) (LLaMA 3.3 70B), LangChain, and Gradio.

## Features

- **Flight Search** — finds available flights given a departure city, destination, and date
- **Flight Booking** — books a selected flight and returns a booking reference number
- **Complaint Submission** — collects a passenger complaint and saves it as a `.txt` file in the `complaints/` folder

All agent interactions are traced automatically via [LangSmith](https://smith.langchain.com).

## Project Structure

```
AI_Flight_Agent/
├── agent.py          # Main application (tools, agent, Gradio UI)
├── .env              # API keys (not committed)
├── requirements.txt  # Python dependencies
├── complaints/       # Saved complaint files (created at runtime)
└── venv/             # Virtual environment
```

## Setup

### 1. Prerequisites

- Python 3.12+
- A [Groq API key](https://console.groq.com) (free tier available)
- A [LangSmith API key](https://smith.langchain.com) (free tier available)

### 2. Clone and create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_groq_key_here

LANGSMITH_API_KEY=lsv2_your_langsmith_key_here
LANGSMITH_PROJECT=my-project
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

### 5. Run the app

```bash
python agent.py
```

The Gradio interface will open at `http://127.0.0.1:7860`.

## Usage Examples

| Goal | What to say |
|------|-------------|
| Search flights | "Find flights from Paris to London on 2025-08-15" |
| Book a flight | "Book flight FL002 for Alice Martin" |
| Submit a complaint | "I want to file a complaint" — the agent will ask for your name and details |

## Tools

| Tool | Description |
|------|-------------|
| `search_flights` | Returns dummy flight data for a given route and date |
| `book_flight` | Confirms a booking and returns a reference number |
| `submit_complaint` | Saves the complaint to `complaints/<timestamp>_<name>.txt` |

## Tech Stack

- [LangChain](https://python.langchain.com) — agent framework
- [LangGraph](https://langchain-ai.github.io/langgraph) — agent execution graph
- [langchain-groq](https://python.langchain.com/docs/integrations/chat/groq) — Groq LLM integration
- [LangSmith](https://smith.langchain.com) — tracing and observability
- [Gradio](https://gradio.app) — chat UI
