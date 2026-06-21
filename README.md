# City Intelligence Agent

A terminal-based city assistant built with the **modern LangChain 1.x architecture** and powered by **Groq**.

## Features

- Weather lookup via OpenWeather API
- News lookup via Tavily Search API
- Autonomous tool calling through `create_agent()`
- Human approval before **every** tool execution
- Continuous terminal chat loop
- Rich terminal output
- LangGraph-backed execution via `create_agent()`
- Groq-backed chat model via `ChatGroq`

## Project Structure

```text
.
├── agent.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -U -r requirements.txt
```

## Environment Setup

```bash
cp .env.example .env
```

Then add your API keys:

```env
GROQ_API_KEY=your_key
OPENWEATHER_API_KEY=your_key
TAVILY_API_KEY=your_key
# Optional
GROQ_MODEL=llama-3.3-70b-versatile
```

## Run

```bash
python agent.py
```

## Notes on Architecture

This project intentionally uses:

- `langchain>=1.3`
- `create_agent()`
- `@tool`
- `@wrap_tool_call`
- `ChatGroq`
- LangGraph-backed agent execution

This project intentionally avoids deprecated APIs such as:

- `AgentExecutor`
- `initialize_agent`
- `ZeroShotAgent`
- `OpenAIFunctionsAgent`
- `ConversationalAgent`
- `MRKLChain`
- `create_react_agent`

## Default Model

By default, the project uses:

- `llama-3.3-70b-versatile`

You can switch to another Groq-supported model by changing `GROQ_MODEL` in your `.env` file.

## Example Prompts

- `What's the weather in Karachi?`
- `Give me the latest news for Islamabad`
- `Compare the weather in Lahore and Karachi`
- `Summarize recent headlines for Dubai`
