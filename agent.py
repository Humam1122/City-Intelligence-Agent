"""City Intelligence Agent

A terminal-based city assistant built with the modern LangChain 1.x agent
architecture.

Key implementation choices:
- Uses `create_agent()` from LangChain 1.x (LangGraph-backed execution)
- Uses `@tool` for tool definitions
- Uses `@wrap_tool_call` middleware to require human approval before every tool call
- Uses `ChatGroq` as the chat model
- Uses an in-memory LangGraph checkpointer so the chat loop keeps context across turns

This file intentionally avoids deprecated APIs such as AgentExecutor,
initialize_agent, LLMChain-based agent wiring, and legacy callback managers.
"""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Callable
from typing import Any

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain.tools.tool_node import ToolCallRequest
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from tavily import BadRequestError, InvalidAPIKeyError, TavilyClient, UsageLimitExceededError
from tavily.errors import ForbiddenError, TimeoutError as TavilyTimeoutError

# Rich console used throughout the app for friendly terminal output.
console = Console()

# Environment-backed globals that tools read at runtime.
OPENWEATHER_API_KEY = ""
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
TAVILY_CLIENT: TavilyClient | None = None

# External API endpoints.
OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"


def _flatten_message_content(content: Any) -> str:
    """Convert LangChain message content into printable plain text.

    In most runs, `content` is already a string. Some providers may return a list
    of content blocks, so this helper keeps terminal printing robust.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()

    return str(content)


def _safe_json(response: requests.Response) -> dict[str, Any]:
    """Best-effort JSON decoding helper for HTTP responses."""
    try:
        payload = response.json()
        return payload if isinstance(payload, dict) else {"data": payload}
    except ValueError:
        return {}


def _extract_api_error(payload: dict[str, Any], fallback: str) -> str:
    """Extract a readable API error message from common JSON response shapes."""
    for key in ("message", "error", "detail"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return fallback


def load_environment() -> None:
    """Load environment variables and validate required keys.

    We validate everything up front so the user gets a clear startup error instead
    of a confusing runtime failure during the first tool call.
    """
    global OPENWEATHER_API_KEY, GROQ_MODEL_NAME

    load_dotenv()

    required_vars = [
        "GROQ_API_KEY",
        "OPENWEATHER_API_KEY",
        "TAVILY_API_KEY",
    ]

    missing = [name for name in required_vars if not os.getenv(name)]
    if missing:
        missing_text = "\n".join(f"- {name}" for name in missing)
        console.print(
            Panel(
                f"Missing required environment variables:\n{missing_text}\n\n"
                "Copy `.env.example` to `.env` and add your real API keys.",
                title="Configuration Error",
                border_style="red",
            )
        )
        raise SystemExit(1)

    OPENWEATHER_API_KEY = os.environ["OPENWEATHER_API_KEY"]
    GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", GROQ_MODEL_NAME)


def initialize_clients() -> None:
    """Initialize external API clients after environment variables are loaded."""
    global TAVILY_CLIENT
    TAVILY_CLIENT = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city.

    Pass a city name such as "Karachi" or a more specific value like
    "Springfield,US" for better accuracy.
    """
    city = city.strip()
    if not city:
        return "Weather lookup failed: city is required."

    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }

    try:
        response = requests.get(OPENWEATHER_CURRENT_URL, params=params, timeout=15)
    except requests.Timeout:
        return f"Weather lookup timed out while contacting OpenWeather for '{city}'."
    except requests.RequestException as exc:
        return f"Weather lookup failed due to a network error: {exc}"

    payload = _safe_json(response)

    if response.status_code == 401:
        return "Weather lookup failed: OpenWeather authentication failed. Check OPENWEATHER_API_KEY."

    if response.status_code == 404:
        return (
            f"I could not find weather data for '{city}'. Try a more specific format "
            "such as 'City,CountryCode'."
        )

    if response.status_code >= 400:
        error_text = _extract_api_error(payload, f"HTTP {response.status_code}")
        return f"Weather lookup failed: {error_text}"

    weather_list = payload.get("weather") or [{}]
    weather = weather_list[0] if weather_list else {}
    main = payload.get("main") or {}
    wind = payload.get("wind") or {}
    sys_data = payload.get("sys") or {}

    location_name = payload.get("name", city)
    country_code = sys_data.get("country")
    if country_code:
        location_name = f"{location_name}, {country_code}"

    description = str(weather.get("description", "unavailable")).title()
    temperature = main.get("temp", "N/A")
    feels_like = main.get("feels_like", "N/A")
    humidity = main.get("humidity", "N/A")
    wind_speed = wind.get("speed", "N/A")

    return (
        f"Current weather for {location_name}:\n"
        f"- Condition: {description}\n"
        f"- Temperature: {temperature}°C\n"
        f"- Feels like: {feels_like}°C\n"
        f"- Humidity: {humidity}%\n"
        f"- Wind speed: {wind_speed} m/s"
    )


@tool
def get_news(city: str, max_results: int = 5) -> str:
    """Get latest news for a city.

    Use this for recent headlines, current events, local developments, and timely
    city-related news.
    """
    city = city.strip()
    if not city:
        return "News lookup failed: city is required."

    if TAVILY_CLIENT is None:
        return "News lookup failed: Tavily client is not initialized."

    # Keep tool output compact and predictable for the agent.
    max_results = max(1, min(max_results, 10))
    query = f"latest news in {city}"

    try:
        search_result = TAVILY_CLIENT.search(
            query=query,
            topic="news",
            search_depth="basic",
            time_range="month",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False,
            include_images=False,
        )
    except InvalidAPIKeyError:
        return "News lookup failed: Tavily authentication failed. Check TAVILY_API_KEY."
    except UsageLimitExceededError:
        return "News lookup failed: Tavily usage limit exceeded for this API key."
    except ForbiddenError:
        return "News lookup failed: Tavily rejected the request as forbidden."
    except TavilyTimeoutError as exc:
        return f"News lookup timed out after {exc.timeout} seconds."
    except BadRequestError as exc:
        return f"News lookup failed due to a bad Tavily request: {exc}"
    except Exception as exc:
        return f"News lookup failed due to an unexpected error: {exc}"

    results = search_result.get("results", [])
    if not results:
        return f"No recent news results were found for '{city}'."

    lines = [f"Latest news for {city}:"]
    for index, item in enumerate(results, start=1):
        title = item.get("title", "Untitled article")
        url = item.get("url", "No URL provided")
        published = item.get("published_date") or "Unknown date"
        snippet = str(item.get("content", "No summary available.")).replace("\n", " ").strip()
        if len(snippet) > 240:
            snippet = snippet[:237].rstrip() + "..."

        lines.append(
            f"{index}. {title}\n"
            f"   Published: {published}\n"
            f"   URL: {url}\n"
            f"   Summary: {snippet}"
        )

    return "\n".join(lines)


_approval_lock = threading.Lock()


@wrap_tool_call
def approval_middleware(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    """Ask the human operator for approval before every tool execution.

    If the user denies approval, we short-circuit the tool execution and return a
    ToolMessage back into the agent loop so the model can continue gracefully.
    """
    with _approval_lock:
        tool_name = request.tool_call.get("name", "unknown_tool")
        tool_args = request.tool_call.get("args", {})

        args_table = Table(show_header=True, header_style="bold magenta")
        args_table.add_column("Argument")
        args_table.add_column("Value")

        if tool_args:
            for key, value in tool_args.items():
                args_table.add_row(str(key), str(value))
        else:
            args_table.add_row("(none)", "")

        console.print(
            Panel.fit(
                f"Agent wants to call [bold cyan]{tool_name}[/bold cyan]",
                title="Tool Approval Required",
                border_style="yellow",
            )
        )
        console.print(args_table)

        try:
            approval = Prompt.ask("Approve? (yes/no)", choices=["yes", "no"], default="no")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Approval interrupted. Denying tool call.[/yellow]")
            return ToolMessage(
                content="Tool call denied by user",
                tool_call_id=request.tool_call["id"],
            )

        if approval != "yes":
            console.print("[yellow]Tool call denied by user.[/yellow]")
            return ToolMessage(
                content="Tool call denied by user",
                tool_call_id=request.tool_call["id"],
            )

        console.print("[green]Tool call approved.[/green]")
        return handler(request)


def build_agent():
    """Create the City Intelligence Agent using the modern LangChain 1.x API."""
    # Groq-backed chat model. The default can be overridden with GROQ_MODEL.
    model = ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0,
    )

    # `create_agent()` is the supported LangChain 1.x entry point.
    # Under the hood this runs on LangGraph-backed agent execution.
    return create_agent(
        model=model,
        tools=[get_weather, get_news],
        system_prompt=(
            "You are a helpful City Assistant. "
            "Use tools whenever the user asks for current weather or recent news. "
            "When a tool result is unavailable or denied, explain that clearly and "
            "offer the best next step."
        ),
        middleware=[approval_middleware],
        checkpointer=InMemorySaver(),
        name="city_intelligence_agent",
    )


def print_banner() -> None:
    """Show a friendly startup banner."""
    console.print(
        Panel(
            f"[bold green]City Intelligence Agent[/bold green]\n"
            f"Model: [bold]{GROQ_MODEL_NAME}[/bold] via Groq\n"
            "Ask about weather or city news.\n\n"
            "Examples:\n"
            "- What's the weather in Karachi?\n"
            "- Give me the latest news for Lahore\n\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
            border_style="blue",
        )
    )


def main() -> None:
    """Run the continuous terminal chat loop."""
    load_environment()
    initialize_clients()
    agent = build_agent()

    # A single thread_id keeps conversation memory alive across loop iterations.
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print_banner()

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]>[/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold yellow]Goodbye![/bold yellow]")
            break

        if not user_input.strip():
            continue

        if user_input.strip().lower() in {"exit", "quit"}:
            console.print("[bold yellow]Goodbye![/bold yellow]")
            break

        try:
            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": user_input,
                        }
                    ]
                },
                config=config,
            )

            final_message = result["messages"][-1]
            response_text = _flatten_message_content(getattr(final_message, "content", ""))
            if not response_text:
                response_text = "(The agent returned an empty response.)"

            console.print(
                Panel(
                    response_text,
                    title="Assistant",
                    border_style="green",
                )
            )
        except Exception as exc:
            console.print(
                Panel(
                    f"The agent encountered an error:\n{exc}",
                    title="Runtime Error",
                    border_style="red",
                )
            )


if __name__ == "__main__":
    main()
