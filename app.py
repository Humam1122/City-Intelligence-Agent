import os
import uuid
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from tavily import TavilyClient

# --- Page Configuration ---
st.set_page_config(
    page_title="City Intelligence",
    page_icon="🏙️",
    layout="centered"
)

# --- Environment & Setup ---
@st.cache_resource
def setup_environment():
    """Load env vars and initialize clients once."""
    load_dotenv()
    
    required_vars = ["GROQ_API_KEY", "OPENWEATHER_API_KEY", "TAVILY_API_KEY"]
    missing = [name for name in required_vars if not os.getenv(name)]
    if missing:
        st.error(f"Missing environment variables: {', '.join(missing)}")
        st.stop()
        
    tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return {
        "OPENWEATHER_API_KEY": os.environ["OPENWEATHER_API_KEY"],
        "GROQ_MODEL": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "TAVILY_CLIENT": tavily_client
    }

env_config = setup_environment()

# --- Tools ---
@tool
def get_weather(city: str) -> str:
    """Get current weather for a city. Pass a city name like "Karachi"."""
    city = city.strip()
    if not city: return "Weather lookup failed: city is required."

    params = {"q": city, "appid": env_config["OPENWEATHER_API_KEY"], "units": "metric"}
    try:
        response = requests.get("https://api.openweathermap.org/data/2.5/weather", params=params, timeout=15)
        payload = response.json()
        if response.status_code != 200:
            return f"Weather lookup failed: {payload.get('message', 'Unknown error')}"
        
        weather = payload.get("weather", [{}])[0]
        main = payload.get("main", {})
        wind = payload.get("wind", {})
        location = payload.get("name", city)
        
        return (
            f"Current weather for {location}:\n"
            f"- Condition: {weather.get('description', 'unavailable').title()}\n"
            f"- Temperature: {main.get('temp', 'N/A')}°C (Feels like {main.get('feels_like', 'N/A')}°C)\n"
            f"- Humidity: {main.get('humidity', 'N/A')}%\n"
            f"- Wind speed: {wind.get('speed', 'N/A')} m/s"
        )
    except Exception as e:
        return f"Weather lookup failed: {e}"

@tool
def get_news(city: str, max_results: int = 5) -> str:
    """Get latest news for a city. Use this for recent headlines and local developments."""
    city = city.strip()
    if not city: return "News lookup failed: city is required."

    try:
        search_result = env_config["TAVILY_CLIENT"].search(
            query=f"latest news in {city}",
            topic="news",
            time_range="month",
            max_results=max(1, min(max_results, 10))
        )
        results = search_result.get("results", [])
        if not results: return f"No recent news results were found for '{city}'."

        lines = [f"Latest news for {city}:"]
        for i, item in enumerate(results, 1):
            lines.append(f"{i}. [{item.get('title', 'Untitled')}]({item.get('url', '#')})\n   {item.get('content', '')[:200]}...")
        return "\n\n".join(lines)
    except Exception as e:
        return f"News lookup failed: {e}"

# --- Agent Initialization ---
@st.cache_resource
def build_agent():
    """Create the City Intelligence Agent."""
    model = ChatGroq(model=env_config["GROQ_MODEL"], temperature=0)
    return create_agent(
        model=model,
        tools=[get_weather, get_news],
        system_prompt=(
            "You are a helpful, polite City Assistant. "
            "Use tools whenever the user asks for current weather or recent news. "
            "Format your responses cleanly."
        ),
        checkpointer=InMemorySaver(),
        name="city_intelligence_agent",
    )

agent = build_agent()

# --- Session State Management ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your City Intelligence Agent. Ask me about the weather or latest news for any city."}
    ]

# --- Custom CSS for extra polish ---
st.markdown("""
<style>
    /* Clean up the default Streamlit top padding */
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    /* Soften the chat input box */
    .stChatInputContainer { border-radius: 15px; }
</style>
""", unsafe_allow_html=True)

# --- UI Layout ---
st.title("🏙️ City Intelligence")
st.markdown("A minimalist assistant for local weather and news.")
st.divider()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input & Agent Execution
if user_input := st.chat_input("What's the weather like in Tokyo?"):
    # Append and show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Agent Response
    with st.chat_message("assistant"):
        with st.spinner("Gathering intelligence..."):
            try:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                result = agent.invoke({"messages": [{"role": "user", "content": user_input}]}, config=config)
                
                # Extract the final response
                final_message = result["messages"][-1]
                response_text = final_message.content if isinstance(final_message.content, str) else str(final_message.content)
                
                st.markdown(response_text)
                st.session_state.messages.append({"role": "assistant", "content": response_text})
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})