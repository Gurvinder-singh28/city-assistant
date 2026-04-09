
import streamlit as st
import os
from dotenv import load_dotenv

# Load env
load_dotenv(r"C:\Users\manan\Desktop\ai_agents\.env", override=True)

# LangChain + tools
import requests
from tavily import TavilyClient
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain.agents import create_agent

# =========================
# 🌦️ Weather Tool
# =========================
@tool
def get_weather(city: str) -> str:
    """Get current weather of a city"""
    
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"
    
    response = requests.get(url)
    data = response.json()
    
    if str(data.get("cod")) != "200":
        return f"❌ {data.get('message', 'Could not fetch weather')}"
    
    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    
    return f"🌤️ Weather in {city}: {desc}, {temp}°C"


# =========================
# 📰 News Tool
# =========================
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )
    
    results = response.get("results", [])
    
    if not results:
        return f"❌ No news found for {city}"
    
    news_list = []
    
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        
        news_list.append(
            f"**{title}**\n\n🔗 {url}\n\n📝 {snippet[:120]}..."
        )
    
    return "📰 Latest news:\n\n" + "\n\n---\n\n".join(news_list)


# =========================
# 🧠 Agent Setup
# =========================
llm = ChatMistralAI(model="mistral-small-2506")

agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant."
)

# =========================
# 🎨 Streamlit UI
# =========================
st.set_page_config(
    page_title="City Assistant 🌍",
    page_icon="🌆",
    layout="centered"
)

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("### 🧠 Model")
    st.write("Mistral Small 2506")
    
    st.markdown("---")
    st.markdown("### 💡 Try:")
    st.write("Weather in Delhi")
    st.write("News in Mumbai")

# Title
st.title("🌆 City Assistant")
st.caption("Ask about weather 🌦️ or news 📰")

# =========================
# 💬 Chat Memory
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================
# 🧾 User Input
# =========================
user_input = st.chat_input("Type your message...")

if user_input:
    # Save user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤖 Thinking..."):
            try:
                result = agent.invoke({
                    "messages": [{"role": "user", "content": user_input}]
                })

                # Safe extraction
                if "messages" in result:
                    bot_reply = result["messages"][-1].content
                else:
                    bot_reply = str(result)

            except Exception as e:
                bot_reply = f"❌ Error: {str(e)}"

        st.markdown(bot_reply)

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})