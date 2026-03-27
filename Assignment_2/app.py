import streamlit as st
from langchain.agents import initialize_agent, Tool
from langchain_groq import ChatGroq
from langchain.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain.utilities import WikipediaAPIWrapper
from dotenv import load_dotenv

# Load API key
load_dotenv()

# ------------------ UI ------------------
st.set_page_config(page_title="Research Agent", page_icon="🤖")
st.title("🤖 Autonomous Research Agent")

st.write("Enter a topic to perform automated research using AI agent")

topic = st.text_input("🔍 Enter Topic")

# ------------------ LLM ------------------
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0.3
)

# ------------------ Tools ------------------
search = DuckDuckGoSearchRun()
wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

tools = [
    Tool(
        name="Web Search",
        func=search.run,
        description="Search latest information from internet"
    ),
    Tool(
        name="Wikipedia",
        func=wiki.run,
        description="Get factual knowledge"
    )
]

# ------------------ Agent ------------------
agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=False
)

# ------------------ Button ------------------
if st.button("🚀 Start Research"):
    if topic.strip() == "":
        st.warning("⚠️ Please enter a topic")
    else:
        with st.spinner("🔍 Researching..."):
            
            query = f"""
            Research the topic: {topic}

            Do the following:
            - Gather important information
            - Summarize key insights
            - Keep it concise and clear
            """

            result = agent.run(query)

        st.success("✅ Research Completed")

        # Display result
        st.subheader("📌 Key Insights")
        st.write(result)

        # Optional download
        st.download_button(
            "📥 Download Insights",
            result,
            file_name="research.txt"
        )