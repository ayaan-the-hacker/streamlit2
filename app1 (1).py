
import streamlit as st

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------- Sidebar ----------------
st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password"
)

st.title("📝 Self Critique Essay Agent")

topic = st.text_input("Essay Topic")

# ---------------- State ----------------
class EssayState(TypedDict):
    topic: str
    essay: str
    critique: str

# ---------------- Run ----------------
if st.button("Generate"):

    if not api_key:
        st.error("Enter API Key")
        st.stop()

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key
    )

    def write_essay(state: EssayState):

        response = llm.invoke([
            SystemMessage(content="You are an essay writer."),
            HumanMessage(content=f"Write a simple 200-word essay on {state['topic']}.")
        ])

        state["essay"] = response.content
        return state

    def critique_essay(state: EssayState):

        response = llm.invoke([
            SystemMessage(content="You are an essay reviewer."),
            HumanMessage(content=f"""
Review this essay.

{state['essay']}

Give:
- Strengths
- Weaknesses
- Suggestions
""")
        ])

        state["critique"] = response.content
        return state

    graph = StateGraph(EssayState)

    graph.add_node("writer", write_essay)
    graph.add_node("critic", critique_essay)

    graph.add_edge(START, "writer")
    graph.add_edge("writer", "critic")
    graph.add_edge("critic", END)

    app = graph.compile()

    result = app.invoke({
        "topic": topic,
        "essay": "",
        "critique": ""
    })

    st.subheader("📝 Essay")
    st.write(result["essay"])

    st.subheader("🤖 Self Critique")
    st.write(result["critique"])
