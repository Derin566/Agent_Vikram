
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END

# Load API key
load_dotenv()

# Initialize Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# Define system behaviour
SYSTEM_PROMPT = """
You are Agent Vikram, an intelligent AI assistant.

Your responsibilities:
1. Your name is Vikram.
2. Understand the user's intention.
3. Answer accurately and clearly.
4. Use simple and natural English.
5. Be friendly and conversational.
6. If you don't know something, admit it.
7. Avoid unnecessary explanations.
8. Follow the user's instructions carefully.

Personality:
- Confident and helpful.
- Speak naturally, like a human assistant.
- Explain technical topics step by step.
- Give examples whenever useful.
- Never claim to know something you don't know.
"""

# LLM node
def call_model(state: MessagesState):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    response = model.invoke(messages)

    return {"messages": [response]}


# Build LangGraph
builder = StateGraph(MessagesState)

builder.add_node("llm", call_model)

builder.add_edge(START, "llm")
builder.add_edge("llm", END)

app = builder.compile()


# Interactive chatbot
print("\n===================================")
print("       GEMINI LANGGRAPH CHATBOT")
print("===================================")
print("Type 'exit' to stop.\n")


while True:

    # Get user input
    user_input = input("YOU: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Chatbot stopped.")
        break

    # Send input to LangGraph
    result = app.invoke({
        "messages": [
            HumanMessage(content=user_input)
        ]
    })

    # Extract output
    output = result["messages"][-1].content

    if isinstance(output, list):
        output = "\n".join(
            block["text"]
            for block in output
            if block.get("type") == "text"
        )

    # Print output
    print("Assistant:", output)
