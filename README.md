# ReAct Agent with LangGraph and Groq

A robust implementation of a **ReAct (Reasoning + Acting)** conversational AI agent architecture using **LangGraph**, **LangChain**, and high-speed inference from **Groq** via the `llama-3.3-70b-versatile` model. 

This agent executes an iterative loop: it reasons about a user's prompt, decides which tool to invoke, observes the tool's runtime output, and repeats the cycle until it converges on an accurate final response.

---

## 🛠️ System Architecture & Workflow

The system is engineered as a stateful cyclic graph using `StateGraph`. The architecture guarantees deterministic routing between text generation and function execution steps.

      +-----------+
      |   START   |
      +-----+-----+
            |
            v
     +--------------+
  +->|   reasoner   |
  |  +------+-------+
  |         |
  |         v
  |  +--------------+
  |  |  condition   |--[ Text Answer ]--> ( END )
  |  +------+-------+
  |         |
  |    [ Tool Call ]
  |         |
  |         v
  |    +----+----+
  +----+  tools  |
       +---------+

1. **START Node**: Receives user query data and passes it to the `MessagesState` message ledger.
2. **reasoner Node**: Injects system parameters and commands the model to evaluate the historical sequence. It generates an answer or requests a structural tool call execution block.
3. **tools_condition Edge**: Performs dynamic routing based on the message type. If a tool call requirement exists, it routes to the execution layer; otherwise, it closes the loop at END.
4. **tools Node (ToolNode)**: Executes the requested function synchronously and appends the result to the conversation trace before looping back to the reasoner.

---

## ✨ Features

* **State Persistence**: Built around `MessagesState` which appends new exchanges (`HumanMessage`, `AIMessage`, `ToolMessage`) into a trace ledger instead of overwriting execution history.
* **API Inversion Control**: Utilizes `tool_choice="any"` to enforce JSON-compliant schema generation constraints at the API gateway layer, eliminating raw pseudo-XML parsing failures.
* **Deterministic Behavior Configuration**: Clamped to `temperature=0.0` for predictable, structured function parameter generation across deep, multi-turn contexts.
* **Extensible Ecosystem**: Features custom-wrapped web search tools alongside standard mathematical tools.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10 or 3.11
* A valid **Groq API Key** containing access permissions for the Llama-3.3 cluster.

### Setup Instructions

1. **Clone and Navigate to Project Root**:
   cd C:\Users\apoor\Projects\ReAct_Agent_langgraph

2. **Initialize and Activate Virtual Environment**:
   python -m venv .venv
   .venv\Scripts\activate

3. **Install Core System Dependencies**:
   pip install -U langgraph langchain-core langchain-groq langchain-community ddgs python-dotenv
   *Note: Installing `ddgs` explicitly resolves the module lookup warning encountered in upstream versions of `langchain-community`.*

4. **Configure Local Environment variables**:
   Create a `.env` file within the project's root folder:
   GROQ_API_KEY=gsk_your_actual_private_api_key_string_here

5. **Run the Application Pipeline**:
   python main.py

---

## 🛠️ Code Specification Summary

# Core Graph Definition Setup Snippet
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import tools_condition, ToolNode

builder = StateGraph(MessagesState)
builder.add_node("reasoner", reasoner)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "reasoner")
builder.add_conditional_edges("reasoner", tools_condition)
builder.add_edge("tools", "reasoner")

react_graph = builder.compile()

