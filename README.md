# ReAct Agent with LangGraph and Groq

A robust implementation of a **ReAct (Reasoning + Acting)** conversational AI agent architecture using **LangGraph**, **LangChain**, and high-speed inference from **Groq** via the `llama-3.3-70b-versatile` model. 

This agent executes an iterative loop: it reasons about a user's prompt, decides which tool to invoke, observes the tool's runtime output, and repeats the cycle until it converges on an accurate final response.

---

## 🛠️ System Architecture & Workflow

The system is engineered as a stateful cyclic graph using `StateGraph`. The architecture guarantees deterministic routing between text generation and function execution steps.