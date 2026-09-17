import os
from langgraph.graph import MessagesState,StateGraph, END, START
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import tools_condition # this is the checker for the if you got a tool back
from langgraph.prebuilt import ToolNode
from IPython.display import Image, display
from typing import Annotated, TypedDict #We use Annotated[list, add_messages] to ensure that every time the agent or a tool speaks, the new message is appended to the history rather than overwriting it.
import operator
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition # this is the checker for the
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

from langchain_groq import ChatGroq
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.0 ,api_key=groq_api_key)

@tool
def multiply(a:int, b:int) -> int:
    """Multiplies two integers together. Use this when asked to multiply numbers."""
    return a*b
@tool
def add(a:int, b:int) -> int:
    """Adds two integers together. Use this when asked to add numbers."""
    return a+b

@tool
def divide(a:int, b:int)-> int:
    """Divides integer a by integer b. Use this when asked to divide or fraction numbers."""
    return a/b

@tool
def web_search(query: str) -> str:
    """Searches the live web for recent, real-time, or historical information using DuckDuckGo. 
    Use this whenever you need to find facts or check information.
    """
    search = DuckDuckGoSearchRun()
    return search.invoke(query)

# search = DuckDuckGoSearchRun()
# tools = [add, multiply, divide, search]

tools = [add, multiply, divide, web_search]

llm_with_tools=llm.bind_tools(tools, tool_choice="any")

sys_msg = SystemMessage(content="You are a precise tool-using assistant. You must respond using JSON tool calls when retrieving parameters. Do not create custom XML or HTML tags.")

def reasoner(state: MessagesState):
#    query = state["query"] #while calling invoke() no "query" is passed just "messages" are passed
#    messages = state["messages"]
#    message = HumanMessage(content=query)
#    messages.append(message)
   return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]} #add humanMessage instead of state["messages"]

builder = StateGraph(MessagesState)

# Add nodes
builder.add_node("reasoner", reasoner)

builder.add_node("tools", ToolNode(tools)) # for the tools

# Add edges
builder.add_edge(START, "reasoner")

builder.add_conditional_edges( #ReAct (Reasoning + Acting) agent because it sets up a dynamic, state-driven feedback loop where an LLM repeatedly cycles between "thinking" what to do and "executing" programmatic actions until a task is completed
    "reasoner",
    # If the latest message (result) from node reasoner is a tool call -> tools_condition routes to tools
    # If the latest message (result) from node reasoner is a not a tool call -> tools_condition routes to END
    tools_condition,
)

builder.add_edge("tools", "reasoner")
react_graph = builder.compile()


def main():
    print("Hello from react-agent-langgraph!")
    input_1 = {"messages": [HumanMessage(content="What is 2 times of narendramodi's age?")]}
    output_1 = react_graph.invoke(input_1)
    
    # Print out every message generated in the trace to see the tools loop back!
    for m in output_1['messages']:
        m.pretty_print()

    print("\n--- Running Test 2: Elon Musk Age + 100 Loop ---")
    input_2 = {"messages": [HumanMessage(content="What is the result when you add 100 years to the current age of Elon Musk?")]}
    output_2 = react_graph.invoke(input_2)
    
    for m in output_2['messages']:
        m.pretty_print()

if __name__ == "__main__":
    main()




# Two ways of using add_conditional_edge
# WAY1 :
# builder.add_conditional_edges( #ReAct (Reasoning + Acting) agent because it sets up a dynamic, state-driven feedback loop where an LLM repeatedly cycles between "thinking" what to do and "executing" programmatic actions until a task is completed
#     "reasoner",
#     # If the latest message (result) from node reasoner is a tool call -> tools_condition routes to tools
#     # If the latest message (result) from node reasoner is a not a tool call -> tools_condition routes to END
#     tools_condition,
# )
# means Run reasoner first, then ask tools_condition where to go.
# Produces something like
# AIMessage(
#     content="I need to inspect the database config",
#     tool_calls=[
#         {
#             "name": "read_file",
#             "args": {"path": "config.py"}
#         }
#     ]
# )
# Then tools_condition examines that result:
# Does latest AI message contain tool_calls?
# YES → tools
# NO  → END
# Then:
# builder.add_edge("tools", "reasoner") #loop until decision is satisfied
# creates the loop:
# reasoner
#    ↓
# tools_condition
#    ↓
# tools
#    ↓
# reasoner
# That's the ReAct cycle.
# To end tools condition already gives 
# tools_condition(state)

# does something like:
# if latest_message_has_tool_call:
#     return "tools"
# return END

# WAY 2
#    route_map = {
#         "submit_image": "whiteboard_vision_node",
#         "ask_question": "response_validator_node",
#         "ask_concept":"response_validator_node",
#         "stop": END,
#     }
#     graph.add_conditional_edges("system_design_hints_node", route_after_pause, route_map)
#     graph.add_conditional_edges("response_validator_node", route_after_pause, route_map)
#     graph.add_edge("whiteboard_vision_node", "response_validator_node")


# WAY 3 WITHOUT TOOLS CONDITION
# A. ReAct — agent decides next agent
#     graph.add_node("reasoner", reasoner)
#     graph.add_node("actor", actor)
#     graph.add_node("observer", observer)
#     graph.add_edge(START, "reasoner")
#     graph.add_conditional_edges(
#         "reasoner",
#         lambda state: state["next_agent"]
#     )
#     graph.add_edge("actor", "reasoner")
#     graph.add_edge("observer", "reasoner")

# B. Reflexion each Reflexion agent can dynamically decide what happens next.
#     builder = StateGraph(State)    
#     builder.add_node("actor", actor)
#     builder.add_node("critic", critic)
#     builder.add_node("reflector", reflector)
#     builder.add_edge(START, "actor")
#     # Every agent can dynamically choose the next agent
#     for node in ["actor", "critic", "reflector"]:
#         builder.add_conditional_edges(
#             node,
#             lambda state: state["next_agent"],
#             {
#                 "actor": "actor",
#                 "critic": "critic",
#                 "reflector": "reflector",
#                 "finish": END,
#             },
#         )
#     graph = builder.compile()

# C. Explore-Plan-Act First understand what is available → decide what investigation/action should be done → execute it.
# Explorer:"Found pool=10 and traffic increased."
# Planner:"Need to determine whether pool exhaustion explains latency."
# Actor:"Analyze connection acquisition metrics."
#        ↓
# Planner:"Evidence is sufficient."
# FINISH
#     builder.add_edge(START, "explorer")
#     for node in ["explorer", "planner", "actor"]:
#         builder.add_conditional_edges(
#             node,
#             lambda state: state["next_agent"],
#             {
#                 "explorer": "explorer",
#                 "planner": "planner",
#                 "actor": "actor",
#                 "finish": END,
#             },
#         )
#     graph = builder.compile()
# Reflexion:ACT → CRITIQUE → REFLECT → retry/improve, "Was my previous attempt correct, and how should I improve it?"
# Explore-Plan-Act:EXPLORE → PLAN → ACT → evaluate what needs to happen next
