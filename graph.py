# =========================================
# Step 0: Imports and Environment Setup
# =========================================
from langgraph.graph import StateGraph, START, END
from state import State
import os
import json
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from websearch import tools 
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    BaseMessage,
)

load_dotenv()


# =========================================
# Step 1: Create the Graph Builder
# =========================================
graph_builder = StateGraph(State)


# =========================================
# Step 2: Initialize LLM and Bind Tools
# =========================================
llm = init_chat_model("openai:gpt-4.1")
llm_with_tools = llm.bind_tools(tools)


# =========================================
# Helpers: serialize messages and state to plain JSON
# =========================================
def message_to_json(msg) -> dict:
    """
    Convert LangChain message objects (or dicts) to a plain-JSON structure
    so we can print states without exposing classes.
    """
    if isinstance(msg, AIMessage):
        return {
            "type": "ai",
            "content": msg.content,
            "tool_calls": getattr(msg, "tool_calls", None),
        }
    if isinstance(msg, HumanMessage):
        return {
            "type": "human",
            "content": msg.content,
        }
    if isinstance(msg, ToolMessage):
        return {
            "type": "tool",
            "name": msg.name,
            "tool_call_id": msg.tool_call_id,
            "content": msg.content,
        }
    if isinstance(msg, BaseMessage):
        # generic fallback
        return {
            "type": msg.type if hasattr(msg, "type") else "message",
            "content": getattr(msg, "content", None),
        }
    if isinstance(msg, dict):
        # if any dict slips in, pass through with a gentle normalization
        out = {"type": msg.get("role", "dict"), "content": msg.get("content")}
        if "tool_calls" in msg:
            out["tool_calls"] = msg["tool_calls"]
        return out
    # Anything else
    return {"type": "other", "repr": repr(msg)}


def state_to_json(state: dict) -> dict:
    return {
        **{k: v for k, v in state.items() if k != "messages"},
        "messages": [message_to_json(m) for m in state.get("messages", [])],
    }


# =========================================
# Step 3: LLM Node (append AI response)
# =========================================
def chatbot(state: State) -> State:
    """
    Takes the current history, calls the LLM (with tools bound),
    appends the AIMessage (may include tool_calls).
    """
    context = state["messages"]
    response = llm_with_tools.invoke(context)
    # Print the raw LLM response that may contain tool_calls
    print("\n--- RAW_LLM_RESPONSE_WITH_TOOL_CALLS ---")
    print(json.dumps(message_to_json(response), indent=2))
    return {**state, "messages": state["messages"] + [response]}


# =========================================
# Step 4: Tool Node (execute tool calls and return ToolMessages)
# =========================================
class BasicToolNode:
    def __init__(self, tools_list: list) -> None:
        self.tools_by_name = {tool.name: tool for tool in tools_list}

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        if not messages:
            raise ValueError("No message found in inputs for tool execution.")

        last_message = messages[-1]
        tool_calls = getattr(last_message, "tool_calls", []) or []

        outputs = []
        for call in tool_calls:
            name = call["name"]
            args = call.get("args", {})
            tool = self.tools_by_name[name]

            result = tool.invoke(args)
            content = result if isinstance(result, str) else json.dumps(result)

            tool_msg = ToolMessage(
                content=content,
                name=name,
                tool_call_id=call["id"],
            )
            outputs.append(tool_msg)

            # Print the tool message that goes back to the LLM
            print("\n--- TOOL_MESSAGE_RETURNED ---")
            print(json.dumps(message_to_json(tool_msg), indent=2))

        return {"messages": outputs}


tool_node = BasicToolNode(tools)


# =========================================
# Step 5: Router (LLM -> tools or END)
# =========================================
def route_tools(state: State):
    messages = state.get("messages", [])
    if not messages:
        raise ValueError(f"No messages found in state for routing: {state}")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return END


# =========================================
# Step 6: Wire Graph
# =========================================
graph_builder.add_node("llm-response", chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "llm-response")
graph_builder.add_conditional_edges(
    "llm-response",
    route_tools,
    {"tools": "tools", END: END},
)
graph_builder.add_edge("tools", "llm-response")


# =========================================
# Step 7: Compile Graph
# =========================================
graph = graph_builder.compile()


# =========================================
# Step 8: Optional Graph Visualization
# =========================================
try:
    graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
except Exception as viz_err:
    print("Graph visualization skipped:", repr(viz_err))


# =========================================
# Step 9: Streaming with full state prints
# =========================================
def stream_graph_updates(user_input: str):
    # Initial state uses HumanMessage internally, but we only print JSON
    initial = {"messages": [HumanMessage(content=user_input)]}

    print("\n--- QUESTION ---")
    print(json.dumps({"question": user_input}, indent=2))

    final_answer = None

    for event in graph.stream(initial):
        # Each event contains a partial state update per node
        for node_name, value in event.items():
            print(f"\n=== STATE_AFTER_NODE: {node_name} ===")
            print(json.dumps(state_to_json(value), indent=2))

            # Track last AI answer (after tool loop completes, LLM replies again)
            msgs = value.get("messages", [])
            if msgs and isinstance(msgs[-1], AIMessage):
                final_answer = msgs[-1].content

    if final_answer is not None:
        print("\n--- FINAL_ANSWER ---")
        print(json.dumps({"final_answer": final_answer}, indent=2))


# =========================================
# Step 10: CLI Loop
# =========================================
if __name__ == "__main__":
    while True:
        try:
            user_input = input("Enter Your Question Here: ").strip()
            if user_input.lower() in {"quit", "exit", "end", "bye"}:
                print("Thanks for Chatting. Good Bye")
                break
            stream_graph_updates(user_input)

        except Exception as e:
            print("Error:", repr(e))
            stream_graph_updates("What is Artificial Intelligence")
            break
