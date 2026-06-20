"""
LangGraph Learning Example: Simple Data Processing Pipeline
This demonstrates the CORE concepts WITHOUT needing an API:
1. State management (TypedDict)
2. Nodes (functions that process data)
3. Edges (connections between nodes)
4. Conditional routing (if/else logic)
5. Graph execution
"""

from langgraph.graph import StateGraph, START, END
from typing import TypedDict


# ============= STEP 1: Define the State =============
# State is a TypedDict - it's the data that flows through your graph
class ProcessingState(TypedDict):
    user_input: str
    word_count: int
    is_question: bool
    uppercase_text: str
    result: str


# ============= STEP 2: Define Node Functions =============
# Each node receives the state, processes it, and returns updated state

def step1_analyze(state: ProcessingState) -> ProcessingState:
    """Node 1: Analyze the input"""
    print("📥 STEP 1: Analyzing input...")
    state["word_count"] = len(state["user_input"].split())
    state["is_question"] = state["user_input"].endswith("?")
    print(f"   - Word count: {state['word_count']}")
    print(f"   - Is question: {state['is_question']}")
    return state


def step2_process_text(state: ProcessingState) -> ProcessingState:
    """Node 2: Convert to uppercase"""
    print("🔤 STEP 2: Converting to uppercase...")
    state["uppercase_text"] = state["user_input"].upper()
    print(f"   - Result: {state['uppercase_text']}")
    return state


def step3_answer_question(state: ProcessingState) -> ProcessingState:
    """Node 3A: Respond to question"""
    print("❓ STEP 3A: Answering question...")
    state["result"] = f"ANSWER: {state['uppercase_text']}"
    return state


def step3_acknowledge_statement(state: ProcessingState) -> ProcessingState:
    """Node 3B: Acknowledge statement"""
    print("💬 STEP 3B: Acknowledging statement...")
    state["result"] = f"NOTED: {state['uppercase_text']}"
    return state


# ============= STEP 3: Define Conditional Routing =============
# This function determines which node to go to next based on state
def route_based_on_type(state: ProcessingState):
    """Routing logic: if question → answer path, else → acknowledge path"""
    if state["is_question"]:
        return "answer_question"
    else:
        return "acknowledge_statement"


# ============= STEP 4: Build the Graph =============
# Create the graph structure with nodes and edges

graph_builder = StateGraph(ProcessingState)

# Add all nodes
graph_builder.add_node("analyze", step1_analyze)
graph_builder.add_node("process_text", step2_process_text)
graph_builder.add_node("answer_question", step3_answer_question)
graph_builder.add_node("acknowledge_statement", step3_acknowledge_statement)

# Add edges (connections between nodes)
graph_builder.add_edge(START, "analyze")  # Always start here
graph_builder.add_edge("analyze", "process_text")  # Then go here
graph_builder.add_conditional_edges(  # Then route based on condition
    "process_text",
    route_based_on_type,
    {
        "answer_question": "answer_question",           # If question
        "acknowledge_statement": "acknowledge_statement"  # If statement
    }
)
graph_builder.add_edge("answer_question", END)
graph_builder.add_edge("acknowledge_statement", END)

# Compile the graph (turn the structure into executable code)
graph = graph_builder.compile()


# ============= STEP 5: Visualize the Graph =============
# Optional: print the graph structure
def visualize_graph():
    """Show the graph as ASCII art"""
    print("\n" + "="*60)
    print("GRAPH STRUCTURE:")
    print("="*60)
    try:
        print(graph.get_graph().draw_ascii())
    except:
        print("(Graph visualization not available)")
    print("="*60 + "\n")


# ============= STEP 6: Run the Graph =============
def main():
    """Execute the graph with different inputs"""
    
    # Show graph structure
    visualize_graph()
    
    # Test cases
    test_inputs = [
        "What is LangGraph?",      # Question - will take answer path
        "Tell me about Python",     # Statement - will take acknowledge path
    ]
    
    for user_input in test_inputs:
        print("\n" + "="*60)
        print(f"🚀 INPUT: {user_input}")
        print("="*60)
        
        # Create initial state
        initial_state = {
            "user_input": user_input,
            "word_count": 0,
            "is_question": False,
            "uppercase_text": "",
            "result": ""
        }
        
        # RUN THE GRAPH! 🎯
        result = graph.invoke(initial_state)
        
        print(f"\n✅ FINAL RESULT: {result['result']}\n")


if __name__ == "__main__":
    main()
