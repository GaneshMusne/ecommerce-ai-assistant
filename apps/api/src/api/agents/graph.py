import json

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from api.agents.agents import (
    State,
    coordinator_agent,
    product_qna_agent,
    shopping_cart_agent,
    warehouse_manager_agent,
)
from api.agents.tools import (
    add_to_shopping_cart,
    check_warehouse_availability,
    get_formatted_item_context,
    get_formatted_reviews_context,
    get_shopping_cart,
    remove_from_cart,
    reserve_warehouse_items,
)
from api.agents.utils.utils import get_tool_descriptions

COLLECTION_NAME = "Amazon-items-collection-01-hybrid-search"
EMBEDDING_MODEL_NAME = "sentence-transformers-all-MiniLM-L6-v2"
CHECKPOINTER_CONN_STRING = (
    "postgresql://langgraph_user:langgraph_password@postgres:5432/langgraph_db"
)


### Edges

def product_qna_agent_tool_router(state: State) -> str:
    if state.product_qna_agent.final_answer:
        return "end"
    elif state.product_qna_agent.iteration > 4:
        return "end"
    elif len(state.product_qna_agent.tool_calls) > 0:
        return "tools"
    else:
        return "end"


def shopping_cart_agent_tool_router(state: State) -> str:
    if state.shopping_cart_agent.iteration > 2:
        return "end"
    elif len(state.shopping_cart_agent.tool_calls) > 0:
        return "tools"
    elif state.shopping_cart_agent.final_answer:
        return "end"
    else:
        return "end"


def warehouse_manager_agent_tool_router(state: State) -> str:
    if state.warehouse_manager_agent.iteration > 2:
        return "end"
    elif len(state.warehouse_manager_agent.tool_calls) > 0:
        return "tools"
    elif state.warehouse_manager_agent.final_answer:
        return "end"
    else:
        return "end"


def coordinator_agent_edge(state: State) -> str:
    if state.coordinator_agent.final_answer:
        return "end"
    elif state.coordinator_agent.iteration > 6:
        return "end"
    elif state.coordinator_agent.next_agent == "product_qna_agent":
        return "product_qna_agent"
    elif state.coordinator_agent.next_agent == "shopping_cart_agent":
        return "shopping_cart_agent"
    elif state.coordinator_agent.next_agent == "warehouse_manager_agent":
        return "warehouse_manager_agent"
    else:
        return "end"


### Workflow

workflow = StateGraph(State)

product_qna_agent_tools = [get_formatted_item_context, get_formatted_reviews_context]
product_qna_agent_tool_node = ToolNode(product_qna_agent_tools)
product_qna_agent_tool_descriptions = get_tool_descriptions(product_qna_agent_tools)

shopping_cart_agent_tools = [add_to_shopping_cart, remove_from_cart, get_shopping_cart]
shopping_cart_agent_tool_node = ToolNode(shopping_cart_agent_tools)
shopping_cart_agent_tool_descriptions = get_tool_descriptions(shopping_cart_agent_tools)

warehouse_manager_agent_tools = [reserve_warehouse_items, check_warehouse_availability]
warehouse_manager_agent_tool_node = ToolNode(warehouse_manager_agent_tools)
warehouse_manager_agent_tool_descriptions = get_tool_descriptions(warehouse_manager_agent_tools)

workflow.add_node("product_qna_agent", product_qna_agent)
workflow.add_node("shopping_cart_agent", shopping_cart_agent)
workflow.add_node("warehouse_manager_agent", warehouse_manager_agent)
workflow.add_node("coordinator_agent", coordinator_agent)

workflow.add_node("product_qna_agent_tool_node", product_qna_agent_tool_node)
workflow.add_node("shopping_cart_agent_tool_node", shopping_cart_agent_tool_node)
workflow.add_node("warehouse_manager_agent_tool_node", warehouse_manager_agent_tool_node)

workflow.add_edge(START, "coordinator_agent")

workflow.add_conditional_edges(
    "coordinator_agent",
    coordinator_agent_edge,
    {
        "product_qna_agent": "product_qna_agent",
        "shopping_cart_agent": "shopping_cart_agent",
        "warehouse_manager_agent": "warehouse_manager_agent",
        "end": END,
    },
)

workflow.add_conditional_edges(
    "product_qna_agent",
    product_qna_agent_tool_router,
    {
        "tools": "product_qna_agent_tool_node",
        "end": "coordinator_agent",
    },
)

workflow.add_conditional_edges(
    "shopping_cart_agent",
    shopping_cart_agent_tool_router,
    {
        "tools": "shopping_cart_agent_tool_node",
        "end": "coordinator_agent",
    },
)

workflow.add_conditional_edges(
    "warehouse_manager_agent",
    warehouse_manager_agent_tool_router,
    {
        "tools": "warehouse_manager_agent_tool_node",
        "end": "coordinator_agent",
    },
)

workflow.add_edge("product_qna_agent_tool_node", "product_qna_agent")
workflow.add_edge("shopping_cart_agent_tool_node", "shopping_cart_agent")
workflow.add_edge("warehouse_manager_agent_tool_node", "warehouse_manager_agent")


def _build_initial_state(question: str, user_id: str, cart_id: str) -> dict:
    return {
        "messages": [HumanMessage(content=question)],
        "answer": "",
        "coordinator_agent": {
            "iteration": 0,
            "final_answer": False,
            "plan": [],
            "next_agent": "",
        },
        "product_qna_agent": {
            "iteration": 0,
            "final_answer": False,
            "tool_calls": [],
            "available_tools": product_qna_agent_tool_descriptions,
        },
        "shopping_cart_agent": {
            "iteration": 0,
            "final_answer": False,
            "tool_calls": [],
            "available_tools": shopping_cart_agent_tool_descriptions,
        },
        "warehouse_manager_agent": {
            "iteration": 0,
            "final_answer": False,
            "tool_calls": [],
            "available_tools": warehouse_manager_agent_tool_descriptions,
        },
        "user_id": user_id,
        "cart_id": cart_id,
    }


def _collect_used_context(qdrant_client: QdrantClient, references: list) -> list:
    used_context = []
    seen_ids = set()
    dummy_vector = np.zeros(384).tolist()

    for item in references:
        if item.id in seen_ids:
            continue
        seen_ids.add(item.id)

        points = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=dummy_vector,
            using=EMBEDDING_MODEL_NAME,
            limit=1,
            with_payload=True,
            with_vectors=False,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="parent_asin",
                        match=MatchValue(value=item.id),
                    )
                ]
            ),
        ).points

        if not points:
            continue

        payload = points[0].payload
        image_url = payload.get("image")
        price = payload.get("price")
        if image_url:
            used_context.append(
                {
                    "image_url": image_url,
                    "price": price,
                    "description": item.description,
                }
            )

    return used_context


def run_agent(
    question: str,
    thread_id: str,
    user_id: str = "C1",
    cart_id: str = "C1",
) -> dict:
    state = _build_initial_state(question, user_id=user_id, cart_id=cart_id)
    config = {"configurable": {"thread_id": thread_id}}

    with PostgresSaver.from_conn_string(CHECKPOINTER_CONN_STRING) as checkpointer:
        graph = workflow.compile(checkpointer=checkpointer)
        result = graph.invoke(state, config)

    return result


def agent_wrapper(
    question: str,
    thread_id: str,
    user_id: str = "C1",
    cart_id: str = "C1",
) -> dict:
    qdrant_client = QdrantClient(url="http://qdrant:6333")
    result = run_agent(question, thread_id=thread_id, user_id=user_id, cart_id=cart_id)
    used_context = _collect_used_context(qdrant_client, result.get("references", []))

    return {
        "answer": result.get("answer", ""),
        "used_context": used_context,
        "trace_id": result.get("trace_id", ""),
    }


def agent_stream_wrapper(
    question: str,
    thread_id: str,
    top_k: int = 5,
    user_id: str = "C1",
    cart_id: str = "C1",
):
    def _string_for_sse(string):
        return f"data: {string}\n\n"

    def _tool_to_text(tool_call):
        name = tool_call.get("name")
        args = tool_call.get("args") or {}
        if name == "get_formatted_item_context":
            return f"Looking for items: {args.get('query', '')}."
        elif name == "get_formatted_reviews_context":
            return "Fetching user reviews..."
        elif name == "add_to_shopping_cart":
            return "Adding items to your shopping cart..."
        elif name == "remove_from_cart":
            return "Removing item from your shopping cart..."
        elif name == "get_shopping_cart":
            return "Checking your shopping cart..."
        elif name == "check_warehouse_availability":
            return "Checking warehouse availability..."
        elif name == "reserve_warehouse_items":
            return "Reserving items in the warehouse..."
        return ""

    def _process_graph_event(chunk):
        if chunk[1].get("type") != "task":
            return False

        payload = chunk[1].get("payload", {})
        node_name = payload.get("name")

        if node_name == "coordinator_agent":
            return "Planning..."
        elif node_name == "product_qna_agent":
            return "Searching product information..."
        elif node_name == "shopping_cart_agent":
            return "Managing your shopping cart..."
        elif node_name == "warehouse_manager_agent":
            return "Checking warehouse inventory..."
        elif node_name in (
            "product_qna_agent_tool_node",
            "shopping_cart_agent_tool_node",
            "warehouse_manager_agent_tool_node",
        ):
            messages = payload.get("input", {}).messages
            if not messages or not getattr(messages[-1], "tool_calls", None):
                return False
            parts = [_tool_to_text(tc) for tc in messages[-1].tool_calls]
            message = " ".join(p for p in parts if p)
            return message or False
        return False

    qdrant_client = QdrantClient(url="http://qdrant:6333")
    initial_state = _build_initial_state(question, user_id=user_id, cart_id=cart_id)
    config = {"configurable": {"thread_id": thread_id}}
    result = {}

    with PostgresSaver.from_conn_string(CHECKPOINTER_CONN_STRING) as checkpointer:
        graph = workflow.compile(checkpointer=checkpointer)

        for chunk in graph.stream(
            initial_state,
            config=config,
            stream_mode=["debug", "values"],
        ):
            processed_chunk = _process_graph_event(chunk)
            if processed_chunk:
                yield _string_for_sse(processed_chunk)

            if chunk[0] == "values":
                result = chunk[1]

    used_context = _collect_used_context(qdrant_client, result.get("references", []))

    try:
        raw_cart = get_shopping_cart(user_id=user_id, cart_id=cart_id)
        shopping_cart = [
            {
                **item,
                "price": float(item["price"]) if item.get("price") is not None else None,
                "total_price": (
                    float(item["total_price"])
                    if item.get("total_price") is not None
                    else None
                ),
            }
            for item in raw_cart
        ]
    except Exception:
        shopping_cart = []

    yield _string_for_sse(
        json.dumps(
            {
                "type": "final_answer",
                "data": {
                    "answer": result.get("answer", ""),
                    "used_context": used_context,
                    "shopping_cart": shopping_cart,
                    "trace_id": result.get("trace_id", ""),
                },
            }
        )
    )
