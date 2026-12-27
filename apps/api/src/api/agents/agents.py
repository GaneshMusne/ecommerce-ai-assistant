from operator import add
import os
from typing import Annotated, Any, Dict, List

import instructor
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import get_current_run_tree, traceable
from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from api.agents.utils.prompt_management import prompt_template_config
from api.agents.utils.utils import format_ai_message

MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
PROVIDER = "openrouter"

client = instructor.from_openai(
    OpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    ),
    mode=instructor.Mode.JSON,
)


### Shared State and Tool Call Models

class AppendArgs(BaseModel):
    query: str = Field(
        description="The query to get the top k context for"
    )
    top_k: int = Field(
        default=10,
        description="The number of context chunks to retrieve"
    )
    item_list: List[str] = Field(
        default_factory=list,
        description="Product IDs to filter review search to; required for get_formatted_reviews_context"
    )


class ToolCall(BaseModel):
    name: str
    arguments: AppendArgs


class CartItem(BaseModel):
    product_id: str = Field(description="Product ID (ASIN) to add to the shopping cart")
    quantity: int = Field(description="Quantity of the product to add")


class AddToCartArgs(BaseModel):
    items: List[CartItem] = Field(description="List of items with product_id and quantity")
    user_id: str = Field(description="The id of the user")
    cart_id: str = Field(description="The id of the shopping cart")


class RemoveFromCartArgs(BaseModel):
    product_id: str = Field(description="Product identifier to remove")
    user_id: str = Field(description="User identifier")
    cart_id: str = Field(description="Cart identifier")


class GetCartArgs(BaseModel):
    user_id: str = Field(description="User identifier")
    cart_id: str = Field(description="Cart identifier")


class ShoppingCartToolCall(BaseModel):
    name: str
    arguments: AddToCartArgs | RemoveFromCartArgs | GetCartArgs


class CheckAvailabilityArgs(BaseModel):
    items: List[CartItem] = Field(description="List of items with product_id and quantity")


class ReservationItem(BaseModel):
    warehouse_id: str = Field(description="Warehouse identifier")
    product_id: str = Field(description="Product ID (ASIN) to reserve")
    quantity: int = Field(description="Quantity to reserve")


class ReserveItemsArgs(BaseModel):
    reservations: List[ReservationItem] = Field(description="List of warehouse reservations")


class WarehouseToolCall(BaseModel):
    name: str
    arguments: CheckAvailabilityArgs | ReserveItemsArgs


class AgentUsedContext(BaseModel):
    id: str = Field(description="ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")


class AgentProperties(BaseModel):
    iteration: int = 0
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall | ShoppingCartToolCall | WarehouseToolCall] = []
    final_answer: bool = False


class Delegation(BaseModel):
    agent: str
    task: str


class CoordinatorProperties(BaseModel):
    final_answer: bool = False
    iteration: int = 0
    plan: List[Delegation] = []
    next_agent: str = ""


class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    user_intent: str = ""
    message: str = ""
    answer: str = ""
    references: Annotated[List[AgentUsedContext], add] = []
    product_qna_agent: AgentProperties = AgentProperties()
    shopping_cart_agent: AgentProperties = AgentProperties()
    warehouse_manager_agent: AgentProperties = AgentProperties()
    coordinator_agent: CoordinatorProperties = CoordinatorProperties()
    user_id: str = ""
    cart_id: str = ""
    trace_id: str = ""


### Agent Response Models

class QnAAgentResponse(BaseModel):
    answer: str
    references: list[AgentUsedContext] = Field(description="List of items used to answer the question")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []


class ShoppingCartAgentResponse(BaseModel):
    answer: str
    final_answer: bool = False
    tool_calls: List[ShoppingCartToolCall] = []


class WarehouseManagerAgentResponse(BaseModel):
    answer: str
    final_answer: bool = False
    tool_calls: List[WarehouseToolCall] = []


class CoordinatorAgentResponse(BaseModel):
    next_agent: str
    plan: List[Delegation]
    final_answer: bool = False
    answer: str = ""

    @model_validator(mode="after")
    def validate_routing(self):
        if not self.final_answer and self.next_agent not in (
            "product_qna_agent",
            "shopping_cart_agent",
            "warehouse_manager_agent",
        ):
            raise ValueError(
                "When final_answer is false, next_agent must be one of: "
                "product_qna_agent, shopping_cart_agent, warehouse_manager_agent."
            )
        if self.final_answer and self.next_agent != "":
            raise ValueError("When final_answer is true, next_agent must be empty string ''.")
        return self


### Helpers

def _build_conversation(messages: List[Any]) -> List[Any]:
    conversation = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation.append({
                "role": "user",
                "content": msg.content
            })
        elif isinstance(msg, AIMessage):
            conversation.append({
                "role": "assistant",
                "content": msg.content or ""
            })
        elif isinstance(msg, ToolMessage):
            conversation.append({
                "role": "user",
                "content": f"Tool result ({msg.name}): {msg.content}"
            })
        else:
            conversation.append(msg)
    return conversation


def _record_usage_metadata(raw_response: Any) -> str:
    current_run = get_current_run_tree()
    if not current_run:
        return ""

    usage = getattr(raw_response, "usage", None)
    if usage is not None:
        current_run.metadata["usage_metadata"] = {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
    return str(getattr(current_run, "trace_id", current_run.id))


### Product QA Agent

@traceable(
    name="product_qna_agent",
    run_type="llm",
    metadata={"ls_provider": PROVIDER, "ls_model_name": MODEL}
)
def product_qna_agent(state: State) -> dict:

    template = prompt_template_config("api/agents/prompts/product_qna_agent.yaml", "product_qna_agent")

    prompt = template.render(
        available_tools=state.product_qna_agent.available_tools
    )

    conversation = _build_conversation(state.messages)

    response, raw_response = client.create_with_completion(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=QnAAgentResponse
    )

    _record_usage_metadata(raw_response)

    ai_message = format_ai_message(response)

    return {
        "messages": [ai_message],
        "product_qna_agent": {
            "tool_calls": response.tool_calls,
            "iteration": state.product_qna_agent.iteration + 1,
            "final_answer": response.final_answer,
            "available_tools": state.product_qna_agent.available_tools
        },
        "answer": response.answer,
        "references": response.references
    }


### Shopping Cart Agent

@traceable(
    name="shopping_cart_agent",
    run_type="llm",
    metadata={"ls_provider": PROVIDER, "ls_model_name": MODEL}
)
def shopping_cart_agent(state: State) -> dict:

    template = prompt_template_config(
        "api/agents/prompts/shopping_cart_agent.yaml",
        "shopping_cart_agent"
    )

    prompt = template.render(
        available_tools=state.shopping_cart_agent.available_tools,
        user_id=state.user_id,
        cart_id=state.cart_id
    )

    conversation = _build_conversation(state.messages)

    response, raw_response = client.create_with_completion(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=ShoppingCartAgentResponse
    )

    _record_usage_metadata(raw_response)

    ai_message = format_ai_message(response)

    return {
        "messages": [ai_message],
        "shopping_cart_agent": {
            "tool_calls": response.tool_calls,
            "iteration": state.shopping_cart_agent.iteration + 1,
            "final_answer": response.final_answer,
            "available_tools": state.shopping_cart_agent.available_tools
        },
        "answer": response.answer
    }


### Warehouse Manager Agent

@traceable(
    name="warehouse_manager_agent",
    run_type="llm",
    metadata={"ls_provider": PROVIDER, "ls_model_name": MODEL}
)
def warehouse_manager_agent(state: State) -> dict:

    template = prompt_template_config(
        "api/agents/prompts/warehouse_manager_agent.yaml",
        "warehouse_manager_agent"
    )

    prompt = template.render(
        available_tools=state.warehouse_manager_agent.available_tools,
        user_id=state.user_id,
        cart_id=state.cart_id
    )

    conversation = _build_conversation(state.messages)

    response, raw_response = client.create_with_completion(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=WarehouseManagerAgentResponse
    )

    _record_usage_metadata(raw_response)

    ai_message = format_ai_message(response)

    return {
        "messages": [ai_message],
        "warehouse_manager_agent": {
            "tool_calls": response.tool_calls,
            "iteration": state.warehouse_manager_agent.iteration + 1,
            "final_answer": response.final_answer,
            "available_tools": state.warehouse_manager_agent.available_tools
        },
        "answer": response.answer
    }


### Coordinator Agent

@traceable(
    name="coordinator_agent",
    run_type="llm",
    metadata={"ls_provider": PROVIDER, "ls_model_name": MODEL}
)
def coordinator_agent(state: State) -> dict:

    template = prompt_template_config(
        "api/agents/prompts/coordinator_agent.yaml",
        "coordinator_agent"
    )

    prompt = template.render()

    conversation = _build_conversation(state.messages)

    response, raw_response = client.create_with_completion(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=CoordinatorAgentResponse
    )

    trace_id = _record_usage_metadata(raw_response)

    if response.final_answer:
        ai_message = [AIMessage(content=response.answer)]
    else:
        ai_message = []

    return {
        "messages": ai_message,
        "coordinator_agent": {
            "final_answer": response.final_answer,
            "iteration": state.coordinator_agent.iteration + 1,
            "plan": response.plan,
            "next_agent": response.next_agent
        },
        "answer": response.answer,
        "trace_id": trace_id
    }
