from operator import add

from jinja2 import Template
from langsmith import get_current_run_tree, traceable
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
import instructor
from pydantic import BaseModel, Field
from typing import Dict, Any, Annotated, List

from api.agents.utils.prompt_management import prompt_template_config
from api.agents.utils.utils import format_ai_message

import os
GEMINI_MODEL = os.getenv("GEMINI_MODEL_KEY", "google/gemini-3.5-flash-lite")

### QA Agent Models
class AppendArgs(BaseModel):
    query: str = Field(
        description="The query to get the top k context for"
    )
    top_k: int = Field(
        description="The number of context chunks to retrieve, works best with 5 or more"
    )
    item_list: list[str] | None = Field(
        default=None,
        description="Product IDs returned by get_formatted_item_context; required for review searches.",
    )

class ToolCall(BaseModel):
    name: str
    arguments: AppendArgs

class RAGUsedContext(BaseModel):
    id: str = Field(description="ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")

class AgentResponse(BaseModel):
    answer: str
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []

class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    question_relevant: bool = False
    message: str = ""
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []
    final_answer: bool = False
    references: Annotated[List[RAGUsedContext], add] = []

## Intent Router Response Model
class IntentRouterResponse(BaseModel):
    question_relevant: bool
    answer: str

## Agent Node
@traceable(
    name="agent_node",
    run_type="llm",
    metadata={"ls_provider": "gemini", "ls_model_name": "gemini-3.5-flash-lite"}
)
def agent_node(state) -> dict:

    template = prompt_template_config("api/agents/prompts/qa_agent.yaml", "qa_agent")

    prompt = template.render(
        available_tools=state.available_tools
    )

    messages = state.messages

    conversation = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation.append({
                "role": "user",
                "content": msg.content
            })

        elif isinstance(msg, AIMessage):
            conversation.append({
                "role": "system",
                "content": msg.content
            })

        elif isinstance(msg, ToolMessage):
            conversation.append({
                "role": "user",
                "content": f"Tool result ({msg.name}): {msg.content}"
            })
        else:
            conversation.append(msg)

    client = instructor.from_provider(
        GEMINI_MODEL,
        mode=instructor.Mode.TOOLS
    )

    response, raw_response = client.create_with_completion(
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=AgentResponse
    )

    ai_message = format_ai_message(response)

    
    return {
        "messages": [ai_message],
        "tool_calls": response.tool_calls,
        "iteration": state.iteration + 1,
        "answer": response.answer,
        "final_answer": response.final_answer,
        "references": response.references
    }

# Intent Router Agent Node

@traceable(
    name="route_intent",
    run_type="llm",
    metadata={"ls_provider": "gemini", "ls_model_name": "gemini-3.5-flash-lite"}
)
def intent_router_node(state) -> dict:

    template = prompt_template_config("api/agents/prompts/intent_router_agent.yaml", "intent_agent_router")
    prompt = template.render()

    messages = state.messages
    conversation = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation.append({
                "role": "user",
                "content": msg.content
            })

        elif isinstance(msg, AIMessage):
            conversation.append({
                "role": "system",
                "content": msg.content
            })

        elif isinstance(msg, ToolMessage):
            conversation.append({
                "role": "user",
                "content": f"Tool result ({msg.name}): {msg.content}"
            })
        else:
            conversation.append(msg)
    
    client = instructor.from_provider(
        GEMINI_MODEL,
        mode=instructor.Mode.TOOLS
    )

    response, raw_response = client.create_with_completion(
        messages=[
            {"role": "user", "content": prompt},
            *conversation
        ],
        response_model=IntentRouterResponse
    )

    current_run = get_current_run_tree()
    if current_run:
        current_run.metadata["usage_metadata"] = {
            "input_tokens": raw_response.usage_metadata.prompt_token_count,
            "output_tokens": raw_response.usage_metadata.candidates_token_count,
            "total_tokens": raw_response.usage_metadata.total_token_count,
        }
        trace_id = str(getattr(current_run, "trace_id", current_run.id))
    else:
        trace_id = ""
    
    return {
        "question_relevant": response.question_relevant,
        "answer": response.answer,
        "trace_id": trace_id
    }
