from qdrant_client import QdrantClient

from api.api.models import FeedbackRequest, FeedbackResponse, RAGRequest, RAGResponse, RAGUsedContext
from api.agents.graph import agent_stream_wrapper, agent_wrapper
from api.agents.tools import get_shopping_cart, remove_from_cart
from api.api.processors.submit_feedback import submit_feedback
from fastapi import Request, APIRouter
from fastapi.responses import StreamingResponse

import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

agent_router = APIRouter()
feedback_router = APIRouter()
cart_router = APIRouter()


@agent_router.post("/")
def chat(
    request: Request,
    payload: RAGRequest
) -> StreamingResponse:

    user_id = payload.user_id or payload.thread_id
    cart_id = payload.cart_id or payload.thread_id

    return StreamingResponse(
        agent_stream_wrapper(
            payload.query,
            payload.thread_id,
            user_id=user_id,
            cart_id=cart_id,
        ),
        media_type="text/event-stream"
    )


@cart_router.get("/{user_id}/{cart_id}")
def list_cart_items(user_id: str, cart_id: str):
    items = get_shopping_cart(user_id=user_id, cart_id=cart_id)
    serialized = [
        {
            **item,
            "price": float(item["price"]) if item.get("price") is not None else None,
            "total_price": (
                float(item["total_price"])
                if item.get("total_price") is not None
                else None
            ),
        }
        for item in items
    ]
    return {"items": serialized}


@cart_router.delete("/{user_id}/{cart_id}/{product_id}")
def delete_cart_item(user_id: str, cart_id: str, product_id: str):
    message = remove_from_cart(product_id=product_id, user_id=user_id, cart_id=cart_id)
    return {"message": message}

@feedback_router.post("/")
def send_feedback(
    request: Request,
    payload: FeedbackRequest
) -> FeedbackResponse:

    submit_feedback(payload.trace_id, payload.feedback_score, payload.feedback_text, payload.feedback_source_type)

    return FeedbackResponse(
        message="Success"
    )

api_router = APIRouter();
api_router.include_router(agent_router, prefix="/agent", tags=["agent"])
api_router.include_router(feedback_router, prefix="/submit_feedback", tags=["feedback"])
api_router.include_router(cart_router, prefix="/cart", tags=["cart"])
