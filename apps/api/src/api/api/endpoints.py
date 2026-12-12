from qdrant_client import QdrantClient

from api.api.models import FeedbackRequest, FeedbackResponse, RAGRequest, RAGResponse, RAGUsedContext
from api.agents.graph import agent_stream_wrapper, agent_wrapper
from api.api.processors.submit_feedback import submit_feedback
from fastapi import Request, APIRouter
from fastapi.responses import StreamingResponse

import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

rag_router = APIRouter()
feedback_router = APIRouter()


@rag_router.post("/")
def chat(
    request: Request,
    payload: RAGRequest
) -> StreamingResponse:

    return StreamingResponse(
        agent_stream_wrapper(payload.query, payload.thread_id),
        media_type="text/event-stream"
    )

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
api_router.include_router(rag_router, prefix="/rag", tags=["rag"])
api_router.include_router(feedback_router, prefix="/submit_feedback", tags=["feedback"])
