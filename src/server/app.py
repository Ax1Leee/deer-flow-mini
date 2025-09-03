import json
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, BaseMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from mem0 import MemoryClient
from typing import Annotated, List, cast
from uuid import uuid4

from src.agents.supervisor import supervisor
from src.rag import build_retriever, Resource
from src.server.chat_request import (
    ChatRequest,
)
from src.server.rag_request import (
    RAGResourceRequest,
    RAGResourcesResponse,
)
from src.utils.json_utils import sanitize_args

app = FastAPI(
    title="DeerFlowMini API",
    description="API for DeerFlowMini",
    version="0.1.0",
)

graph = supervisor

load_dotenv()

logger = logging.getLogger(__name__)

mem0 = MemoryClient()


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    thread_id = request.thread_id
    if thread_id == "__default__":
        thread_id = str(uuid4())

    return StreamingResponse(
        _astream_workflow_generator(
            thread_id,
            request.model_dump()["messages"],
            request.user_id,
            request.resources,
        ),
        media_type="text/event-stream",
    )


async def _astream_workflow_generator(
    thread_id: str,
    messages: List[dict],
    user_id: str,
    resources: List[Resource],
):
    # Prepare workflow input
    workflow_input = {
        "messages": messages,
        "user_id": user_id,
        "resources": resources,
        "context": "",
    }

    try:
        # Retrieve relevant memories
        memories = mem0.search(messages[-1]["content"], user_id=user_id, output_format='v1.1')

        # Handle dict response format
        memory_list = memories['results']

        if memory_list:
            context = "Relevant information from previous conversations:\n"
            for memory in memory_list:
                context += f"- {memory['memory']}\n"
            
            workflow_input["context"] = context

    except Exception as e:
        logger.error(f"Error in mem0: {e}")

    # Prepare workflow config
    workflow_config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    conn_string = os.getenv("DB_URI")
    async with AsyncPostgresSaver.from_conn_string(conn_string) as checkpointer:
        await checkpointer.setup()
        graph.checkpointer = checkpointer
        async for event in _stream_graph_events(
            graph, workflow_input, workflow_config, thread_id
        ):
            yield event


async def _stream_graph_events(
    graph_instance, workflow_input, workflow_config, thread_id
):
    """Stream events from the graph and process them."""
    async for agent, mode, event_data in graph_instance.astream(
        workflow_input,
        config=workflow_config,
        stream_mode=["messages", "values"],
        subgraphs=True,
    ):
        if mode == "values":
            response = event_data["messages"][-1]
            continue

        message_chunk, message_metadata = cast(
            tuple[BaseMessage, dict[str, any]], event_data
        )

        async for event in _process_message_chunk(
            agent, message_chunk, message_metadata, thread_id
        ):
            yield event
    
    # Store the interaction in Mem0
    try:
        interaction = [
            {
                "role": "user",
                "content": workflow_input["messages"][-1]["content"]
            },
            {
                "role": "assistant",
                "content": response.content
            }
        ]
        result = mem0.add(interaction, user_id=workflow_input["user_id"], output_format='v1.1')
        logger.info(f"Memory saved: {len(result.get('results', []))} memories added")
    except Exception as e:
        logger.error(f"Error saving memory: {e}")


async def _process_message_chunk(agent, message_chunk, message_metadata, thread_id):
    """Process a single message chunk and yield appropriate events."""
    agent_name = _get_agent_name(agent, message_metadata)
    event_stream_message = _create_event_stream_message(
        agent_name, message_chunk, message_metadata, thread_id
    )

    if isinstance(message_chunk, ToolMessage):
        # Tool Message - Return the result of the tool call
        event_stream_message["tool_call_id"] = message_chunk.tool_call_id
        yield _make_event("tool_call_result", event_stream_message)
    elif isinstance(message_chunk, AIMessageChunk):
        # AI Message - Raw message tokens
        if message_chunk.tool_calls:
            # AI Message - Tool Call
            event_stream_message["tool_calls"] = message_chunk.tool_calls
            event_stream_message["tool_call_chunks"] = _process_tool_call_chunks(
                message_chunk.tool_call_chunks
            )
            yield _make_event("tool_calls", event_stream_message)
        elif message_chunk.tool_call_chunks:
            # AI Message - Tool Call Chunks
            event_stream_message["tool_call_chunks"] = _process_tool_call_chunks(
                message_chunk.tool_call_chunks
            )
            yield _make_event("tool_call_chunks", event_stream_message)
        else:
            # AI Message - Raw message tokens
            yield _make_event("message_chunk", event_stream_message)


def _get_agent_name(agent, message_metadata):
    """Extract agent name from agent tuple."""
    agent_name = "unknown"
    if agent and len(agent) > 0:
        agent_name = agent[0].split(":")[0] if ":" in agent[0] else agent[0]
    else:
        agent_name = message_metadata.get("langgraph_node", "unknown")
    return agent_name


def _create_event_stream_message(
    agent_name, message_chunk, message_metadata, thread_id
):
    """Create base event stream message."""
    event_stream_message = {
        "thread_id": thread_id,
        "agent": agent_name,
        "id": message_chunk.id,
        "role": "assistant",
        "checkpoint_ns": message_metadata.get("checkpoint_ns", ""),
        "langgraph_node": message_metadata.get("langgraph_node", ""),
        "langgraph_path": message_metadata.get("langgraph_path", ""),
        "langgraph_step": message_metadata.get("langgraph_step", ""),
        "content": message_chunk.content,
    }

    # Add optional fields
    if message_chunk.additional_kwargs.get("reasoning_content"):
        event_stream_message["reasoning_content"] = message_chunk.additional_kwargs[
            "reasoning_content"
        ]

    if message_chunk.response_metadata.get("finish_reason"):
        event_stream_message["finish_reason"] = message_chunk.response_metadata.get(
            "finish_reason"
        )

    return event_stream_message


def _make_event(event_type: str, data: dict[str, any]):
    if data.get("content") == "":
        data.pop("content")
    # Ensure JSON serialization with proper encoding
    try:
        json_data = json.dumps(data, ensure_ascii=False)
        return f"event: {event_type}\ndata: {json_data}\n\n"
    except (TypeError, ValueError) as e:
        logger.error(f"Error serializing event data: {e}")
        # Return a safe error event
        error_data = json.dumps({"error": "Serialization failed"}, ensure_ascii=False)
        return f"event: error\ndata: {error_data}\n\n"


def _process_tool_call_chunks(tool_call_chunks):
    """Process tool call chunks and sanitize arguments."""
    chunks = []
    for chunk in tool_call_chunks:
        chunks.append(
            {
                "name": chunk.get("name", ""),
                "args": sanitize_args(chunk.get("args", "")),
                "id": chunk.get("id", ""),
                "index": chunk.get("index", 0),
                "type": chunk.get("type", ""),
            }
        )
    return chunks


@app.get("/api/rag/resources", response_model=RAGResourcesResponse)
async def rag_resources(request: Annotated[RAGResourceRequest, Query()]):
    """Get the resources of the RAG."""
    retriever = build_retriever()
    if retriever:
        return RAGResourcesResponse(resources=retriever.list_resources(request.query))
    return RAGResourcesResponse(resources=[])
