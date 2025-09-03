from pydantic import BaseModel, Field
from typing import List, Optional, Union

from src.rag.retriever import Resource


class ContentItem(BaseModel):
    type: str = Field(
        ..., description="The type of content (text, image, etc.)"
    )
    text: Optional[str] = Field(
        None, description="The text content if type is 'text'"
    )
    image_url: Optional[str] = Field(
        None, description="The image URL if type is 'image'"
    )


class ChatMessage(BaseModel):
    role: str = Field(
        ..., description="The role of the message sender (user or assistant)"
    )
    content: Union[str, List[ContentItem]] = Field(
        ..., description="The content of the message, either a string or a list of content items"
    )


class ChatRequest(BaseModel):
    thread_id: Optional[str] = Field(
        "__default__", description="A specific conversation identifier"
    )
    messages: Optional[List[ChatMessage]] = Field(
        [], description="History of messages between the user and the assistant"
    )
    user_id: Optional[str] = Field(
        "__default__", description="The user ID"
    )
    resources: Optional[List[Resource]] = Field(
        [], description="Resources to be used for the research"
    )
