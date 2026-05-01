from pydantic import BaseModel, EmailStr, Field
from typing import Optional, Union, Dict, Any
from datetime import date, datetime, timezone
from enum import Enum
from .enhancements import Enhancements

class DocType(Enum):
    POST = "POST"                      # Social media post
    ARTICLE = "ARTICLE"                # News article
    VIDEO = "VIDEO"                    # Video metadata

# Data source-specific metadata
# TODO: Update Frame.get_document() on adding new sources below
class YoutubeMeta(BaseModel):
    video_id: str
    channel_name: str
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    comment_count: Optional[int] = None
    duration_seconds: Optional[int] = None

class BlueskyMeta(BaseModel):
    rkey: str
    did: str
    uri: str
    parent_uri: Optional[str] = None
    root_uri: Optional[str] = None
    original_post: Dict[str, Any]

class MastodonMeta(BaseModel):
    toot_id: str
    author_handle: str
    instance: str
    replies_count: Optional[int] = None
    reblogs_count: Optional[int] = None
    favorites_count: Optional[int] = None
    
class TwitterMeta(BaseModel):
    tweet_id: str
    author_handle: str
    retweet_count: Optional[int] = None
    like_count: Optional[int] = None

class RedditMeta(BaseModel):
    submission_id: str
    parent_id: str
    comment_id: Optional[str] = None
    comment_score: Optional[int] = None

# Main data object type
class Document(BaseModel):
    id: str                                           # System unique identifier
    type: DocType                                     # Document type
    source: Optional[str] = None                      # Document source
    subsource: Optional[str] = None                   # Secondary doc source
    pub_time: datetime                                # Document publication time
    original_text: str                                # Original text in UTF-8
    metadata: Optional[Dict[str, Any]]                # Generic dict for the base metadata, if any
    platform_meta: Optional[Union[                    # Optional platform-specific metadata
        YoutubeMeta,
        TwitterMeta,
        BlueskyMeta,
        MastodonMeta,
        RedditMeta
    ]] = None  
    enhancements: Optional[Enhancements] = None       # CE-generated metadata object
    creator_email: EmailStr                           # Email address of the object creator                     
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # Automatically generated timestamp
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # Automatically generated timestamp

