from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
from concept_engine.config import TempSegPolicy
from concept_engine.utils.retry import RetryConfig

class UserCreate(BaseModel):
    name: str

class UserResponse(BaseModel):
    name: str
    created_at: datetime

class TimeFramesConfigRequest(BaseModel):
    policy: TempSegPolicy = TempSegPolicy.NONE
    is_dynamic: bool = False
    frames_start: Optional[datetime] = None
    frame_duration_days: Optional[int] = 7
    frame_overlap: Optional[float] = 0.25
    num_active_frames: Optional[int] = 3
    embedding_dim: int = 10
    min_documents: int = 1000
    max_documents: int = 100000
    stopwords: Optional[List[str]] = None

# Adapter Configurations
class BlueskyIHAdapterConfig(BaseModel):
    database_url: str
    filter_name: Optional[str] = None
    search_term: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    max_docs: int = 1000
    retry_config: Optional[RetryConfig] = RetryConfig()
    max_doc_chars: int = 1000
    min_doc_words: int = 10

class BlueskyAdapterConfig(BaseModel):
    filepath: Path
    max_docs: int = 1000
    max_doc_chars: int = 1000
    min_doc_words: int = 10
    polling_interval: Optional[timedelta] = None
    retry_config: Optional[RetryConfig] = RetryConfig()

class TwentyNewsgroupsAdapterConfig(BaseModel):
    filepath: Path
    max_docs: int = 1000
    max_doc_chars: int = 500
    min_doc_words: int = 10
    polling_interval: Optional[timedelta] = None
    retry_config: Optional[RetryConfig] = RetryConfig()

class RedditAdapterConfig(BaseModel):
    filepath: Path
    max_doc_chars: int = 5000
    min_doc_words: int = 10
    max_docs: Optional[int] = None
    retry_config: Optional[RetryConfig] = RetryConfig()

class RssAdapterConfig(BaseModel):
    feed_url: str
    refresh_interval: int = 300

# Pipeline Configuration
class PipelineConfig(BaseModel):
    components: List[str]  # Names of registered processors to use
    configs: List[Dict]    # Corresponding configurations for each component

# Adapter Configuration
class AdapterConfig(BaseModel):
    source: str  # E.g., "rss", "bluesky", "twitter"
    config: Union[
        BlueskyIHAdapterConfig,
        BlueskyAdapterConfig,
        TwentyNewsgroupsAdapterConfig,
        RedditAdapterConfig,
        RssAdapterConfig
    ]

# Complete Ingest Configuration
class IngestConfigRequest(BaseModel):
    adapter: AdapterConfig
    pipeline: PipelineConfig

class ProjectCreate(BaseModel):
    user_name: str
    project_name: str
    description: str
    tags: List[str]
    ingest_config: IngestConfigRequest
    frames_config: TimeFramesConfigRequest
    force: bool = False

class ProjectResponse(BaseModel):
    owner: str
    name: str
    description: str
    tags: List[str]
    status: str
    created_at: datetime
    updated_at: datetime

class ProjectListResponse(BaseModel):
    projects: List[str]

class ErrorResponse(BaseModel):
    detail: str 