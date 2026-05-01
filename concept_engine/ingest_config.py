# ingest_config.py
from typing import List, Dict, TypeVar, Generic, Optional
from pydantic import BaseModel, field_validator, root_validator
from concept_engine.utils.retry import RetryConfig
from pathlib import Path
from datetime import timedelta, datetime

ConfigType = TypeVar('ConfigType', bound=BaseModel)

class AdapterConfig(BaseModel, Generic[ConfigType]):
    """Configuration for a single data adapter"""
    source: str            # E.g., "rss", "bluesky", "twitter"
    config: ConfigType     # Type-safe adapter-specific configuration

    @root_validator(pre=True)
    def validate_config(cls, values):
        source = values.get('source')
        config = values.get('config')
        if source == 'bluesky_ih':
            values['config'] = BlueskyIHAdapterConfig(**config)
        elif source == 'bluesky':
            values['config'] = BlueskyAdapterConfig(**config)
        elif source == 'reddit':
            values['config'] = RedditAdapterConfig(**config)
        elif source == 'twenty_newsgroups':
            values['config'] = TwentyNewsgroupsAdapterConfig(**config)
        # elif source == 'rss':
        #     values['config'] = RssAdapterConfig(**config)
        else:
            raise ValueError(f"Unknown adapter source: {source}")
        return values

class PipelineConfig(BaseModel):
    """Configuration for the document processing pipeline"""
    components: List[str]  # Names of registered processors to use
    configs: List[Dict]    # Corresponding configurations for each component

class IngestConfig(BaseModel, Generic[ConfigType]):
    """Complete ingestion configuration"""
    adapter: AdapterConfig[ConfigType]
    pipeline: PipelineConfig

class BlueskyIHAdapterConfig(BaseModel):
    """Configuration for the Bluesky International Harvester adapter.
    
    This configuration class provides parameters for connecting to the International Harvester
    database and querying Bluesky posts.
    
    Args:
        database_url: URL for connecting to the International Harvester database
        filter_name: Optional name of filter to use for querying posts
        search_term: Optional search term to match in post content
        start_time: Optional start time for filtering posts
        end_time: Optional end time for filtering posts
        max_docs: Maximum number of documents to retrieve (default: 1000)
        retry_config: Optional retry configuration for database operations
        max_doc_chars: The max number of characters in a document; the remainder will be truncated
        min_doc_words: The min number of words in a document; doc is skipped if below this threshold
    """
    
    database_url: str
    filter_name: Optional[str] = None
    search_term: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    max_docs: int = 1000
    retry_config: Optional[RetryConfig] = RetryConfig()  # Set default RetryConfig
    max_doc_chars: int = 1000
    min_doc_words: int = 10
    
    @field_validator('database_url')
    def url_must_be_valid(cls, v):
        if not v.startswith(('postgresql://', 'postgres://')):
            raise ValueError('Database URL must be a valid PostgreSQL connection string')
        return v

# Data adapter-specific configurations
class BlueskyAdapterConfig(BaseModel):
    filepath: Path
    max_docs: int=1000                            # The max number of documents to load
    max_doc_chars: int=1000                              # The max number of characters in a document; the remainder will be truncated
    min_doc_words: int=10                                # The min number of words in a document; doc is skipped if below this threshold
    polling_interval: Optional[timedelta]=None           # The frequency at which the data source should be polled for new data; "None"==load once
    retry_config: Optional[RetryConfig] = RetryConfig()  # The retry configuration for the adapter
    
    # Auth not required for file-based ingestion
    # handle: str
    # api_url: str
    # auth_token: Optional[str] = None
    # Check to make sure the data directory exists

    @field_validator('filepath')
    def directory_must_exist(cls, v):
        if not Path(v).is_dir():
            raise ValueError(f'Directory {v} does not exist')
        return v

class TwentyNewsgroupsAdapterConfig(BaseModel):
    filepath: Path
    max_docs: int=1000                            # The max number of documents to load
    max_doc_chars: int=500                               # The max number of characters in a document; the remainder will be truncated
    min_doc_words: int=10                                # The min number of words in a document; doc is skipped if below this threshold
    polling_interval: Optional[timedelta]=None           # The frequency at which the data source should be polled for new data; "None"==load once
    retry_config: Optional[RetryConfig] = RetryConfig()  # The retry configuration for the adapter

    # Check to make sure the file exists
    @field_validator('filepath')
    def file_must_exist(cls, v):
        if not Path(v).is_file():
            raise ValueError(f'File {v} does not exist')
        return v

class RedditAdapterConfig(BaseModel):
    """
    Configuration for the Reddit adapter.
    
    Attributes:
        filepath: Path to the directory containing Reddit CSV files
        max_doc_chars: Maximum number of characters to include in a document
        min_doc_words: Minimum number of words required for a document to be included
        max_docs: Maximum number of documents to return (None for unlimited)
    """
    filepath: Path
    max_doc_chars: int = 5000
    min_doc_words: int = 10
    max_docs: Optional[int] = None
    retry_config: Optional[RetryConfig] = RetryConfig()  

    @field_validator('filepath')
    def directory_must_exist(cls, v):
        path = Path(v)
        if not path.is_dir():
            raise ValueError(f'Path {v} is not a directory or does not exist')
        return v
