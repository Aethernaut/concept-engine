from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from concept_engine.utils.retry import RetryConfig
from concept_engine.ingest_config import IngestConfig
from datetime import date, datetime, timedelta, timezone
from enum import Enum

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # concept-engine/
PACKAGE_ROOT = Path(__file__).resolve().parent         # concept-engine/concept_engine/
LLM_ROOT = PROJECT_ROOT / "llm"                        # concept-engine/llm/
USER_PROJECTS_ROOT = PROJECT_ROOT / "projects"         # concept-engine/projects/

# Display configs
NUM_TOPIC_LABEL_TERMS = 3

class TempSegPolicy(Enum):
    """Data temporal segmentation options."""
    NONE = "NONE"                                      # Do not segment (put all docs in one Frame)
    FIXED = "FIXED"                                    # Segment based on provided start date and Frame duration 
    AUTO = "AUTO"                                      # Automatically calculate based on the temporal characteristics of the data (TBD)

class TimeFramesConfig(BaseModel):
    """Specifies the temporal segmentation strategy for the project."""
    policy: TempSegPolicy = TempSegPolicy.NONE         # NONE, FIXED, AUTO
    is_dynamic: bool = False                           # Whether the project updates with new data (not yet supported)
    frames_start: Optional[datetime] = None
    frame_duration_days: Optional[int] = Field(default=7, env='DEFAULT_FRAME_DURATION_DAYS')
    frame_overlap: Optional[float] = Field(default=0.25, env='DEFAULT_FRAME_OVERLAP')
    num_active_frames: Optional[int] = Field(default=3, env='DEFAULT_NUM_ACTIVE_FRAMES')
    embedding_dim: int = Field(default=10, env='DEFAULT_EMBEDDING_DIM')      # Mid-level embedding dimension for clustering
    min_documents: int = Field(default=1000, env='DEFAULT_MIN_DOCUMENTS')    # Minimum number of documents in a Frame
    max_documents: int = Field(default=100000, env='DEFAULT_MAX_DOCUMENTS')  # Maximum number of documents in a Frame   
    stopwords: Optional[List[str]] = None             # Terms to filter out of cluster labels, e.g. search terms

    @field_validator('frames_start')
    def ensure_timezone_aware(cls, v: Optional[datetime]) -> Optional[datetime]:
        if v is None:
            return None
        if isinstance(v, date) and not isinstance(v, datetime):
            # Convert date to datetime at midnight UTC
            v = datetime.combine(v, datetime.min.time())
        if v.tzinfo is None:
            # Make naive datetime timezone-aware (UTC)
            v = v.replace(tzinfo=timezone.utc)
        return v

    @property                                       
    def frame_duration(self) -> timedelta:             # Convert Frame duration from int to timedelta days
        return timedelta(days=self.frame_duration_days)
    
    @field_validator('frame_overlap')
    def validate_frame_overlap(cls, v: float) -> float:
        if not 0.0 <= v <= 0.9:
            raise ValueError('frame_overlap must be between 0.0 and 0.9')
        return v

class ProjectConfig(BaseModel):
    """
    Specifies the overall project configuration, including data source and corresponding data processing
    strategy, temporal segmentation strategy, and project metadata.
    """
    owner: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None
    tags: List[str] = []
    force: bool = True               # Whether or not to automatically overwrite an existing project with the same name
    ingest_config: IngestConfig      # Data ingestion and processing configuration
    frames_config: TimeFramesConfig  # Temporal segmentation configuration

    # TODO: Field validators

class OpenSearchConfig(BaseModel):
    """Configuration for OpenSearch"""
    host: str = Field(default="localhost", env='OPENSEARCH_HOST')
    port: int = Field(default=9200, env='OPENSEARCH_PORT')
    user_name: str = Field(default="admin", env='OPENSEARCH_USERNAME')
    password: str = Field(default="admin", env='OPENSEARCH_PASSWORD')
    index_prefix: str = Field(default="data_", env='OPENSEARCH_INDEX_PREFIX')
    
class DataPathConfig(BaseModel):
    """Configuration for data directories"""
    input_data: Path = PROJECT_ROOT / "data"
    utils_data: Path = PROJECT_ROOT / "concept_engine/utils/data"
    project_data: Path = USER_PROJECTS_ROOT

class RetryConfigDefaults(BaseModel):
    """Default retry configuration that can be overridden via environment variables"""
    max_attempts: int = Field(default=3, env='DEFAULT_MAX_RETRIES')
    initial_delay: float = Field(default=1.0, env='DEFAULT_INITIAL_DELAY')
    max_delay: float = Field(default=30.0, env='DEFAULT_MAX_DELAY')
    exponential_base: float = Field(default=2.0, env='DEFAULT_EXPONENTIAL_BASE')
    jitter: float = Field(default=0.1, env='DEFAULT_JITTER')

class Settings(BaseSettings):
    """Main application settings"""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True
    )
    
    # Environment
    environment: str = Field(default="development", env='ENVIRONMENT')
    
    # Paths with defaults that can be overridden
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent,
        env='PROJECT_ROOT'
    )
    USER_PROJECTS_ROOT: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "projects",
        env='USER_PROJECTS_ROOT'
    )
    llm_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "llm",
        env='LLM_ROOT'
    )
    
    # OpenSearch settings
    opensearch: OpenSearchConfig = Field(default_factory=OpenSearchConfig)
    
    # Data paths
    data_paths: Dict[str, Path] = Field(default_factory=lambda: {
        "input_data": Path(__file__).resolve().parent.parent / "data",
        "utils_data": Path(__file__).resolve().parent / "utils/data",
    })

    # API settings (if needed)
    api_keys: Dict[str, str] = Field(default_factory=dict)

    # Retry configurations with environment variable overrides
    retry_defaults: RetryConfigDefaults = Field(default_factory=RetryConfigDefaults)

    @property
    def retry_configs(self) -> Dict[str, RetryConfig]:
        defaults = self.retry_defaults
        return {
            "default": RetryConfig(
                max_attempts=defaults.max_attempts,
                initial_delay=defaults.initial_delay,
                max_delay=defaults.max_delay,
                exponential_base=defaults.exponential_base,
                jitter=defaults.jitter
            ),
            "aggressive": RetryConfig(
                max_attempts=5,
                initial_delay=0.5,
                max_delay=10.0,
                exponential_base=1.5,
                jitter=0.2
            ),
            "patient": RetryConfig(
                max_attempts=10,
                initial_delay=2.0,
                max_delay=60.0,
                exponential_base=3.0,
                jitter=0.05
            )
        }

    @field_validator('project_root', 'USER_PROJECTS_ROOT', 'llm_root')
    def validate_paths(cls, v: Path) -> Path:
        if isinstance(v, str):
            v = Path(v)
        return v.resolve()

# Create settings instance
settings = Settings()

