
from concept_engine.config import ProjectConfig
from concept_engine.models.metadata import ProjectMetadata
from concept_engine.core.frame_manager import FrameManager
from concept_engine.core.frame import Frame
from concept_engine.core.ingest_manager import IngestManager
from concept_engine.ingest.processors.pipeline import ProcessingResult
from concept_engine.utils.errors import IngestStatus
from concept_engine.utils.helpers import sanitize_name

from pathlib import Path
from datetime import datetime
# from pydantic import BaseModel, Field
from typing import List, Optional
import json
import getpass
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class Project:
    """
    Manages data ingestion, processing, storage and access for an individual
    project.
    
    Each project has its own directory structure with subdirectories for
    data, logs, and models, along with project-specific logging.
    """
    def __init__(self, 
                 project_config: ProjectConfig, 
                 project_dir: Path,
                 ) -> None:
        """
        Initialize a project with its directory structure and metadata.
        
        Args:
            project_config: The project's ingest and temporal management configuration
            project_dir: Path to the project's root directory on disk
        """

        self.owner = project_config.owner
        self.name = project_config.name
        self.project_dir = project_dir
        self.description = project_config.description
        self.tags = project_config.tags or []
        self.metadata_file = project_dir / "p_meta.json"
        self.ingest_config = project_config.ingest_config
        self.frames_config = project_config.frames_config

        # Create project subdirectories
        self.paths = {
            'data': self.project_dir / 'data',
            'logs': self.project_dir / 'logs',
            'models': self.project_dir / 'models',
        }
        
        for dir in self.paths.values():
            dir.mkdir(parents=True, exist_ok=True)
            
        # Initialize or load project metadata
        self.metadata = self._load_metadata() or ProjectMetadata(
            name=self.name,
            creator=getpass.getuser()
        )
        self._save_metadata()
            
        # Initialize project-specific logger
        self.logger = ProjectLogger(self.paths['logs'], self.name)

        # Initialize project IngestManager
        self.ingest_manager = IngestManager(self.ingest_config, self.logger)

        # Initialize project FrameManager
        self.frame_manager = FrameManager(self.frames_config, self.project_dir, self.logger)

        self.logger.info(f'Created project "{self.name}"')

    async def get_data(self, query: str = None, limit: int = None) -> ProcessingResult:

        self.logger.info(f"Loading data from {self.ingest_config.adapter.source}")
 
        # Trigger ingestion
        result = await self.ingest_manager.process_source()

        if result.status == IngestStatus.SUCCESS:
            self.logger.info(f"Successfully loaded and processed {len(result.data)} valid docs from {self.ingest_config.adapter.source}")
        else:
            self.logger.error(f"Failed to load and process docs from {self.ingest_config.adapter.source}")

        # Convert the resulting list of Pydantic Documents to a dataframe
        df = pd.DataFrame([
            {
                'id': doc.id,
                'type': doc.type.value,               # Convert enums to strings
                'source': doc.source,
                'subsource': doc.subsource,
                'pub_time': doc.pub_time,
                'original_text': doc.original_text,
                'creator_email': doc.creator_email,
                'created_at': doc.created_at,
                'updated_at': doc.updated_at,
                # Convert nested pydantic objects to JSON, automatically converting nested enums to strings
                'metadata': doc.metadata.model_dump(mode='json') if doc.metadata else None,
                'enhancements': doc.enhancements.model_dump(mode='json') if doc.enhancements else None
            }
            for doc in result.data
        ])
        df.sort_values('pub_time', ascending=False, inplace=True)

        # Save cleaned & processed data to a parquet file
        self.write_data_df(df) 

        # Chop the data into Frames
        self.frame_manager.build_frames()

        return result.status

    def _load_metadata(self) -> Optional[ProjectMetadata]:
        """Load project metadata from file if it exists."""
        try:
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                return ProjectMetadata(**data)
        except Exception as e:
            self.logger.error(f"Failed to load project metadata: {str(e)}")
        return None
        
    def _save_metadata(self) -> None:
        """Save current project metadata to file."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata.model_dump(), f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save project metadata: {str(e)}")
            
    def update_metadata(self, **kwargs) -> None:
        """
        Update project metadata fields.
        
        Args:
            **kwargs: Key-value pairs of metadata fields to update
        """
        self.metadata = self.metadata.model_copy(
            update=dict(updated_at=datetime.utcnow(), **kwargs)
        )
        self._save_metadata()
        self.logger.info(f"Updated project metadata: {', '.join(kwargs.keys())}")
        
    def add_tags(self, *tags: str) -> None:
        """Add tags to project metadata."""
        current_tags = set(self.metadata.tags)
        current_tags.update(tags)
        self.update_metadata(tags=list(current_tags))
        
    def remove_tags(self, *tags: str) -> None:
        """Remove tags from project metadata."""
        current_tags = set(self.metadata.tags)
        current_tags.difference_update(tags)
        self.update_metadata(tags=list(current_tags))
        
    def archive(self) -> None:
        """Mark project as archived."""
        self.update_metadata(status="archived")
        
    def activate(self) -> None:
        """Mark project as active."""
        self.update_metadata(status="active")

    def write_data_df(self, df: pd.DataFrame) -> Path:
        """
        Write a dataframe to the project's data directory as a parquet file.
        
        Args:
            df: DataFrame to save
            
        Returns:
            Path to the saved file
        """
        data_filename = f"{sanitize_name(self.name)}_{len(df)}.parquet"
        self.data_filepath = self.paths['data'] / data_filename

        try:
            df.to_parquet(self.data_filepath)
            self.logger.info(f"Successfully saved processed data file to {self.data_filepath}")
            return self.data_filepath
        except Exception as e:
            self.logger.error(f"Failed to save processed data file: {str(e)}")
            raise

    def read_data_df(self) -> pd.DataFrame:
        """
        Read a parquet file from project's data directory.
        
        Args:
            filename: Name of the file to read
            
        Returns:
            DataFrame containing the file contents
        """

        filepath = self.data_filepath

        try:
            df = pd.read_parquet(filepath)
            self.logger.info(f"Successfully read data file from {filepath}")
            return df
        except Exception as e:
            self.logger.error(f"Failed to read data file: {str(e)}")
            raise

class ProjectLogger:
    """
    Manages project-specific logging with both file and console handlers. INFO messages 
    are printed to both the project log file and the console. DEBUG messages are only printed 
    to the project log file.
    """
    
    def __init__(self, log_dir: Path, project_name: str):
        project_name = sanitize_name(project_name)
        self.logger = logging.getLogger(f"project.{project_name}")
        self.logger.propagate = False
        self.logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"{project_name}_{timestamp}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
    
    def debug(self, msg: str) -> None:
        self.logger.debug(msg)
        
    def info(self, msg: str) -> None:
        self.logger.info(msg)
        
    def warning(self, msg: str) -> None:
        self.logger.warning(msg)
        
    def error(self, msg: str) -> None:
        self.logger.error(msg)