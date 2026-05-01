# from concept_engine.models.metadata import ProjectMetadata
from concept_engine.models.enhancements import Enhancements
from concept_engine.models.document import (
    Document, 
    YoutubeMeta, 
    TwitterMeta, 
    BlueskyMeta,
    RedditMeta
)
from concept_engine.models.topic import Topic
from concept_engine.models.document import Document
from concept_engine.core.interfaces import FrameVisitor, FrameInterface
from datetime import datetime, date, timezone
from pathlib import Path
import logging
from typing import Any, Dict, List, Union, Optional
# from collections import defaultdict
# from pydantic import BaseModel, field_validator, ValidationInfo
from pandas import DataFrame
import pandas as pd
import numpy as np
import json

logger = logging.getLogger(__name__)

class Frame(FrameInterface):
    """
    Manages a collection of Documents that were all published in the same time frame.
    """
    def __init__(self, id: str, data_dir: Path, docs_df: DataFrame=pd.DataFrame(), sequence_num: int=0, start_time: date=None, end_time: date=None):
        self._id = id
        self._data_dir = data_dir                                # The path to the Frame's project directory
        self._start_time = start_time                            # The earliest datetime of all Documents in the Frame
        self._end_time = end_time                                # The latest datetime of all Documents in the Frame
        self._sequence_num = sequence_num                        # The temporal order in which the Frame occurs; first Frame is 0
        self._docs_df = docs_df                                  # DataFrame containing all Documents assigned to the Frame
        self._embeddings_mid_dim: Dict[str, List[float]] = None  # The Frame's Document's mid-level embeddings (nominally 10D)
        self._embeddings_low_dim: Dict[str, List[float]] = None  # The Frame's Document's low-level embeddings (2D)
        self._cluster_metrics = None                             # Measures of clustering quality (dict)
        self._topics: Optional[List[Topic]] = None               # The topical clusters identified in the embedding data
        self._is_sealed = False                                  # Whether the Frame has been sealed and cannot be updated with new docs
        self._is_built = False                                   # Whether the Frame's topic model has been constructed
        self._created_at = datetime.now(timezone.utc)            # Time the Frame was created
        self._updated_at = datetime.now(timezone.utc)            # Time the Frame was last modified

    def get_document(self, doc_id: str) -> Optional[Document]:
        """Retrieve a single Document object by ID."""
        try:
            if self.docs_df.index.name != 'id':
                logger.warning(f"Setting index on docs_df column 'id'")
                self.docs_df.set_index('id', drop=False, inplace=True)

            # # Debug information
            # print("Frame.get_document()")
            # print(f"Looking for doc_id: {doc_id}")
            # print(f"Index name: {self._docs_df.index.name}")
            # print(f"Index size: {len(self._docs_df.index)}")
            # print(f"First few index values: {list(self._docs_df.index[:5])}")

            # # Check if doc_id exists in index
            # if doc_id not in self._docs_df.index:
            #     print(f"doc_id {doc_id} not found in index")
            #     print(f"Sample of available ids: {list(self._docs_df.index[:10])}")
            # else:
            #     print(f"doc_id {doc_id} was found in index!")

            series = self._docs_df.loc[doc_id] # A df row is a Pandas Series

            # Convert enhancements dict to Enhancements object
            enhancements = Enhancements(**series['enhancements']) if series['enhancements'] else None
            # print("enhancements")
            # print(enhancements)

            # Create appropriate platform meta object based on source
            # platform_meta = self._create_platform_meta(series['source'], series['platform_meta'])
            platform_meta = None
            # print("platform_meta")
            # print(platform_meta)

            # Create and return a Document object
            doc = Document(
                id=doc_id,
                type=series['type'],
                source=series['source'],
                subsource=series['subsource'],
                pub_time=series['pub_time'],
                original_text=series['original_text'],
                metadata=series['metadata'],
                platform_meta=platform_meta,
                enhancements=enhancements,
                creator_email=series['creator_email'],
                created_at=series['created_at'],
                updated_at=series['updated_at']
            )

            # print("doc")
            # print(doc)

            return doc
            
        except KeyError:
            logger.warning(f"Document {doc_id} not found")
            return None
        except Exception as e:
            logger.error(f"Error retrieving document {doc_id}: {str(e)}")
            raise

    def get_documents(self, doc_ids: List[str]) -> List[Document]:
        """Retrieve multiple Documents via a list of IDs."""
        try:
            if self.docs_df.index.name != 'id':
                logger.warning(f"Setting index on docs_df column 'id'")
                self.docs_df.set_index('id', drop=False, inplace=True)
                
            df = self.docs_df.loc[self.docs_df.index.intersection(doc_ids)]
            
            documents = []
            for row in df.itertuples():
                try:
                    # Convert enhancements
                    enhancements = Enhancements(**row.enhancements) if row.enhancements else None
                    
                    # Create appropriate platform meta object based on source
                    platform_meta = self._create_platform_meta(row.source, row.platform_meta)

                    doc = Document(
                        id=row.Index,
                        type=row.type,
                        source=row.source,
                        pub_time=row.pub_time,
                        original_text=row.original_text,
                        metadata=row.metadata,
                        platform_meta=platform_meta,
                        enhancements=enhancements,
                        creator_email=row.creator_email,
                        created_at=row.created_at,
                        updated_at=row.updated_at
                    )
                    documents.append(doc)
                except Exception as e:
                    logger.error(f"Error converting document {row.Index} to Document object: {str(e)}")
                    continue
                    
            return documents
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            raise

    def _create_platform_meta(source: str, meta_data: Dict[str, Any]) -> Optional[Union[YoutubeMeta, TwitterMeta, BlueskyMeta]]:
        """Create appropriate platform meta object based on source."""

        print("Frame._create_platform_meta()")

        if not meta_data:
            return None
            
        platform_map = {
            'youtube': YoutubeMeta,
            'twitter': TwitterMeta,
            'bluesky': BlueskyMeta,
            'reddit': RedditMeta
        }
        
        platform_class = platform_map.get(source.lower())
        if platform_class:
            try:
                return platform_class(**meta_data)
            except Exception as e:
                logger.error(f"Error creating {platform_class.__name__}: {str(e)}")
                return None
        else:
            logger.warning(f"Unknown platform source: {source}")
            return None

    def add_rows(self, df_rows: DataFrame):
        """Concatinates the given DataFrame to the Frame's existing DataFrame. NOTE: Assumes both dfs have the same columns."""
        self.docs_df = pd.concat([self.docs_df, df_rows], ignore_index=True)
        self.updated_at = datetime.now(timezone.utc) 

    def save(self, directory: Path) -> None:
        """
        Save frame to disk, including both the DataFrame and metadata.
        
        Args:
            directory: Path to the directory where the frame should be saved
        """
        # Ensure directory exists
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save DataFrame as parquet
        data_path = directory / "f_data.parquet"
        self.docs_df.to_parquet(data_path)
        
        # Save metadata as JSON
        metadata = {
            'id': self.id,
            'start_time': self._start_time.isoformat() if self._start_time else None,
            'end_time': self._end_time.isoformat() if self._end_time else None,
            'embeddings_mid_dim': self._embeddings_mid_dim,
            'embeddings_low_dim': self._embeddings_low_dim,
            'topics': [topic.model_dump() for topic in self._topics] if self._topics else None, # Convert to list of dicts for serialization
            'is_sealed': self._is_sealed,
            'is_built': self._is_built,
            'created_at': self._created_at.isoformat(),
            'updated_at': self._updated_at.isoformat()
        }

        # Convert any NumPy arrays to lists for serialization
        metadata = self._prepare_for_serialization(metadata)

        meta_path = directory / "f_meta.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata, f)

    @classmethod # Class method - creates and returns a new Frame instance from a file
    def load(cls, directory: Path, frame_id: str) -> 'Frame':
        """
        Load a frame from disk.
        
        Args:
            directory: Path to the directory containing the frame files
            frame_id: ID of the frame to load
            
        Returns:
            Frame: The loaded frame object
        """
        # Load metadata
        meta_path = directory / "f_meta.json"
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        # Load DataFrame
        data_path = directory / "f_data.parquet"
        docs_df = pd.read_parquet(data_path)
        
        # Create new Frame instance
        frame = cls(
            _id=metadata['id'],
            _docs_df=docs_df,
            _start_time=date.fromisoformat(metadata['start_time']) if metadata['start_time'] else None,
            _end_time=date.fromisoformat(metadata['end_time']) if metadata['end_time'] else None
        )
        frame._embeddings_mid_dim = metadata['embeddings_mid_dim']
        frame._embeddings_low_dim = metadata['embeddings_low_dim']

        # Convert list of dictionaries back to list of Topic objects
        if metadata.get('topics'):
            frame._topics = [Topic(**topic_dict) for topic_dict in metadata['topics']]
        else:
            frame._topics = None

        frame._is_sealed = metadata['is_sealed']
        frame._is_built = metadata['is_built']
        frame._created_at = datetime.fromisoformat(metadata['created_at'])
        frame._updated_at = datetime.fromisoformat(metadata['updated_at'])
        
        return frame

    def _prepare_for_serialization(self, obj: Any) -> Any:
        """Recursively convert metadata objects to JSON-serializable format."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._prepare_for_serialization(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._prepare_for_serialization(item) for item in obj]
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        return obj

    def accept(self, visitor: FrameVisitor) -> None:
        """Accept a visitor that will process this frame."""
        visitor.visit_frame(self)

    # Getters & setters
    @property
    def id(self) -> str:
        """Frame ID getter."""
        return self._id

    @property
    def data_dir(self) -> Path:
        """Frame data directory getter."""
        return self._data_dir
    
    @property
    def start_time(self) -> datetime:
        return self._start_time
        
    @property
    def end_time(self) -> datetime:
        return self._end_time
    
    @property
    def sequence_num(self) -> int:
        return self._sequence_num

    @property
    def docs_df(self) -> pd.DataFrame:
        return self._docs_df

    @docs_df.setter
    def docs_df(self, value: pd.DataFrame) -> None:
        self._docs_df = value

    @property
    def embeddings_mid_dim(self) -> Dict[str, List[float]]:
        return self._embeddings_mid_dim
        
    @embeddings_mid_dim.setter
    def embeddings_mid_dim(self, value: Dict[str, List[float]]) -> None:
        self._embeddings_mid_dim = value

    @property
    def embeddings_low_dim(self) -> Dict[str, List[float]]:
        return self._embeddings_low_dim
        
    @embeddings_low_dim.setter
    def embeddings_low_dim(self, value: Dict[str, List[float]]) -> None:
        self._embeddings_low_dim = value

    @property
    def cluster_metrics(self) -> Dict[str, float]:
        return self._cluster_metrics
        
    @cluster_metrics.setter
    def cluster_metrics(self, value: Dict[str, float]) -> None:
        self._cluster_metrics = value

    @property
    def topics(self) -> List[Topic]:
        return self._topics
        
    @topics.setter
    def topics(self, value: Dict[str, float]) -> None:
        self._topics = value

    @property
    def is_sealed(self) -> bool:
        return self._is_sealed
        
    @is_sealed.setter
    def is_sealed(self, value: bool) -> None:
        self._is_sealed = value

    @property
    def is_built(self) -> bool:
        return self._is_built
        
    @is_built.setter
    def is_built(self, value: bool) -> None:
        self._is_built = value

    @property
    def created_at(self) -> datetime:
        return self._created_at
        
    @property
    def updated_at(self) -> datetime:
        return self._updated_at
        
    @updated_at.setter
    def updated_at(self, value: datetime) -> None:
        self._updated_at = value



