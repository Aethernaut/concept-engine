from abc import ABC, abstractmethod
from typing import Protocol, Optional, Dict, List
from concept_engine.models.document import Document
from concept_engine.models.topic import Topic
from datetime import datetime
from pathlib import Path
import pandas as pd

class FrameInterface(Protocol):
    """Interface defining Frame capabilities needed by visitors."""

    def get_document(self, doc_id: str) -> Optional[Document]: ...
    def get_documents(self, doc_ids: List[str]) -> List[Document]: ...

    @property
    def id(self) -> str: ...

    @property
    def data_dir(self) -> Path: ...
    
    @property
    def start_time(self) -> datetime: ...
    
    @property
    def end_time(self) -> datetime: ...

    @property
    def sequence_num(self) -> int: ...

    @property
    def docs_df(self) -> pd.DataFrame: ...

    @docs_df.setter
    def docs_df(self, value: pd.DataFrame) -> None: ...

    @property
    def embeddings_mid_dim(self) -> Dict[str, List[float]]: ...
    
    @embeddings_mid_dim.setter
    def embeddings_mid_dim(self, value: Dict[str, List[float]]) -> None: ...

    @property
    def embeddings_low_dim(self) -> Dict[str, List[float]]: ...
    
    @embeddings_low_dim.setter
    def embeddings_low_dim(self, value: Dict[str, List[float]]) -> None: ...
    
    @property
    def cluster_metrics(self) -> Optional[Dict]: ...
    
    @cluster_metrics.setter
    def cluster_metrics(self, value: Optional[Dict]) -> None: ...
    
    @property
    def topics(self) -> Optional[List['Topic']]: ...
    
    @topics.setter
    def topics(self, value: Optional[List['Topic']]) -> None: ... 

    @property
    def is_sealed(self) -> bool: ...
    
    @is_sealed.setter
    def is_sealed(self, value: bool) -> None: ...    

    @property
    def is_built(self) -> bool: ...
    
    @is_built.setter
    def is_built(self, value: bool) -> None: ...   

    @property
    def created_at(self) -> datetime: ...

    @property
    def updated_at(self) -> datetime: ...

    @updated_at.setter
    def updated_at(self, value: datetime) -> None: ... 

class FrameVisitor(ABC):
    @abstractmethod
    def visit_frame(self, frame: FrameInterface) -> None:
        pass