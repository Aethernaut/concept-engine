from concept_engine.models.document import Document
from abc import ABC, abstractmethod
from typing import List
from datetime import datetime
import torch
import logging

logger = logging.getLogger(__name__)

class BaseProcessor(ABC):
    """Base class for all processors."""

    @abstractmethod
    async def _process_impl(self, documents: List[Document]) -> List[Document]:
        """Implementation of document processing logic"""
        pass

    async def process(self, documents: List[Document]) -> List[Document]:
        """
        Process a list of Document objects and update their timestamps.
        This method wraps the implementation-specific _process_impl method.
        """
        # Process documents using implementation
        processed_docs = await self._process_impl(documents)
        
        # Update timestamps for all processed documents on completion of processing
        current_time = datetime.utcnow()
        for doc in processed_docs:
            doc.updated_at = current_time
            
        return processed_docs
    
class BaseModelProcessor(BaseProcessor):
    """
    Base class for all processors that use a language model. Dynamically adjusts 
    batch sizes based on input text length.
    """

    def __init__(self, batch_size: int = None) -> None:
        self.batch_size = batch_size if batch_size is not None else 1
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.85)
            
    def calculate_batch_size(self, texts):
        max_length = max(len(t) for t in texts)
        return max(1, min(self.batch_size, int(8192 / max_length)))
        
    def log_memory_stats(self, stage: str):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            logger.info(f"{self.__class__.__name__} {stage}: Allocated={allocated:.2f}MB, Reserved={reserved:.2f}MB")

