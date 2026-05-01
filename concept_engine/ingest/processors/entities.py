from concept_engine.models.document import Document
from concept_engine.ingest.processors.base import BaseModelProcessor
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.utils.errors import ProcessingError
from concept_engine.config import LLM_ROOT
from concept_engine.utils.gpu_context import gpu_model_context
from typing import List
import torch, gc
from tqdm import tqdm
from gliner import GLiNER
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class EntityExtractor(BaseModelProcessor):
    """Performs fine-grained entity extraction on text content"""

    def __init__(self, entity_types: List[str]=["Person"]) -> None:
        super().__init__()
        logger.info(f"Starting entity extraction with entity types: {entity_types}")
        
        # Store model path and entity types for lazy loading
        self.model_path = str(LLM_ROOT / "gliner_medium-v2.1")
        if not Path(self.model_path).exists():
            raise ValueError(f"NER model path does not exist: {self.model_path}")
        self.entity_types = entity_types

    def _load_model(self):
        """Factory function to create a fresh model instance."""
        model = GLiNER.from_pretrained(self.model_path)
        return model

    async def _process_impl(self, documents: List[Document]) -> List[Document]:
        try:
            if not isinstance(documents, list):
                raise ValueError("Documents must be a list")

            # Filter out documents with no text
            valid_docs = [doc for doc in documents if doc.original_text]
            if not valid_docs:
                logger.warning("No valid documents to process")
                return documents

            processed_doc_count = 0

            with tqdm(total=len(valid_docs), desc="Extracting entities", unit=" docs") as pbar:
                for doc in valid_docs:
                    try:
                        text = (doc.enhancements.english_text 
                            if doc.enhancements and doc.enhancements.english_text 
                            else doc.original_text)

                        # Use GPU context manager for model inference
                        with gpu_model_context(self._load_model) as model:
                            # Perform entity prediction
                            entities = model.predict_entities(text, self.entity_types, threshold=0.5)
                            if doc.enhancements is None:
                                doc.enhancements = Enhancements(entities=entities)
                            else:
                                doc.enhancements.entities = entities

                        processed_doc_count += 1
                        pbar.update(1)

                    except Exception as e:
                        logger.error(f"Error during entity extraction: {str(e)}")
                        raise ProcessingError(f"Error during entity extraction: {str(e)}")

            logger.info(f"Successfully performed entity extraction on {processed_doc_count} out of {len(documents)} documents")
            return documents

        except Exception as e:
            logger.error(f"Error in entity extraction: {str(e)}")
            raise ProcessingError(f"Error in entity extraction: {str(e)}")

@ProcessorRegistry.register("entity_extractor")
def create_entity_extractor(entity_types: List[str]) -> EntityExtractor:
    return EntityExtractor(entity_types=entity_types)