from concept_engine.models.document import Document
from concept_engine.ingest.processors.base import BaseModelProcessor
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.utils.errors import ProcessingError
from typing import List
import logging

logger = logging.getLogger(__name__)

# Import the class in ingest_manager.py:
    # from concept_engine.ingest.processors.my_processor import MyProcessor

# Use the processor in a processing pipeline:
    # pipeline=PipelineConfig(
    #     components = ["language_translator", "emotion_detector", "my_processor"],
    #     configs = [
    #         {"assume_english": True},
    #         {"batch_size": 128},
    #         {}                          # Add any processor-specific configuration params here
    #     ]
    # )

class MyProcessor(BaseModelProcessor):
    """Describe what this processor does in general."""

    def __init__(self) -> None:

        logger.info(f"Starting **my_processing**")

        # Insert processor-specific initialization code here
        # For example, load a model or other resources

    async def _process_impl(self, documents: List[Document]) -> List[Document]:
        """Describe the processing performed on each document."""
    
        for doc in documents:

            try:
                # Process document contents here

                # Get document text
                if not doc.original_text:
                    logger.warning(f"Document {doc.id} has no text to process")
                    continue
                text = (doc.enhancements.english_text 
                    if doc.enhancements and doc.enhancements.english_text 
                    else doc.original_text)
                
                # Do something with the text
                my_results = text.upper()

                # Add results to the document enhancements section
                # Be sure to update the enhancements schema in models/enhancements.py
                doc.enhancements.my_enhancement = my_results

            except Exception as e:
                logger.error(f"Error during **my_processing**: {str(e)}")
                raise ProcessingError(f"Error during **my_processing**: {str(e)}")

            logger.info(f"Successfully performed **my_processing** on {len(documents)} documents")

        return documents

# Register the component
@ProcessorRegistry.register("my_processor")
def create_my_processor() -> MyProcessor:
    return MyProcessor()