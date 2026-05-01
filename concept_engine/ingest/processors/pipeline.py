from concept_engine.models.document import Document
from concept_engine.ingest.processors.base import BaseProcessor
from concept_engine.utils.errors import IngestStatus
from typing import Dict, Type, List, Callable
from pydantic import BaseModel, Field
from datetime import datetime
import logging

logger = logging.getLogger(__name__) 

class ProcessingResult(BaseModel):
    status: IngestStatus
    data: List[Document] 
    errors: List[dict] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ProcessingPipeline:
    def __init__(self):
        self.processors: List[BaseProcessor] = []
        self.error_handlers: Dict[Type[Exception], Callable] = {}

    def add_processor(self, processor: BaseProcessor) -> 'ProcessingPipeline':
        """Add a processor to the pipeline"""
        self.processors.append(processor)
        return self

    def on_error(self, exception_type: Type[Exception]):
        """Decorator for registering error handlers"""
        def decorator(handler: Callable):
            self.error_handlers[exception_type] = handler
            return handler
        return decorator

    async def process(self, documents: List[Document]) -> ProcessingResult:
        """Process documents through the pipeline"""
        processed_docs = documents
        errors = []
        status = IngestStatus.SUCCESS

        for processor in self.processors:
            try:
                processed_docs = await processor.process(processed_docs)
            except Exception as e:
                logger.error(f"Error in processor {processor.__class__.__name__}: {str(e)}")
                errors.append({
                    "processor": processor.__class__.__name__,
                    "error": str(e),
                    "timestamp": datetime.utcnow()
                })

                # Find and execute appropriate error handler
                handler = self.error_handlers.get(type(e))
                if handler:
                    try:
                        processed_docs = await handler(e, processed_docs)
                        status = IngestStatus.PARTIAL
                    except Exception as handler_error:
                        logger.error(f"Error handler failed: {str(handler_error)}")
                        status = IngestStatus.FAILED
                        break
                else:
                    status = IngestStatus.FAILED
                    break

        return ProcessingResult(
            status=status,
            data=processed_docs,
            errors=errors,
            metadata={
                "processors_applied": [p.__class__.__name__ for p in self.processors],
                "total_processors": len(self.processors),
                "successful_processors": len(self.processors) - len(errors)
            }
        )

