from concept_engine.ingest.adapters.factory import AdapterFactory
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.ingest.processors.pipeline import ProcessingPipeline, ProcessingResult
from concept_engine.ingest.processors.language import LanguageTranslator
from concept_engine.ingest.processors.emotions import EmotionDetector
from concept_engine.ingest.processors.embedding import TextEmbedder
from concept_engine.ingest.processors.entities import EntityExtractor
from concept_engine.ingest_config import IngestConfig
from concept_engine.utils.errors import IngestStatus
from datetime import datetime
import torch
import logging

# Adapter configs
# from concept_engine.ingest.adapters.twenty_newsgroups import TwentyNewsgroupsAdapterConfig

logger = logging.getLogger(__name__)

class IngestManager:

    def __init__(self, ingest_config: IngestConfig, logger: logging.Logger = None):

        self.adapter_factory = AdapterFactory()
        self.pipeline = ProcessingPipeline()
        self.ingest_config = ingest_config
        self.logger = logger or logging.getLogger(__name__)

        # Configure data adapter
        try:
            self.adapter = self.adapter_factory.create(
                self.ingest_config.adapter.source,
                self.ingest_config.adapter.config
            )
        except Exception as e:
            logger.error(f"Failed to configure data adapter: {str(e)}")
            raise

        # Configure processing pipeline
        self.processors = {}
        for i, component in enumerate(self.ingest_config.pipeline.components):
            config = self.ingest_config.pipeline.configs[i]
            processor_factory = ProcessorRegistry.get_processor(component)
            self.processors[component] = lambda conf=config, factory=processor_factory: factory(**conf)

    async def process_source(self) -> ProcessingResult:
        """Execute the configured data retrieval and processing sequence"""
        status = IngestStatus.SUCCESS
        documents = []
        errors = []

        try:
            # Fetch data using configured adapter
            try:
                documents = await self.adapter.fetch_data()
                logger.info(f"Successfully created {len(documents)} Documents")
            except Exception as e:
                logger.error(f"Error fetching data: {str(e)}")
                return ProcessingResult(
                    status=IngestStatus.FAILED,
                    data=[],
                    errors=[{"error": f"Data fetch error: {str(e)}", "timestamp": datetime.utcnow()}]
                )

            # Process data through preconfigured processing pipeline
            for proc_name, proc_factory in self.processors.items():
                try:
                    processor = proc_factory()
                    self.pipeline.processors = [processor]
                    
                    result = await self.pipeline.process(documents)
                    if result.status != IngestStatus.SUCCESS:
                        status = IngestStatus.PARTIAL
                        errors.extend(result.errors)
                    
                    documents = result.data
                    
                except Exception as e:
                    logger.error(f"Error in {proc_name} processor: {str(e)}")
                    status = IngestStatus.PARTIAL
                    errors.append({
                        "processor": proc_name,
                        "error": str(e),
                        "timestamp": datetime.utcnow()
                    })
                finally:
                    if hasattr(processor, 'model'):
                        del processor.model
                    del processor
                    torch.cuda.empty_cache()

            return ProcessingResult(
                status=status,
                data=documents,
                errors=errors,
                metadata={
                    "processors_applied": list(self.processors.keys()),
                    "total_processors": len(self.processors),
                    "successful_processors": len(self.processors) - len(errors)
                }
            )

        except Exception as e:
            logger.error(f"Fatal error in process_source: {str(e)}")
            return ProcessingResult(
                status=IngestStatus.FAILED,
                data=[],
                errors=[{"error": str(e), "timestamp": datetime.utcnow()}]
            )
            
        finally:
            try:
                await self.adapter.disconnect()
            except Exception as e:
                logger.error(f"Error disconnecting adapter: {str(e)}")
