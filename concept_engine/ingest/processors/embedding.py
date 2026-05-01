# embedding.py
from concept_engine.models.document import Document
from concept_engine.models.enhancements import Enhancements
from concept_engine.ingest.processors.base import BaseModelProcessor
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.utils.errors import ProcessingError
from sentence_transformers import SentenceTransformer
from concept_engine.utils.helpers import BatchProgressBar
from concept_engine.config import LLM_ROOT

import torch
import numpy as np
from typing import List
import logging, gc
import warnings
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Filter out torch warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.overrides")
warnings.filterwarnings("ignore", category=UserWarning, module="torch._inductor.compile_fx")

class TextEmbedder(BaseModelProcessor):
    """Generates an embedding of text content using an open source embedding model."""

    def __init__(self, batch_size: int = 256) -> None:
        super().__init__(batch_size)
        
        # Store model configuration but don't load model yet
        self.model_path = LLM_ROOT / "sentence-transformers" / "gte-modernbert-base"
        if not self.model_path.exists():
            raise ValueError(f"Embedding model path does not exist: {self.model_path}")
        
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = None  # Will be loaded in context manager

    def _load_model(self):
        """Load and configure the embedding model."""
        logger.info(f"Loading embedding model from {self.model_path}")
        
        # GPU memory optimization settings
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision('high')
        if torch.cuda.is_available():
            # Enable memory efficient settings
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Load the embedding model
        model = SentenceTransformer(str(self.model_path), device=self.device)

        # Optional: Reduces GPU memory usage at the cost of slight increase in processing time 
        model.gradient_checkpointing_enable()  

        # Optional: Use half precision to reduce memory usage
        if torch.cuda.is_available():
            model.half()  # Convert model to FP16

        if torch.cuda.is_available():
            mem_used = torch.cuda.memory_allocated() / 1024**2
            mem_reserved = torch.cuda.memory_reserved() / 1024**2
            logger.info(f"Embedding model loaded. Memory allocated: {mem_used:.2f}MB, Reserved: {mem_reserved:.2f}MB")

        return model

    def _cleanup_model(self):
        """Explicitly unload the model and free GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        gc.collect()
        logger.info("Embedding model unloaded and GPU memory cleared")

    @contextmanager
    def model_context(self):
        """Context manager for model lifecycle."""
        try:
            self.model = self._load_model()
            yield self.model
        finally:
            self._cleanup_model()

    def __enter__(self):
        """Support for using TextEmbedder as a context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleanup when exiting context manager."""
        self._cleanup_model()

    async def _process_impl(self, documents: List[Document]) -> List[Document]:
        if not isinstance(documents, list):
            raise ProcessingError("Input must be a list of Documents")
        
        # Use the model context manager for processing
        with self.model_context() as model:
            try:
                # Create batches of texts to process
                texts_to_process = []
                valid_docs = []
                
                for doc in documents:
                    if not doc.original_text:
                        logger.warning(f"Document {doc.id} has no text to process")
                        continue
                        
                    text = (doc.enhancements.english_text 
                        if doc.enhancements and doc.enhancements.english_text 
                        else doc.original_text)
                    texts_to_process.append(text)
                    valid_docs.append(doc)

                # Calculate total number of batches
                effective_batch_size = min(32, self.batch_size)
                total_texts = len(texts_to_process)
                total_batches = (total_texts + effective_batch_size - 1) // effective_batch_size

                # Process in batches with progress tracking
                with BatchProgressBar(
                    total_batches, 
                    effective_batch_size,
                    desc="Generating text embeddings",
                ) as progress:

                    for i in range(0, total_texts, effective_batch_size):                    
                        
                        # Clear cache before each batch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                            gc.collect()

                        batch_texts = texts_to_process[i:i + effective_batch_size]
                        current_batch_size = len(batch_texts)

                        # Process with optimized settings
                        with torch.inference_mode():  # More efficient than no_grad()
                            batch_embeddings = model.encode(
                                batch_texts,
                                show_progress_bar=False,
                                batch_size=len(batch_texts),
                                device=self.device,
                                convert_to_numpy=True,  # Direct conversion to numpy to save memory
                            )

                        progress.update(current_batch_size)

                        for doc, embedding in zip(valid_docs[i:i + effective_batch_size], batch_embeddings):
                            if isinstance(embedding, np.ndarray) and embedding.size > 0:
                                # Add embedding to enhancements metadata
                                if doc.enhancements is None:
                                    doc.enhancements = Enhancements(embedding=embedding.tolist())
                                else:
                                    doc.enhancements.embedding = embedding.tolist()

                logger.info(f"Successfully embedded {len(valid_docs)} out of {len(documents)} documents")
                logger.info(f"Processed {total_batches} batches with effective batch size of {effective_batch_size}")

                return documents

            except Exception as e:
                logger.error(f"Error in text embedder: {str(e)}")
                raise ProcessingError(f"Error in text embedder: {str(e)}")


@ProcessorRegistry.register("text_embedder")
def create_text_embedder(batch_size: int = 128) -> TextEmbedder:
    return TextEmbedder(batch_size=batch_size)


# # Example usage patterns:

# # Pattern 1: Automatic context management (recommended)
# async def process_documents_auto(documents):
#     embedder = TextEmbedder()
#     return await embedder._process_impl(documents)
#     # Model automatically loaded and unloaded within _process_impl


# # Pattern 2: Explicit context management for multiple calls
# async def process_documents_explicit(documents):
#     embedder = TextEmbedder()
#     with embedder.model_context():
#         # Model stays loaded for multiple operations
#         result1 = await embedder._process_impl(documents[:1000])
#         result2 = await embedder._process_impl(documents[1000:])
#         return result1 + result2
#     # Model automatically unloaded here


# # Pattern 3: Using TextEmbedder as a context manager
# async def process_documents_class_context(documents):
#     with TextEmbedder() as embedder:
#         return await embedder._process_impl(documents)
#     # Model automatically unloaded here