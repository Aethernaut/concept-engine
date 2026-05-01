import torch
import gc
import logging
from contextlib import contextmanager
from typing import Callable, Any, Union, Tuple

logger = logging.getLogger(__name__)

@contextmanager
def gpu_model_context(model_factory: Callable[[], Union[Any, Tuple[Any, Any]]]):
    """
    Context manager to load a model (or model+tokenizer tuple) to GPU for inference and then unload it completely.
    
    Args:
        model_factory: A function that returns either a fresh model instance or a tuple of (model, tokenizer).
    
    Usage:
        # For single model:
        with gpu_model_context(lambda: load_my_model()) as model:
            output = model(input)
            
        # For model+tokenizer tuple:
        with gpu_model_context(lambda: (load_my_model(), load_my_tokenizer())) as (model, tokenizer):
            output = model(input)
    """
    model = None
    tokenizer = None
    is_tuple = False
    
    try:
        # Load model to GPU
        result = model_factory()
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        
        # Check if result is a tuple (model, tokenizer)
        if isinstance(result, tuple) and len(result) == 2:
            model, tokenizer = result
            is_tuple = True
            # Move model to GPU, tokenizer stays on CPU
            if hasattr(model, 'to'):
                model.to(device)
            logger.debug(f"Model loaded to {device}, tokenizer on CPU")
        else:
            model = result
            if hasattr(model, 'to'):
                model.to(device)
            logger.debug(f"Model loaded to {device}")
        
        # Yield the appropriate result
        if is_tuple:
            yield (model, tokenizer)
        else:
            yield model
            
    finally:
        # Explicitly delete model and clear GPU cache
        if model is not None:
            if hasattr(model, 'to'):
                model.to("cpu")
            del model
        if tokenizer is not None:
            del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        logger.debug("Model unloaded and deleted") 