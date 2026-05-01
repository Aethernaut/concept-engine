from typing import Callable, Dict, List
from functools import wraps
import inspect

class ProcessorRegistry:
    _processors: Dict[str, Callable] = {}
    
    @classmethod
    def register(cls, name: str):
        def decorator(func: Callable):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Remove batch_size if not in function signature
                if 'batch_size' in kwargs and 'batch_size' not in inspect.signature(func).parameters:
                    kwargs.pop('batch_size')
                return func(*args, **kwargs)
            cls._processors[name] = wrapper
            return wrapper
        return decorator
    
    @classmethod
    def get_processor(cls, name: str) -> Callable:
        return cls._processors[name]
    
    @classmethod
    def list_processors(cls) -> List[str]:
        return list(cls._processors.keys())
