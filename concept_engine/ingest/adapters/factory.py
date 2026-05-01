from typing import Dict, Type, Optional
from abc import ABC, abstractmethod
from pydantic import BaseModel

# Base adapter interface
class BaseAdapter(ABC):
    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to data source"""
        pass
    
    @abstractmethod
    async def fetch_data(self, query: Optional[dict] = None) -> list[dict]:
        """Fetch data from source"""
        pass

# Adapter factory
class AdapterFactory:
    _adapters: Dict[str, Type[BaseAdapter]] = {}
    _configs: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str, adapter: Type[BaseAdapter], config_model: Type[BaseModel]) -> None:
        """Register a new adapter type with its configuration model"""
        cls._adapters[name] = adapter
        cls._configs[name] = config_model

    @classmethod
    def create(cls, name: str, config: BaseModel) -> BaseAdapter:
        """Create an adapter instance with the given configuration"""
        if name not in cls._adapters:
            raise ValueError(f"Unknown adapter type: {name}")
        
        # Create and return adapter instance
        adapter_class = cls._adapters[name]
        return adapter_class(config)

    @classmethod
    def get_available_adapters(cls) -> list[str]:
        """List all registered adapter types"""
        return list(cls._adapters.keys())
