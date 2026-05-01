
from concept_engine.utils.errors import FetchError, ConnectionError
from concept_engine.utils.retry import RetryConfig
from abc import ABC, abstractmethod
from typing import List, Optional, Callable
from functools import wraps
from pydantic import BaseModel
import random
import asyncio
import logging

class DataSource(BaseModel):
    name: str
    config: dict

def with_retry(retry_config: RetryConfig):
    """Decorator for implementing retry logic"""
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs): 
            last_exception = None
            delay = retry_config.initial_delay
            logger = logging.getLogger(__name__)

            for attempt in range(retry_config.max_attempts):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    logger.warning(
                        f"Attempt {attempt + 1}/{retry_config.max_attempts} failed: {str(e)}"
                    )

                    if attempt < retry_config.max_attempts - 1:
                        # Add jitter to delay
                        jitter_amount = retry_config.jitter * delay
                        actual_delay = delay + (random.random() * 2 - 1) * jitter_amount
                        await asyncio.sleep(actual_delay)
                        
                        # Exponential backoff
                        delay = min(
                            delay * retry_config.exponential_base,
                            retry_config.max_delay
                        )
                    
            raise last_exception
        return wrapper
    return decorator

class BaseAdapter(ABC):
    def __init__(self, retry_config: RetryConfig = RetryConfig()):
        self.retry_config = retry_config
        self._connected = False
        self.logger = logging.getLogger(__name__)

    @abstractmethod
    async def _connect_impl(self) -> None:
        """Implementation of connection logic"""
        pass

    @abstractmethod
    async def _disconnect_impl(self) -> None:
        """Implementation of disconnection logic"""
        pass

    @abstractmethod
    async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[dict]:
        """Implementation of data fetching logic"""
        pass

    async def _connect_with_state(self):
        """Helper method that handles connection state"""
        try:
            await self._connect_impl()
            self._connected = True
            self.logger.info("Successfully connected to data source")
        except Exception as e:
            self._connected = False
            self.logger.error(f"Failed to connect: {str(e)}")
            raise ConnectionError(f"Failed to connect: {str(e)}")

    async def connect(self) -> None:
        """Connect to data source with retry logic"""
        if self._connected:
            self.logger.warning("Attempting to connect when already connected")
            return

        retry_decorator = with_retry(self.retry_config)
        connect_with_retry = retry_decorator(self._connect_with_state)
        await connect_with_retry()

    async def disconnect(self) -> None:
        """Disconnect from data source"""
        if not self._connected:
            self.logger.warning("Attempting to disconnect when not connected")
            return

        try:
            await self._disconnect_impl()
            self.logger.info("Successfully disconnected from data source")
        except Exception as e:
            self.logger.error(f"Error during disconnect: {str(e)}")
            raise ConnectionError(f"Failed to disconnect cleanly: {str(e)}")
        finally:
            self._connected = False

    async def _fetch_with_state(self, query: Optional[dict] = None) -> List[dict]:
        """Helper method that handles fetch state"""
        try:
            data = await self._fetch_data_impl(query)
            self.logger.info(f"Successfully fetched {len(data)} valid records")
            return data
        except Exception as e:
            self.logger.error(f"Failed to fetch data: {str(e)}")
            # If we get a connection error during fetch, mark as disconnected
            if isinstance(e, ConnectionError):
                self._connected = False
            raise FetchError(f"Failed to fetch data: {str(e)}")

    async def fetch_data(self, query: Optional[dict] = None) -> List[dict]:
        """Fetch data with retry logic"""
        if not self._connected:
            self.logger.info("Not connected, attempting to connect before fetching data")
            await self.connect()
        
        retry_decorator = with_retry(self.retry_config)
        fetch_with_retry = retry_decorator(self._fetch_with_state)
        return await fetch_with_retry(query)

    def __del__(self):
        """Ensure resources are cleaned up"""
        if self._connected:
            self.logger.warning("Adapter being destroyed while still connected")
            try:
                asyncio.create_task(self.disconnect())
            except Exception as e:
                self.logger.error(f"Error during cleanup: {str(e)}")
