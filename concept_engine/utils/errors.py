from enum import Enum


class IngestStatus(Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"

class DataError(Exception):
    """Base class for adapter-related errors"""
    pass

class ConnectionError(DataError):
    """Error when connecting to data source"""
    pass

class FetchError(DataError):
    """Error when fetching data"""
    pass

class ProcessingError(DataError):
    """Error when processing data"""
    pass