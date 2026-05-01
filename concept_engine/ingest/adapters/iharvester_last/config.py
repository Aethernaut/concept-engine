import os

# Database Connection
DATABASE_URL = os.getenv(
    "IHARVESTER_DATABASE_URL",
    "postgresql://user:password@localhost:5432/defaultdb?sslmode=require",
)

# Ensure UTF-8 encoding is specified
if '?' not in DATABASE_URL:
    DATABASE_URL += '?client_encoding=utf8'

class Config:
    # Database Configuration
    DATABASE_URL = DATABASE_URL
    
    # Connection Pool Settings
    DB_POOL_SIZE = 5
    DB_MAX_OVERFLOW = 10
    DB_POOL_TIMEOUT = 30
    DB_POOL_RECYCLE = 1800  # 30 minutes
    DB_CONNECT_TIMEOUT = 10
    
    # Batch Processing
    BATCH_SIZE = 100
    MAX_RECONNECT_ATTEMPTS = 5
    RECONNECT_DELAY = 5
    
