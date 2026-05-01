"""
Direct database client for the International Harvester API.

This module provides a high-level interface for interacting with the International Harvester 
database. It handles all database operations including connection management, filter management,
post querying, and statistics retrieval.

The InternationalHarvesterClient class is designed to be used as a context manager and provides 
methods for:
- Database connection and health checks
- Filter CRUD operations (Create, Read, Update, Delete)
- Post querying with various filtering options
- Collection statistics retrieval
- Database size monitoring

Example:
    with InternationalHarvesterClient() as client:
        # Create a new filter
        filter = client.create_filter(
            name="test_filter",
            keywords=["test", "example"]
        )
        
        # Query posts
        posts = client.get_posts(
            filter_name="test_filter",
            start_date=datetime.utcnow() - timedelta(days=1)
        )
        
        # Get statistics
        stats = client.get_stats(hours=24)
"""

from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union
from sqlalchemy import create_engine, and_, or_, desc, text
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.pool import QueuePool
from sqlalchemy.engine.url import make_url
import os
from dotenv import load_dotenv
import logging
import json

from .models import Post, Filter, CollectionStats

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default configuration values
DEFAULT_CONFIG = {
    'DB_POOL_SIZE': 5,
    'DB_MAX_OVERFLOW': 10,
    'DB_POOL_TIMEOUT': 30,
    'DB_POOL_RECYCLE': 1800,  # 30 minutes
    'DB_CONNECT_TIMEOUT': 10,
    'BATCH_SIZE': 100,
    'MAX_RECONNECT_ATTEMPTS': 5,
    'RECONNECT_DELAY': 5
}

class InternationalHarvesterClient:
    """
    Client for direct database access to the Bluesky Harvester.
    
    This class provides a high-level interface for interacting with the International Harvester 
    database. It manages database connections, handles connection pooling, and provides methods for all
    database operations.
    
    The client can be used as a context manager to ensure proper resource cleanup:
    
    Example:
        with InternationalHarvesterClient() as client:
            filters = client.get_filters()
    
    Attributes:
        engine: SQLAlchemy engine instance for database connections
        session: SQLAlchemy session for database operations
    """
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize the database client.
        
        Args:
            database_url: Optional database URL. If not provided, will use DATABASE_URL from .env
            
        Raises:
            ValueError: If no database URL is provided and DATABASE_URL is not found in environment
        """
        # Load environment variables if database_url not provided
        if not database_url:
            load_dotenv()
            database_url = os.getenv("DATABASE_URL")
            if not database_url:
                raise ValueError("No database URL provided and DATABASE_URL not found in environment")
        
        # Parse the database URL and configure SSL if needed
        url = make_url(database_url)
        connect_args = {
            'connect_timeout': int(os.getenv('DB_CONNECT_TIMEOUT', DEFAULT_CONFIG['DB_CONNECT_TIMEOUT'])),
            'application_name': 'international_harvester_client'
        }
        
        if 'sslmode' in url.query:
            connect_args['sslmode'] = url.query['sslmode']
        
        # Ensure UTF-8 encoding is specified
        if '?' not in database_url:
            database_url += '?client_encoding=utf8'
        
        # Create engine with connection pooling
        self.engine = create_engine(
            database_url,
            poolclass=QueuePool,
            pool_size=int(os.getenv('DB_POOL_SIZE', DEFAULT_CONFIG['DB_POOL_SIZE'])),
            max_overflow=int(os.getenv('DB_MAX_OVERFLOW', DEFAULT_CONFIG['DB_MAX_OVERFLOW'])),
            pool_timeout=int(os.getenv('DB_POOL_TIMEOUT', DEFAULT_CONFIG['DB_POOL_TIMEOUT'])),
            pool_recycle=int(os.getenv('DB_POOL_RECYCLE', DEFAULT_CONFIG['DB_POOL_RECYCLE'])),
            connect_args=connect_args,
            json_serializer=lambda obj: json.dumps(obj, ensure_ascii=False)  # Add custom JSON serializer
        )
        
        # Create session factory with optimized settings
        Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False  # Prevent expired object issues
        )
        self.session = Session()
    
    def __enter__(self):
        """Enter the context manager."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context manager and close the database session."""
        self.session.close()
    
    def check_db_health(self) -> bool:
        """
        Check if the database connection is healthy.
        
        Returns:
            bool: True if the database connection is healthy, False otherwise
        """
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error(f"Database health check failed with error: {str(e)}")
            return False
    
    def get_db_size(self) -> int:
        """
        Get the current database size in bytes.
        
        Returns:
            int: Database size in bytes, or -1 if the size cannot be determined
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT pg_database_size(current_database()) as size
                """))
                return result.scalar()
        except Exception as e:
            logger.error(f"Error getting database size: {str(e)}")
            return -1
    
    def get_filters(self) -> List[Dict[str, Any]]:
        """
        Get all filters from the database.
        
        Returns:
            List[Dict[str, Any]]: List of filter dictionaries, each containing:
                - id: Filter ID
                - name: Filter name
                - keywords: List of keywords to match
                - is_active: Whether the filter is active
                - created_at: Creation timestamp
        """
        filters = self.session.query(Filter).all()
        return [
            {
                "id": f.id,
                "name": f.name,
                "keywords": f.keywords,  # Already deserialized by SQLAlchemy
                "is_active": f.is_active,
                "created_at": f.created_at
            }
            for f in filters
        ]
    
    def get_filter(self, filter_name: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific filter by name.
        
        Args:
            filter_name: Name of the filter to retrieve
            
        Returns:
            Optional[Dict[str, Any]]: Filter dictionary if found, None otherwise
        """
        filter = self.session.query(Filter).filter(Filter.name == filter_name).first()
        if not filter:
            return None
        return {
            "id": filter.id,
            "name": filter.name,
            "keywords": filter.keywords,  # Already deserialized by SQLAlchemy
            "is_active": filter.is_active,
            "created_at": filter.created_at
        }
    
    def create_filter(self, name: str, keywords: List[str], is_active: bool = True) -> Dict[str, Any]:
        """
        Create a new filter.
        
        Args:
            name: Name of the filter
            keywords: List of keywords to match
            is_active: Whether the filter should be active (default: True)
            
        Returns:
            Dict[str, Any]: Created filter dictionary
            
        Raises:
            sqlalchemy.exc.IntegrityError: If a filter with the same name already exists
        """
        # Convert keywords list to JSON string
        keywords_json = json.dumps(keywords, ensure_ascii=False)
        
        filter = Filter(
            name=name,
            keywords=keywords_json,  # Pass JSON string directly
            is_active=is_active,
            created_at=datetime.utcnow()
        )
        self.session.add(filter)
        self.session.commit()
        return {
            "id": filter.id,
            "name": filter.name,
            "keywords": json.loads(filter.keywords),  # Convert back to list
            "is_active": filter.is_active,
            "created_at": filter.created_at
        }
    
    def update_filter(self, filter_name: str, keywords: Optional[List[str]] = None, 
                     is_active: Optional[bool] = None) -> Optional[Dict[str, Any]]:
        """
        Update an existing filter.
        
        Args:
            filter_name: Name of the filter to update
            keywords: New list of keywords (optional)
            is_active: New active status (optional)
            
        Returns:
            Optional[Dict[str, Any]]: Updated filter dictionary if found, None otherwise
        """
        filter = self.session.query(Filter).filter(Filter.name == filter_name).first()
        if not filter:
            return None
        
        if keywords is not None:
            # Convert keywords list to JSON string
            filter.keywords = json.dumps(keywords, ensure_ascii=False)
        if is_active is not None:
            filter.is_active = is_active
        
        self.session.commit()
        return {
            "id": filter.id,
            "name": filter.name,
            "keywords": json.loads(filter.keywords),  # Convert back to list
            "is_active": filter.is_active,
            "created_at": filter.created_at
        }
    
    def delete_filter(self, filter_name: str) -> bool:
        """
        Delete a filter.
        
        Args:
            filter_name: Name of the filter to delete
            
        Returns:
            bool: True if the filter was deleted, False if it wasn't found
        """
        filter = self.session.query(Filter).filter(Filter.name == filter_name).first()
        if not filter:
            return False
        self.session.delete(filter)
        self.session.commit()
        return True
    
    def toggle_filter(self, filter_name: str) -> Optional[Dict[str, Any]]:
        """
        Toggle a filter's active status.
        
        Args:
            filter_name: Name of the filter to toggle
            
        Returns:
            Optional[Dict[str, Any]]: Updated filter dictionary if found, None otherwise
        """
        filter = self.session.query(Filter).filter(Filter.name == filter_name).first()
        if not filter:
            return None
        filter.is_active = not filter.is_active
        self.session.commit()
        return {
            "id": filter.id,
            "name": filter.name,
            "keywords": filter.keywords,  # Already deserialized by SQLAlchemy
            "is_active": filter.is_active,
            "created_at": filter.created_at
        }
    
    def get_posts(self, filter_name: Optional[str] = None, search_term: Optional[str] = None,
                 author_did: Optional[str] = None, start_time: Optional[datetime] = None,
                 end_time: Optional[datetime] = None, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """
        Get posts from the database with optional filtering.
        
        Args:
            filter_name: Optional filter name to filter posts by
            search_term: Optional search term to filter post content
            author_did: Optional author DID to filter posts by
            start_time: Optional start time for filtering posts (inclusive)
            end_time: Optional end time for filtering posts (inclusive)
            limit: Maximum number of posts to return (default: 100)
            offset: Number of posts to skip (for pagination)
            
        Returns:
            List[Dict[str, Any]]: List of post dictionaries
        """
        query = self.session.query(Post)
        
        if filter_name:
            query = query.join(Post.filters).filter(Filter.name == filter_name)
        
        if search_term:
            query = query.filter(Post.content.ilike(f"%{search_term}%"))
        
        if author_did:
            query = query.filter(Post.author_did == author_did)
        
        if start_time:
            query = query.filter(Post.posted_at >= start_time)
        
        if end_time:
            query = query.filter(Post.posted_at <= end_time)
        
        query = query.order_by(Post.collected_at.desc()).limit(limit).offset(offset)
        
        posts = query.all()
        return [
            {
                "id": post.id,
                "posted_at": post.posted_at,
                "collected_at": post.collected_at,
                "author_did": post.author_did,
                "bluesky_id": post.bluesky_id,
                "rkey": post.rkey,
                "content": post.content,
                "parent_post_id": post.parent_post_id,
                "parent_bluesky_id": post.parent_bluesky_id,
                "parent_rkey": post.parent_rkey,
                "reply_to_did": post.reply_to_did,
                "filters": [f.name for f in post.filters]
            }
            for post in posts
        ]
    
    def get_post(self, post_id: int) -> Optional[Dict[str, Any]]:
        """
        Get a specific post by ID.
        
        Args:
            post_id: ID of the post to retrieve
            
        Returns:
            Optional[Dict[str, Any]]: Post dictionary if found, None otherwise
        """
        post = self.session.query(Post).filter(Post.id == post_id).first()
        if not post:
            return None
        return {
            "id": post.id,
            "bluesky_id": post.bluesky_id,
            "author_did": post.author_did,
            "content": post.content,
            "posted_at": post.posted_at,
            "collected_at": post.collected_at,
            "filters": [f.name for f in post.filters]
        }
    
    def get_stats(self, filter_name: Optional[str] = None, start_date: Optional[datetime] = None,
                 end_date: Optional[datetime] = None, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Get collection statistics with optional filtering.
        
        Args:
            filter_name: Filter statistics by filter name
            start_date: Filter statistics after this date
            end_date: Filter statistics before this date
            hours: Number of hours to look back if no date range specified (default: 24)
            
        Returns:
            List[Dict[str, Any]]: List of statistics dictionaries, each containing:
                - id: Stat ID
                - filter_id: Associated filter ID
                - filter_name: Associated filter name
                - timestamp: Stat timestamp
                - posts_collected: Number of posts collected
                - connection_status: Connection status at the time
        """
        query = self.session.query(CollectionStats)
        
        if filter_name:
            query = query.join(CollectionStats.filter).filter(Filter.name == filter_name)
        
        if start_date:
            query = query.filter(CollectionStats.timestamp >= start_date)
        
        if end_date:
            query = query.filter(CollectionStats.timestamp <= end_date)
        
        if not start_date and not end_date:
            # Default to last N hours if no date range specified
            start_date = datetime.utcnow() - timedelta(hours=hours)
            query = query.filter(CollectionStats.timestamp >= start_date)
        
        stats = query.order_by(desc(CollectionStats.timestamp)).all()
        
        return [
            {
                "id": s.id,
                "filter_id": s.filter_id,
                "filter_name": s.filter.name if s.filter else None,
                "timestamp": s.timestamp,
                "posts_collected": s.posts_collected,
                "connection_status": s.connection_status
            }
            for s in stats
        ]
    
    def get_stats_summary(self, hours: int = 24) -> Dict[str, Dict[str, Any]]:
        """
        Get a summary of collection statistics for the last N hours.
        
        Args:
            hours: Number of hours to summarize (default: 24)
            
        Returns:
            Dict[str, Dict[str, Any]]: Dictionary of filter summaries, where each filter contains:
                - total_posts: Total posts collected
                - avg_posts_per_hour: Average posts per hour
                - connection_status: Current connection status
        """
        start_date = datetime.utcnow() - timedelta(hours=hours)
        
        # Get all stats for the period
        stats = self.session.query(CollectionStats).filter(
            CollectionStats.timestamp >= start_date
        ).order_by(desc(CollectionStats.timestamp)).all()
        
        # Group by filter
        summary = {}
        for stat in stats:
            filter_name = stat.filter.name if stat.filter else "all"
            if filter_name not in summary:
                summary[filter_name] = {
                    "total_posts": 0,
                    "avg_posts_per_hour": 0,
                    "connection_status": stat.connection_status
                }
            summary[filter_name]["total_posts"] += stat.posts_collected
        
        # Calculate averages
        for filter_name in summary:
            summary[filter_name]["avg_posts_per_hour"] = (
                summary[filter_name]["total_posts"] / hours
            )
        
        return summary 