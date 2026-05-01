"""
Standalone database client for querying the Bluesky Harvester database.

This module provides a self-contained client for querying the Bluesky Harvester database.
It includes only read-only operations and does not modify the database.

Requirements:
    - SQLAlchemy
    - python-dotenv
    - psycopg2-binary
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict, Any, Union, Tuple
from sqlalchemy import create_engine, and_, or_, desc, text, func
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, JSON, Table, Interval
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.pool import QueuePool
from sqlalchemy.engine.url import make_url
import os
from dotenv import load_dotenv
import logging
import json
import sqlalchemy.orm
import hashlib
from .models import Post, Filter, SearchResult, CollectionStats, post_filters

# Default configuration values
DEFAULT_CONFIG = {
    'DB_POOL_SIZE': 3,
    'DB_MAX_OVERFLOW': 5,
    'DB_POOL_TIMEOUT': 20,
    'DB_POOL_RECYCLE': 900,
    'DB_CONNECT_TIMEOUT': 10
}

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InternationalHarvesterClient:
    """
    Client for querying the Bluesky Harvester database.
    
    This class provides a high-level interface for querying the Bluesky Harvester database.
    It manages database connections, handles connection pooling, and provides methods for
    read-only database operations.
    
    The client can be used as a context manager to ensure proper resource cleanup:
    
    Example:
        with DBClient() as client:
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
            'application_name': 'bluesky_harvester_client'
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
            pool_pre_ping=True,
            connect_args=connect_args,
            json_serializer=lambda obj: json.dumps(obj, ensure_ascii=False)
        )
        
        # Create session factory with optimized settings
        self.Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False
        )
        
        # Create session
        self.session = self.Session()
        self._search_cache: Dict[str, SearchResult] = {}

    def __enter__(self):
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context manager and close the session."""
        self.close()

    def close(self):
        """Close the database session."""
        if self.session:
            self.session.close()

    def get_filters(self, active_only: bool = False) -> List[Filter]:
        """
        Get all filters from the database.
        
        Args:
            active_only: If True, only return active filters
            
        Returns:
            List of Filter objects
        """
        query = self.session.query(Filter)
        if active_only:
            query = query.filter(Filter.is_active == True)
        return query.all()

    def get_filter(self, name: str) -> Optional[Filter]:
        """
        Get a specific filter by name.
        
        Args:
            name: Name of the filter to retrieve
            
        Returns:
            Filter object if found, None otherwise
        """
        return self.session.query(Filter).filter(Filter.name == name).first()

    def _generate_query_id(self, params: Dict[str, Any]) -> str:
        """Generate a unique ID for a search query based on its parameters."""
        # Create a stable string representation of the parameters
        param_str = json.dumps(params, sort_keys=True, default=str)
        # Generate a hash of the parameters
        return hashlib.md5(param_str.encode()).hexdigest()

    def get_posts(
        self,
        filter_name: Optional[str] = None,
        author_did: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        post_type: Optional[str] = None,
        rkey: Optional[Union[str, List[str]]] = None,
        limit: int = 100,
        offset: int = 0,
        sort_by: str = 'posted_at',
        sort_order: str = 'desc',
        include_parent_posts: bool = False,
        use_materialized_view: bool = True,
        text_search: Optional[str] = None,
        text_search_type: str = 'ilike'
    ) -> Union[List[Post], Tuple[List[Post], int]]:
        """Get posts with various filters."""
        try:
            # Handle filter if specified
            filter_obj = None
            if filter_name:
                filter_obj = self.get_filter(filter_name)
                if not filter_obj:
                    raise ValueError(f"Filter '{filter_name}' not found")
                if use_materialized_view and filter_obj.needs_refresh():
                    self.refresh_filter(filter_obj)

            # Start building the query
            if filter_name and use_materialized_view:
                query = self.session.query(Post).join(
                    post_filters,
                    Post.id == post_filters.c.post_id
                ).filter(
                    post_filters.c.filter_id == filter_obj.id
                )
            else:
                query = self.session.query(Post)

            # Apply filters
            if author_did:
                query = query.filter(Post.author_did == author_did)
            if start_time:
                if start_time.tzinfo is None:
                    start_time = start_time.replace(tzinfo=timezone.utc)
                query = query.filter(Post.posted_at >= start_time)
            if end_time:
                if end_time.tzinfo is None:
                    end_time = end_time.replace(tzinfo=timezone.utc)
                query = query.filter(Post.posted_at <= end_time)
            if post_type:
                query = query.filter(Post.post_type == post_type)
            if rkey:
                if isinstance(rkey, list):
                    query = query.filter(Post.rkey.in_(rkey))
                else:
                    query = query.filter(Post.rkey == rkey)

            # Handle text search
            if text_search:
                if text_search_type == 'ilike':
                    query = query.filter(Post.content.ilike(f'%{text_search}%'))
                elif text_search_type == 'fulltext':
                    query = query.filter(
                        func.to_tsvector('english', Post.content).match(text_search)
                    )

            # Get total count before pagination
            total_count = query.count()

            # Apply sorting
            if sort_order.lower() == 'desc':
                query = query.order_by(desc(getattr(Post, sort_by)))
            else:
                query = query.order_by(getattr(Post, sort_by))

            # Apply pagination
            query = query.limit(limit).offset(offset)

            # Execute query
            posts = query.all()
            logger.info(f"Found {len(posts)} posts")
            # for post in posts:
            #     logger.info(f"Post {post.id} with parent {post.parent_post_id}")

            # Handle parent posts inclusion
            if include_parent_posts:
                # Get parent post IDs
                parent_ids = [post.parent_post_id for post in posts if post.parent_post_id]
                logger.info(f"Found parent IDs: {parent_ids}")
                
                if parent_ids:
                    # Get parent posts
                    parent_posts = self.session.query(Post).filter(Post.id.in_(parent_ids)).all()
                    logger.info(f"Found {len(parent_posts)} parent posts")
                    for post in parent_posts:
                        logger.info(f"Parent post {post.id}")
                    
                    # Add parent posts to the list
                    all_posts = posts + parent_posts
                    logger.info(f"Combined {len(all_posts)} posts")
                    for post in all_posts:
                        logger.info(f"Combined post {post.id} with parent {post.parent_post_id}")
                    
                    # Sort the combined list
                    reverse = sort_order.lower() == 'desc'
                    all_posts.sort(
                        key=lambda x: getattr(x, sort_by),
                        reverse=reverse
                    )
                    
                    return all_posts, total_count

            return posts, total_count

        except Exception as e:
            logger.error(f"Error getting posts: {e}")
            raise

    def get_stats(self,
                 filter_name: Optional[str] = None,
                 hours: int = 24) -> List[CollectionStats]:
        """
        Get collection statistics for a filter.
        
        Args:
            filter_name: Optional filter name to get stats for
            hours: Number of hours of stats to retrieve
            
        Returns:
            List of CollectionStats objects
        """
        query = self.session.query(CollectionStats)
        
        if filter_name:
            filter_obj = self.get_filter(filter_name)
            if filter_obj:
                query = query.filter(CollectionStats.filter_id == filter_obj.id)
        
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        return query.filter(CollectionStats.timestamp >= cutoff).order_by(desc(CollectionStats.timestamp)).all()

    def get_stats_summary(self, hours: int = 24) -> Dict[str, Any]:
        """
        Get a summary of collection statistics for all filters.
        
        Args:
            hours: Number of hours of stats to include in summary
            
        Returns:
            Dictionary containing stats summary
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        
        # Get latest stats for each filter
        subquery = (
            self.session.query(
                CollectionStats.filter_id,
                func.max(CollectionStats.timestamp).label('max_timestamp')
            )
            .filter(CollectionStats.timestamp >= cutoff)
            .group_by(CollectionStats.filter_id)
            .subquery()
        )
        
        stats = (
            self.session.query(CollectionStats)
            .join(
                subquery,
                and_(
                    CollectionStats.filter_id == subquery.c.filter_id,
                    CollectionStats.timestamp == subquery.c.max_timestamp
                )
            )
            .all()
        )
        
        summary = {}
        for stat in stats:
            filter_obj = self.get_filter_by_id(stat.filter_id)
            if filter_obj:
                summary[filter_obj.name] = {
                    'total_posts': stat.total_posts,
                    'avg_posts_per_hour': stat.total_posts / hours if hours > 0 else 0,
                    'connection_status': stat.connection_status
                }
        
        return summary

    def get_filter_by_id(self, filter_id: int) -> Optional[Filter]:
        """
        Get a filter by its ID.
        
        Args:
            filter_id: ID of the filter to retrieve
            
        Returns:
            Filter object if found, None otherwise
        """
        return self.session.query(Filter).filter(Filter.id == filter_id).first()

    def get_posts_by_filter(self, filter_id: int, limit: int = 100, offset: int = 0) -> List[Post]:
        """
        Get posts for a specific filter.
        
        Args:
            filter_id: ID of the filter
            limit: Maximum number of posts to return
            offset: Number of posts to skip
            
        Returns:
            List of Post objects
        """
        return self.session.query(Post)\
            .join(post_filters)\
            .filter(post_filters.c.filter_id == filter_id)\
            .order_by(desc(Post.posted_at))\
            .offset(offset)\
            .limit(limit)\
            .all()

    def get_posts_by_date(self, start_date: datetime, end_date: datetime, limit: int = 100, offset: int = 0) -> List[Post]:
        """
        Get posts within a date range.
        
        Args:
            start_date: Start date for filtering
            end_date: End date for filtering
            limit: Maximum number of posts to return
            offset: Number of posts to skip
            
        Returns:
            List of Post objects
        """
        return self.session.query(Post)\
            .filter(Post.posted_at >= start_date)\
            .filter(Post.posted_at <= end_date)\
            .order_by(desc(Post.posted_at))\
            .offset(offset)\
            .limit(limit)\
            .all()

    def get_posts_by_author(self, author_did: str, limit: int = 100, offset: int = 0) -> List[Post]:
        """
        Get posts by a specific author.
        
        Args:
            author_did: Author's DID
            limit: Maximum number of posts to return
            offset: Number of posts to skip
            
        Returns:
            List of Post objects
        """
        return self.session.query(Post)\
            .filter(Post.author_did == author_did)\
            .order_by(desc(Post.posted_at))\
            .offset(offset)\
            .limit(limit)\
            .all()

    def get_filter_stats(self, filter_id: int) -> Dict[str, Any]:
        """
        Get statistics for a specific filter.
        
        Args:
            filter_id: ID of the filter
            
        Returns:
            Dictionary containing filter statistics
        """
        stats = self.session.query(
            func.count(Post.id).label('post_count'),
            func.min(Post.posted_at).label('first_post'),
            func.max(Post.posted_at).label('last_post')
        )\
        .join(post_filters)\
        .filter(post_filters.c.filter_id == filter_id)\
        .first()
        
        return {
            'post_count': stats.post_count if stats else 0,
            'first_post': stats.first_post if stats else None,
            'last_post': stats.last_post if stats else None
        }

    def get_author_stats(self, author_did: str) -> Dict[str, Any]:
        """
        Get statistics for a specific author.
        
        Args:
            author_did: Author's DID
            
        Returns:
            Dictionary containing author statistics
        """
        stats = self.session.query(
            func.count(Post.id).label('post_count'),
            func.min(Post.posted_at).label('first_post'),
            func.max(Post.posted_at).label('last_post')
        )\
        .filter(Post.author_did == author_did)\
        .first()
        
        return {
            'post_count': stats.post_count if stats else 0,
            'first_post': stats.first_post if stats else None,
            'last_post': stats.last_post if stats else None
        }

    def get_author_filters(self, author_did: str) -> List[Filter]:
        """
        Get filters associated with an author's posts.
        
        Args:
            author_did: Author's DID
            
        Returns:
            List of Filter objects
        """
        # First get the filter IDs
        filter_ids = self.session.query(post_filters.c.filter_id)\
            .join(Post)\
            .filter(Post.author_did == author_did)\
            .distinct()\
            .all()
        
        # Then get the filters
        if not filter_ids:
            return []
            
        return self.session.query(Filter)\
            .filter(Filter.id.in_([f[0] for f in filter_ids]))\
            .all()

    def refresh_filter(self, filter_obj: Filter) -> None:
        """
        Refresh the materialized view for a filter.
        
        Args:
            filter_obj: The filter object to refresh
            
        Raises:
            ValueError: If the filter object is invalid
        """
        if not filter_obj or not filter_obj.id:
            raise ValueError("Invalid filter object")
            
        view_name = filter_obj.get_materialized_view_name()
        try:
            # First check if the view exists
            result = self.session.execute(text(
                "SELECT EXISTS (SELECT FROM pg_matviews WHERE matviewname = :view_name)"
            ), {"view_name": view_name}).scalar()
            
            if not result:
                # Create the materialized view if it doesn't exist
                self.create_filter_view(filter_obj)
            
            # Refresh the materialized view
            self.session.execute(text(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {view_name}"))
            self.session.commit()
            
            # Update the filter's refresh timestamps
            filter_obj.update_last_refresh()
            self.session.commit()
            
            logger.info(f"Refreshed materialized view {view_name} for filter {filter_obj.name}")
        except Exception as e:
            self.session.rollback()
            logger.error(f"Error refreshing materialized view {view_name}: {str(e)}")
            raise

    def create_filter_view(self, filter_obj: Filter) -> None:
        """
        Create a materialized view for a filter.
        
        Args:
            filter_obj: The filter object to create a view for
            
        Raises:
            ValueError: If the filter object is invalid
        """
        if not filter_obj or not filter_obj.id:
            raise ValueError("Invalid filter object")
            
        view_name = filter_obj.get_materialized_view_name()
        try:
            # Create the materialized view
            self.session.execute(text(f"""
                CREATE MATERIALIZED VIEW IF NOT EXISTS {view_name} AS
                SELECT p.*
                FROM posts p
                JOIN post_filters pf ON p.id = pf.post_id
                WHERE pf.filter_id = :filter_id
                WITH DATA
            """), {"filter_id": filter_obj.id})
            
            # Create a unique index on id for concurrent refresh
            self.session.execute(text(f"""
                CREATE UNIQUE INDEX IF NOT EXISTS {view_name}_id_idx 
                ON {view_name} (id)
            """))
            
            # Create an index on posted_at for better performance
            self.session.execute(text(f"""
                CREATE INDEX IF NOT EXISTS {view_name}_posted_at_idx 
                ON {view_name} (posted_at DESC)
            """))
            
            self.session.commit()
            logger.info(f"Created materialized view {view_name} for filter {filter_obj.name}")
        except Exception as e:
            self.session.rollback()
            logger.error(f"Error creating materialized view {view_name}: {str(e)}")
            raise 