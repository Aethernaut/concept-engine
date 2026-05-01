from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any, Union, Tuple
from sqlalchemy import Column, Integer, String, DateTime, Boolean, Interval, func, JSON, Table, ForeignKey
from sqlalchemy.orm import declarative_base, relationship
from enum import Enum

# Create base class for declarative models
Base = declarative_base()

class PostType(str, Enum):
    """Enum for post types."""
    ORIGINAL = 'ORIGINAL'
    REPLY = 'REPLY'
    REPOST = 'REPOST'
    QUOTE = 'QUOTE' 

# Association table for posts and filters
post_filters = Table(
    'post_filters',
    Base.metadata,
    Column('post_id', Integer, ForeignKey('posts.id', ondelete='CASCADE'), primary_key=True),
    Column('filter_id', Integer, ForeignKey('filters.id', ondelete='CASCADE'), primary_key=True)
)

class Post(Base):
    """Model representing a Bluesky post."""
    __tablename__ = 'posts'

    id = Column(Integer, primary_key=True)
    bluesky_id = Column(String)
    rkey = Column(String)
    author_did = Column(String, nullable=False)
    content = Column(String)         # text type in PostgreSQL
    posted_at = Column(DateTime)     # timestamp without time zone
    collected_at = Column(DateTime)  # timestamp without time zone
    raw_data = Column(JSON)
    parent_post_id = Column(Integer, ForeignKey('posts.id'))
    parent_bluesky_id = Column(String)
    parent_rkey = Column(String)
    reply_to_did = Column(String)
    post_type = Column(String, nullable=False, default=PostType.ORIGINAL.value)
    filters = relationship('Filter', secondary=post_filters, back_populates='posts')

class CollectionStats(Base):
    """Model for tracking post collection statistics."""
    __tablename__ = 'collection_stats'

    id = Column(Integer, primary_key=True)
    filter_id = Column(Integer, ForeignKey('filters.id', ondelete='CASCADE'))
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    total_posts = Column(Integer, default=0)
    new_posts = Column(Integer, default=0)
    parent_posts = Column(Integer, default=0)
    connection_status = Column(String)
    error_message = Column(String)

class SearchResult:
    """Class to cache and manage paginated search results."""
    
    def __init__(self, 
                 query_id: str,
                 total_count: int,
                 first_page: List[Post],
                 last_post_id: Optional[int] = None,
                 last_post_timestamp: Optional[datetime] = None):
        self.query_id = query_id
        self.total_count = total_count
        self.first_page = first_page
        self.last_post_id = last_post_id
        self.last_post_timestamp = last_post_timestamp
        self.created_at = datetime.now(timezone.utc)
        self.expires_at = self.created_at + timedelta(hours=1)  # Cache for 1 hour


class Filter(Base):
    __tablename__ = 'filters'

    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)
    keywords = Column(JSON)
    is_active = Column(Boolean, default=True)
    fetch_parent_posts = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    last_refresh = Column(DateTime(timezone=True))
    next_refresh = Column(DateTime(timezone=True))
    posts = relationship('Post', secondary=post_filters, back_populates='filters')

    def get_materialized_view_name(self):
        """Get the name of the materialized view for this filter."""
        return f"filter_{self.id}_posts"

    def needs_refresh(self):
        """Check if the materialized view needs to be refreshed."""
        if not self.next_refresh:
            return True
        # Ensure next_refresh is timezone-aware
        if self.next_refresh.tzinfo is None:
            self.next_refresh = self.next_refresh.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= self.next_refresh

    def update_last_refresh(self):
        """Update the last refresh timestamp."""
        self.last_refresh = datetime.now(timezone.utc)
        # Schedule next refresh for 12 hours from now
        self.next_refresh = self.last_refresh + timedelta(hours=12)

