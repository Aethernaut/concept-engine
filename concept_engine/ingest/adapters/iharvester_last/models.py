from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Boolean, ForeignKey, JSON, Table, Index, Text, Enum
from sqlalchemy.orm import relationship
from enum import Enum as PyEnum
from .database import Base

class PostType(PyEnum):
    ORIGINAL = "ORIGINAL"
    REPLY = "REPLY"

class Post(Base):
    __tablename__ = "posts"
    
    id = Column(Integer, primary_key=True, index=True)
    bluesky_id = Column(String, unique=True, index=True)
    rkey = Column(String, index=True)  # The record key from Bluesky
    author_did = Column(String, index=True)
    content = Column(Text)  # Changed to Text for unlimited content
    posted_at = Column(DateTime, index=True)  # Added index for time-based queries
    collected_at = Column(DateTime, default=datetime.utcnow, index=True)  # Added index for time-based queries
    raw_data = Column(JSON(none_as_null=True), comment='Maximum size: 1MB')  # Added size limit comment
    post_type = Column(Enum(PostType), nullable=False, default=PostType.ORIGINAL, index=True)  # New field for post type
    
    # Reply/thread relationship fields
    parent_post_id = Column(Integer, ForeignKey('posts.id', ondelete='SET NULL'), nullable=True, index=True)  # Changed to reference integer primary key
    parent_bluesky_id = Column(String, index=True)  # Added to store the bluesky_id of parent
    parent_rkey = Column(String, index=True)     # The rkey of the parent post
    reply_to_did = Column(String, index=True)    # The DID of the author being replied to
    
    # Relationships
    filters = relationship("Filter", secondary="post_filters")
    parent = relationship("Post", remote_side=[id], backref="replies", foreign_keys=[parent_post_id])  # Updated to use id instead of bluesky_id

    # Add composite indexes for common query patterns
    __table_args__ = (
        Index('idx_posts_posted_collected', 'posted_at', 'collected_at'),
        Index('idx_posts_author_time', 'author_did', 'posted_at'),
    )

class Filter(Base):
    __tablename__ = "filters"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    keywords = Column(JSON)  # Changed to JSON type to match database
    is_active = Column(Boolean, default=True)
    fetch_parent_posts = Column(Boolean, default=False)  # New column to control parent post fetching
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    stats = relationship("CollectionStats", back_populates="filter")

class CollectionStats(Base):
    __tablename__ = "collection_stats"
    
    id = Column(Integer, primary_key=True, index=True)
    filter_id = Column(Integer, ForeignKey("filters.id"))
    timestamp = Column(DateTime, nullable=False)
    posts_collected = Column(Integer, nullable=False)
    connection_status = Column(String, nullable=False)
    
    filter = relationship("Filter", back_populates="stats")

post_filters = Table(
    "post_filters",
    Base.metadata,
    Column("post_id", Integer, ForeignKey("posts.id")),
    Column("filter_id", Integer, ForeignKey("filters.id")),
)