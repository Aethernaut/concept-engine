# Bluesky Harvester Database Client

This README describes how to use the `DBClient` class from `db_client.py` to retrieve and manage data from the Bluesky Harvester database.

## Overview

The `DBClient` class provides a convenient interface to interact with the Bluesky Harvester database. It offers methods to:

- Manage filters (create, read, update, delete)
- Retrieve posts with flexible filtering options
- Access collection statistics and summaries

## Installation

First, ensure you have the required dependencies:

```bash
pip install sqlalchemy python-dotenv
```

## Setup

Before using the client, you need to set up a connection to the database:

1. **Environment Variable**: Create a `.env` file with your database connection string:

```
DATABASE_URL=postgresql://username:password@host:port/database
```

2. **Direct Configuration**: Alternatively, you can pass the database URL directly when initializing the client.

## Usage Examples

### Initializing the Client

```python
from db_client import DBClient

# Using environment variable
client = DBClient()

# Or with explicit database URL
client = DBClient(database_url="postgresql://username:password@host:port/database")

# Using context manager (recommended for automatic cleanup)
with DBClient() as client:
    # your code here
```

### Working with Filters

Filters define the keywords used to collect Bluesky posts.

```python
# Get all available filters
filters = client.get_filters()

# Get a specific filter
filter = client.get_filter("ai_discussion")

# Create a new filter
new_filter = client.create_filter(
    name="tech_news",
    keywords=["technology", "AI", "programming"],
    is_active=True
)

# Update an existing filter
updated_filter = client.update_filter(
    filter_name="tech_news",
    keywords=["technology", "AI", "programming", "coding"]
)

# Toggle a filter's active status
toggled_filter = client.toggle_filter("tech_news")

# Delete a filter
client.delete_filter("tech_news")
```

### Retrieving Posts

Retrieve posts with various filtering options:

```python
from datetime import datetime, timedelta

# Get recent posts (last 100)
recent_posts = client.get_posts(limit=100)

# Get posts from a specific filter
ai_posts = client.get_posts(filter_name="ai_discussion")

# Get posts containing a specific term
search_results = client.get_posts(search_term="machine learning")

# Get posts from a specific user
user_posts = client.get_posts(author_did="did:plc:abcdefg")

# Get posts from the last 24 hours
one_day_ago = datetime.utcnow() - timedelta(days=1)
recent_posts = client.get_posts(start_date=one_day_ago)

# Get posts within a date range
start = datetime(2023, 5, 1)
end = datetime(2023, 5, 31)
may_posts = client.get_posts(start_date=start, end_date=end)

# Combine multiple filters
filtered_posts = client.get_posts(
    filter_name="tech_news",
    search_term="python",
    start_date=one_day_ago,
    limit=50
)

# Get a specific post by ID
post = client.get_post(post_id=12345)
```

### Accessing Collection Statistics

Monitor how many posts are being collected:

```python
# Get stats for the last 24 hours (default)
stats = client.get_stats()

# Get stats for a specific filter
filter_stats = client.get_stats(filter_name="ai_discussion")

# Get stats for a specific time period
stats = client.get_stats(hours=48)  # Last 48 hours

# Get stats for a custom date range
start = datetime(2023, 5, 1)
end = datetime(2023, 5, 31)
may_stats = client.get_stats(start_date=start, end_date=end)

# Get a summary of collection stats
summary = client.get_stats_summary(hours=24)
```

## Data Structure

### Filter Data

```python
{
    "id": 1,
    "name": "ai_discussion",
    "keywords": ["AI", "artificial intelligence", "machine learning"],
    "is_active": True,
    "created_at": datetime.datetime(2023, 1, 1, 0, 0, 0)
}
```

### Post Data

```python
{
    "id": 123,
    "bluesky_id": "at://did:plc:abc123/app.bsky.feed.post/xyz",
    "author_did": "did:plc:abc123",
    "content": "This is a Bluesky post about AI.",
    "posted_at": datetime.datetime(2023, 5, 15, 12, 30, 0),
    "collected_at": datetime.datetime(2023, 5, 15, 12, 31, 0),
    "filters": ["ai_discussion", "tech_news"]
}
```

### Stats Data

```python
{
    "id": 456,
    "filter_id": 1,
    "filter_name": "ai_discussion",
    "timestamp": datetime.datetime(2023, 5, 15, 13, 0, 0),
    "posts_collected": 42,
    "connection_status": "connected"
}
```

## Error Handling

The client will raise exceptions for configuration errors (like missing database URL). For most operations, methods return `None` or `False` when an operation fails (e.g., getting a non-existent filter).

It's good practice to check return values:

```python
filter = client.get_filter("non_existent_filter")
if filter is None:
    print("Filter not found")
```

## Performance Considerations

For large datasets, consider:
- Using pagination (offset/limit) when retrieving posts
- Specifying date ranges to limit result sets
- Being specific with your filter criteria to reduce query time