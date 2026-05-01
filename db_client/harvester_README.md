# Bluesky Harvester Database Client

A standalone client for interacting with the Bluesky Harvester database. This client provides a high-level interface for querying and managing Bluesky posts, filters, and collection statistics.

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your environment variables in a `.env` file:
```bash
DATABASE_URL=postgresql://user:password@localhost:5432/bluesky_harvester
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_TIMEOUT=30
DB_POOL_RECYCLE=1800
DB_CONNECT_TIMEOUT=10
```

## Usage

### Basic Usage

```python
from standalone_db_client import DBClient

# Using environment variables
with DBClient() as client:
    # Get all active filters
    filters = client.get_filters(active_only=True)
    
    # Get posts for a specific filter
    posts = client.get_posts_by_filter("my_filter")
    
    # Get statistics summary
    stats = client.get_stats_summary(hours=24)

# Using explicit database URL
database_url = "postgresql://user:password@localhost:5432/bluesky_harvester"
with DBClient(database_url=database_url) as client:
    # Your database operations here
    pass
```

### Filter Management

```python
with DBClient() as client:
    # Create a new filter
    filter_data = {
        "name": "my_filter",
        "keywords": ["keyword1", "keyword2"],
        "fetch_parent_posts": True
    }
    client.create_filter(**filter_data)
    
    # Update a filter
    client.update_filter("my_filter", is_active=False)
    
    # Delete a filter
    client.delete_filter("my_filter")
```

### Post Querying

```python
with DBClient() as client:
    # Get posts with pagination
    posts = client.get_posts(
        filter_name="my_filter",
        limit=100,
        offset=0,
        start_date=datetime.now() - timedelta(days=7)
    )
    
    # Search posts by text
    posts = client.search_posts("search term", filter_name="my_filter")
```

### Statistics

```python
with DBClient() as client:
    # Get collection statistics
    stats = client.get_stats(
        filter_name="my_filter",
        hours=24
    )
    
    # Get summary of all filters
    summary = client.get_stats_summary(hours=48)
```

## Configuration

The client supports the following configuration options through environment variables:

- `DATABASE_URL`: PostgreSQL connection string
- `DB_POOL_SIZE`: Maximum number of database connections (default: 5)
- `DB_MAX_OVERFLOW`: Maximum number of connections above pool size (default: 10)
- `DB_POOL_TIMEOUT`: Connection timeout in seconds (default: 30)
- `DB_POOL_RECYCLE`: Connection recycle time in seconds (default: 1800)
- `DB_CONNECT_TIMEOUT`: Initial connection timeout in seconds (default: 10)

## Error Handling

The client includes robust error handling for common database operations:

```python
try:
    with DBClient() as client:
        client.create_filter("my_filter", ["keyword1"])
except ValueError as e:
    print(f"Validation error: {e}")
except Exception as e:
    print(f"Database error: {e}")
```

## Best Practices

1. Always use the client as a context manager (`with` statement) to ensure proper cleanup.
2. Use connection pooling settings appropriate for your application's scale.
3. Implement proper error handling for database operations.
4. Use pagination for large result sets.
5. Close the client explicitly if not using context manager.

## Contributing

Feel free to submit issues and enhancement requests! 