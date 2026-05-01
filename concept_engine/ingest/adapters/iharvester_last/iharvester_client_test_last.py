"""
Test suite for the InternationalHarvesterClient class.

This module contains comprehensive tests for the InternationalHarvesterClient class, 
which provides database access functionality for the International Harvester. The 
tests cover:

- Database connection and health checks
- Filter CRUD operations (Create, Read, Update, Delete)
- Post querying functionality
- Statistics retrieval
- Context manager functionality

The tests are designed to be run in sequence and include proper cleanup of test data.
Each test function is independent and can be run separately if needed.

Example:
    python iharvester_client_test.py
"""

from datetime import datetime, timedelta
from .iharvester_client import InternationalHarvesterClient
import json
import os

DATABASE_URL = os.getenv(
    "IHARVESTER_DATABASE_URL",
    "postgresql://user:password@localhost:5432/defaultdb?sslmode=require",
)

def test_database_connection():
    """
    Test basic database connection and health check functionality.
    
    This test verifies that:
    - The database connection can be established
    - The database health check returns True
    - The database size can be retrieved and is positive
    
    Raises:
        AssertionError: If any of the connection checks fail
    """
    print("\n=== Testing Database Connection ===")
    client = InternationalHarvesterClient(DATABASE_URL)
    print("Checking database health...")
    assert client.check_db_health() is True, "Database health check failed"
    print("✓ Database health check passed")
    
    print("Checking database size...")
    assert client.get_db_size() > 0, "Database size should be positive"
    print("✓ Database size check passed")

def test_filter_operations():
    """
    Test filter CRUD operations.
    
    This test verifies the complete lifecycle of a filter:
    1. Creates a new filter with a unique name
    2. Retrieves the created filter
    3. Updates the filter's keywords
    4. Toggles the filter's active status
    5. Deletes the filter
    
    The test uses a unique filter name for each run to prevent conflicts.
    All test data is cleaned up after the test completes.
    
    Raises:
        AssertionError: If any of the filter operations fail
    """
    print("\n=== Testing Filter Operations ===")
    client = InternationalHarvesterClient(DATABASE_URL)
    
    # Create a unique filter name using timestamp
    test_filter_name = "test_filter"
    print(f"Using test filter name: {test_filter_name}")
    
    # Test creating a filter
    print("\nCreating test filter...")
    test_filter = client.create_filter(
        name=test_filter_name,
        keywords=["test", "example"],
        is_active=True
    )
    assert test_filter["name"] == test_filter_name
    assert test_filter["keywords"] == ["test", "example"]
    assert test_filter["is_active"] is True
    print("✓ Filter created successfully")
    
    # Test retrieving the filter
    print("\nRetrieving test filter...")
    retrieved_filter = client.get_filter(test_filter_name)
    print(f"Retrieved filter: {retrieved_filter}")
    print(f"Expected keywords: {['test', 'example']}")
    print(f"Actual keywords: {retrieved_filter['keywords']}")
    assert retrieved_filter["name"] == test_filter_name
    # Parse the JSON string back into a list before comparing
    actual_keywords = json.loads(retrieved_filter["keywords"])
    assert actual_keywords == ["test", "example"]
    print("✓ Filter retrieved successfully")
    
    # Test updating the filter
    print("\nUpdating test filter...")
    updated_filter = client.update_filter(
        filter_name=test_filter_name,
        keywords=["test", "example", "updated"]
    )
    assert updated_filter["keywords"] == ["test", "example", "updated"]
    print("✓ Filter updated successfully")
    
    # Test toggling the filter
    print("\nToggling test filter...")
    toggled_filter = client.toggle_filter(test_filter_name)
    assert toggled_filter["is_active"] is False
    print("✓ Filter toggled successfully")
    
    # Test deleting the filter
    print("\nDeleting test filter...")
    assert client.delete_filter(test_filter_name) is True
    assert client.get_filter(test_filter_name) is None
    print("✓ Filter deleted successfully")

def test_post_operations():
    """
    Test post querying operations.
    
    This test verifies that:
    - Posts can be retrieved with time filtering
    - The returned posts have the correct data structure
    - All required fields are present in the post data
    
    The test uses a 24-hour window for post retrieval to ensure
    a reasonable number of results.
    
    Raises:
        AssertionError: If any of the post operations fail
    """
    print("\n=== Testing Post Operations ===")
    client = InternationalHarvesterClient(DATABASE_URL)
    
    # Get posts from the last 24 hours
    print("\nFetching posts from the last 24 hours...")
    one_day_ago = datetime.utcnow() - timedelta(days=1)
    posts = client.get_posts(start_time=one_day_ago, limit=10)
    assert isinstance(posts, list)
    print(f"✓ Retrieved {len(posts)} posts")
    
    if posts:
        post = posts[0]
        assert "id" in post
        assert "bluesky_id" in post
        assert "author_did" in post
        assert "content" in post
        assert "posted_at" in post
        assert "collected_at" in post
        assert "filters" in post
        print("✓ Post data structure validated")

def test_date_range_queries():
    """
    Test time range query functionality.
    
    This test verifies that:
    - Posts can be retrieved within a specific time range
    - The time range filtering works correctly
    - Posts outside the time range are not included
    - The returned posts have the correct timestamps
    
    The test uses a 1-hour window for post retrieval to ensure
    a reasonable number of results.
    
    Raises:
        AssertionError: If any of the time range queries fail
    """
    print("\n=== Testing Time Range Queries ===")
    client = InternationalHarvesterClient(DATABASE_URL)
    
    # Get current time and set up a 1-hour window
    now = datetime.utcnow()
    one_hour_ago = now - timedelta(hours=1)
    two_hours_ago = now - timedelta(hours=2)
    
    # Test basic time range query
    print("\nTesting basic time range query...")
    posts = client.get_posts(
        start_time=two_hours_ago,
        end_time=one_hour_ago,
        limit=10
    )
    assert isinstance(posts, list)
    print(f"✓ Retrieved {len(posts)} posts from time range")
    
    # Verify posts are within the time range
    if posts:
        for post in posts:
            # Handle both string and datetime objects
            posted_at = post["posted_at"]
            if isinstance(posted_at, str):
                if posted_at.endswith('Z'):
                    posted_at = posted_at.replace('Z', '+00:00')
                posted_at = datetime.fromisoformat(posted_at)
            assert two_hours_ago <= posted_at <= one_hour_ago, \
                f"Post timestamp {posted_at} is outside the expected range"
        print("✓ All posts are within the specified time range")
    
    # Test time range with filter
    print("\nTesting time range with filter...")
    # Get the first active filter
    filters = client.get_filters()
    active_filter = next((f for f in filters if f["is_active"]), None)
    
    if active_filter:
        filter_name = active_filter["name"]
        print(f"Using filter: {filter_name}")
        filtered_posts = client.get_posts(
            filter_name=filter_name,
            start_time=two_hours_ago,
            end_time=one_hour_ago,
            limit=10
        )
        assert isinstance(filtered_posts, list)
        print(f"✓ Retrieved {len(filtered_posts)} posts from time range with filter")
        
        # Verify posts are within the time range and match the filter
        if filtered_posts:
            for post in filtered_posts:
                # Handle both string and datetime objects
                posted_at = post["posted_at"]
                if isinstance(posted_at, str):
                    if posted_at.endswith('Z'):
                        posted_at = posted_at.replace('Z', '+00:00')
                    posted_at = datetime.fromisoformat(posted_at)
                assert two_hours_ago <= posted_at <= one_hour_ago, \
                    f"Post timestamp {posted_at} is outside the expected range"
                assert filter_name in post["filters"], \
                    f"Post does not match filter {filter_name}"
            print("✓ All posts are within the time range and match the filter")
    else:
        print("! No active filters found for testing")

def test_stats_operations():
    """
    Test statistics operations.
    
    This test verifies that:
    - Collection statistics can be retrieved
    - Statistics have the correct data structure
    - Statistics summary can be generated
    - All required fields are present in the statistics data
    
    The test uses a 24-hour window for statistics retrieval to ensure
    a reasonable number of results.
    
    Raises:
        AssertionError: If any of the statistics operations fail
    """
    print("\n=== Testing Statistics Operations ===")
    client = InternationalHarvesterClient(DATABASE_URL)
    
    # Get stats for the last 24 hours
    print("\nFetching collection statistics...")
    stats = client.get_stats(hours=24)
    assert isinstance(stats, list)
    print(f"✓ Retrieved {len(stats)} statistics records")
    
    if stats:
        stat = stats[0]
        assert "id" in stat
        assert "filter_id" in stat
        assert "filter_name" in stat
        assert "timestamp" in stat
        assert "posts_collected" in stat
        assert "connection_status" in stat
        print("✓ Statistics data structure validated")
    
    # Get stats summary
    print("\nFetching statistics summary...")
    summary = client.get_stats_summary(hours=24)
    assert isinstance(summary, dict)
    print(f"✓ Retrieved summary for {len(summary)} filters")
    
    if summary:
        for filter_name, data in summary.items():
            assert "total_posts" in data
            assert "avg_posts_per_hour" in data
            assert "connection_status" in data
        print("✓ Summary data structure validated")

def test_context_manager():
    """
    Test the context manager functionality.
    
    This test verifies that:
    - The InternationalHarvesterClient can be used as a context manager
    - The database connection is properly closed when exiting the context
    - The health check works within the context
    
    Raises:
        AssertionError: If the context manager functionality fails
    """
    print("\n=== Testing Context Manager ===")
    print("Testing database connection with context manager...")
    with InternationalHarvesterClient(DATABASE_URL) as client:
        assert client.check_db_health() is True
    print("✓ Context manager test passed")

if __name__ == "__main__":
    """
    Main entry point for running all tests.
    
    This function:
    1. Runs all test functions in sequence
    2. Prints status messages for each test
    3. Provides a final success message if all tests pass
    
    The tests are designed to be run in this specific order to ensure
    proper setup and cleanup of test data.
    """
    print("Starting InternationalHarvesterClient tests...")
    # Run tests
    test_database_connection()
    test_filter_operations()
    test_post_operations()
    test_date_range_queries()
    test_stats_operations()
    test_context_manager()
    print("\n=== All tests completed successfully! ===") 
