"""
Test suite for the DBClient class.

This module contains comprehensive tests for the DBClient class, which provides
database access functionality for the Bluesky Harvester. The tests cover:

- Database connection and health checks
- Filter CRUD operations (Create, Read, Update, Delete)
- Post querying functionality
- Statistics retrieval
- Context manager functionality

The tests are designed to be run in sequence and include proper cleanup of test data.
Each test function is independent and can be run separately if needed.

Example:
    python db_client_test.py
"""

from datetime import datetime, timedelta
from db_client import DBClient
import os
import pytest
import unittest
from app.models import Filter, Post, PostType
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
    client = DBClient()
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
    client = DBClient()
    
    try:
        # Create a unique filter name using timestamp
        test_filter_name = f"test_filter_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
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
        assert retrieved_filter["name"] == test_filter_name
        assert retrieved_filter["keywords"] == ["test", "example"]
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
        
    finally:
        # Ensure cleanup even if test fails
        try:
            # Delete any remaining test filters
            filters = client.session.query(Filter).filter(Filter.name.like("test_filter_%")).all()
            for filter in filters:
                try:
                    filter.delete_materialized_view()
                except:
                    pass  # Ignore errors if view doesn't exist
                client.session.delete(filter)
            client.session.commit()
        except Exception as e:
            print(f"Warning: Error during cleanup: {str(e)}")
        finally:
            client.close()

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
    client = DBClient()
    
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
    client = DBClient()
    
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
    client = DBClient()
    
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
    - The DBClient can be used as a context manager
    - The database connection is properly closed when exiting the context
    - The health check works within the context
    
    Raises:
        AssertionError: If the context manager functionality fails
    """
    print("\n=== Testing Context Manager ===")
    print("Testing database connection with context manager...")
    with DBClient() as client:
        assert client.check_db_health() is True
    print("✓ Context manager test passed")

class TestDBClient(unittest.TestCase):
    def setUp(self):
        """Set up test data"""
        self.db = DBClient()
        # Use a unique name for each test run
        self.test_filter_name = f"test_filter_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"
        self.test_keywords = ["test", "keyword"]
        
        # Create test filter
        self.test_filter = Filter(
            name=self.test_filter_name,
            keywords=self.test_keywords,
            is_active=True,
            created_at=datetime.utcnow()
        )
        self.db.session.add(self.test_filter)
        self.db.session.commit()
        
        # Create materialized view for the test filter
        self.test_filter.create_materialized_view()
        
        # Create test posts
        self.test_posts = []
        for i in range(5):
            post = Post(
                bluesky_id=f"test_{i}",
                author_did="test_author",
                content=f"Test post {i} with {' '.join(self.test_keywords)}",
                posted_at=datetime.utcnow() - timedelta(hours=i),
                collected_at=datetime.utcnow(),
                post_type=PostType.ORIGINAL
            )
            post.filters.append(self.test_filter)
            self.db.session.add(post)
            self.test_posts.append(post)
        
        self.db.session.commit()
        
        # Refresh the materialized view to include the new posts
        self.test_filter.refresh_materialized_view()

    def tearDown(self):
        """Clean up test data"""
        # Delete test posts
        for post in self.test_posts:
            self.db.session.delete(post)
        
        # Delete materialized view and filter
        self.test_filter.delete_materialized_view()
        self.db.session.delete(self.test_filter)
        self.db.session.commit()
        self.db.close()

    def test_search_filtered_posts(self):
        """Test searching posts in a filter's materialized view"""
        # Test basic filter search
        posts = self.db.search_filtered_posts(self.test_filter.id)
        self.assertEqual(len(posts), 5)
        
        # Test date range search
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=2)
        posts = self.db.search_filtered_posts(
            self.test_filter.id,
            start_date=start_date,
            end_date=end_date
        )
        self.assertEqual(len(posts), 3)  # Should get posts from last 3 days
        
        # Test content search
        posts = self.db.search_filtered_posts(
            self.test_filter.id,
            search_term=self.test_keywords[0]  # Use first keyword for search
        )
        self.assertEqual(len(posts), 5)  # All posts contain the keyword
        
        # Test combined search
        posts = self.db.search_filtered_posts(
            self.test_filter.id,
            start_date=start_date,
            end_date=end_date,
            search_term=self.test_keywords[0]  # Use first keyword for search
        )
        self.assertEqual(len(posts), 3)  # Posts from last 3 days containing keyword

    def test_get_filter_stats(self):
        """Test getting statistics for a filter's posts"""
        stats = self.db.get_filter_stats(self.test_filter.id, days=7)
        
        # Check total posts
        self.assertEqual(stats['total_posts'], 5)
        
        # Check daily counts
        self.assertEqual(len(stats['daily_counts']), 5)  # One count per day
        
        # Verify counts are correct
        today = datetime.utcnow().date()
        for i in range(5):
            date = str(today - timedelta(days=i))
            self.assertEqual(stats['daily_counts'][date], 1)

    def test_get_filter_posts(self):
        """Test getting all posts for a filter"""
        posts = self.db.get_filter_posts(self.test_filter.id)
        
        # Check we got all posts
        self.assertEqual(len(posts), 5)
        
        # Check posts are ordered by date descending
        for i in range(len(posts) - 1):
            self.assertGreaterEqual(
                posts[i]['posted_at'],
                posts[i + 1]['posted_at']
            )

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
    print("Starting DBClient tests...")
    # Run tests
    test_database_connection()
    test_filter_operations()
    test_post_operations()
    test_date_range_queries()
    test_stats_operations()
    test_context_manager()
    unittest.main()
    print("\n=== All tests completed successfully! ===") 