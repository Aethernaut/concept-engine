#!/usr/bin/env python3
"""
Test script for advanced database operations.

This script tests the more complex functionality of the database client:
1. Filter-based post retrieval
2. Materialized view operations
3. Date range filtering
4. Combined filters
5. Full-text search
6. Parent post inclusion
7. Pagination
"""

import os
import sys
import time
import logging
import unittest
from datetime import datetime, timezone, timedelta
from unittest import TestCase
from dotenv import load_dotenv
from harvester_client import HarvesterClient
from models import PostType, Post, Filter  

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TestAdvancedOperations(TestCase):
    """Test advanced database operations."""

    @classmethod
    def setUpClass(cls):
        """Set up test environment."""
        logger.info("Setting up test environment...")
        # Load environment variables
        load_dotenv()
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL not found in environment variables")

        # Initialize database client
        cls.db = HarvesterClient(database_url)
        logger.info("Database client initialized")

        # Get test data
        cls.test_filter = cls._get_test_filter()
        cls.test_author = cls._get_test_author()
        cls.test_post = cls._get_test_post()
        logger.info("Test data loaded")

    @classmethod
    def _get_test_filter(cls):
        """Get a test filter from the database."""
        logger.info("Getting test filter...")
        filters = cls.db.get_filters()
        filter = filters[0] if filters else None
        if filter:
            logger.info(f"Found test filter: {filter.name}")
        else:
            logger.warning("No test filter found")
        return filter

    @classmethod
    def _get_test_author(cls):
        """Get a test author from the database."""
        logger.info("Getting test author...")
        posts = cls.db.get_posts(limit=1)[0]
        author = posts[0].author_did if posts else None
        if author:
            logger.info(f"Found test author: {author}")
        else:
            logger.warning("No test author found")
        return author

    @classmethod
    def _get_test_post(cls):
        """Get a test post from the database."""
        logger.info("Getting test post...")
        posts = cls.db.get_posts(limit=1)[0]
        post = posts[0] if posts else None
        if post:
            logger.info(f"Found test post: {post.id}")
        else:
            logger.warning("No test post found")
        return post

    def _log_test_result(self, test_name: str, start_time: float, success: bool, count: int = 0):
        """Log test result with timing information."""
        duration = time.time() - start_time
        status = "PASSED" if success else "FAILED"
        logger.info(f"{'='*80}")
        logger.info(f"Test: {test_name}")
        logger.info(f"Status: {status}")
        logger.info(f"Duration: {duration:.2f}s")
        logger.info(f"Count: {count}")
        logger.info(f"{'='*80}")

    def test_get_posts_by_date_range(self):
        """Test retrieving posts by date range."""
        start_time = time.time()
        logger.info("Testing retrieval of posts by date range...")
        try:
            end_time = datetime.now(timezone.utc)
            start_time_range = end_time - timedelta(days=1)
            logger.info(f"Date range: {start_time_range} to {end_time}")
            
            result = self.db.get_posts(start_time=start_time_range, end_time=end_time, limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            
            logger.info(f"Found {len(posts)} posts in date range")
            for post in posts:
                logger.info(f"Post {post.id} posted at {post.posted_at}")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            for post in posts:
                # Ensure both times are timezone-aware
                post_time = post.posted_at.replace(tzinfo=timezone.utc) if post.posted_at.tzinfo is None else post.posted_at
                self.assertGreaterEqual(post_time, start_time_range)
                self.assertLessEqual(post_time, end_time)
            self._log_test_result("test_get_posts_by_date_range", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_by_date_range", start_time, False)
            raise e

    def test_get_posts_by_filter(self):
        """Test retrieving posts by filter."""
        if not self.test_filter:
            self.skipTest("No active filters found in database")

        start_time = time.time()
        logger.info("Testing retrieval of posts by filter...")
        try:
            logger.info(f"Using filter: {self.test_filter.name}")
            result = self.db.get_posts(filter_name=self.test_filter.name, limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            
            logger.info(f"Found {len(posts)} posts for filter")
            for post in posts:
                logger.info(f"Post {post.id} in filter {self.test_filter.name}")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            self._log_test_result("test_get_posts_by_filter", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_by_filter", start_time, False)
            raise e

    def test_get_posts_include_parent_posts(self):
        """Test including parent posts functionality."""
        start_time = time.time()
        logger.info("Testing parent post inclusion...")
        try:
            # Create a test filter
            test_filter = Filter(
                name="test_filter",
                keywords=["test"],
                is_active=True,
                created_at=datetime.now(timezone.utc),
                fetch_parent_posts=True
            )
            self.db.session.add(test_filter)
            self.db.session.commit()
            logger.info(f"Created test filter: {test_filter.id}")

            # Create a parent post
            parent_post = Post(
                id=1000000,  # Use a high ID to avoid conflicts
                rkey="test_parent",
                author_did="test_author",
                content="Test parent post",
                post_type=PostType.ORIGINAL.value,  # Use the string value
                posted_at=datetime.now(timezone.utc)
            )
            self.db.session.add(parent_post)
            self.db.session.commit()
            logger.info(f"Created parent post: {parent_post.id}")

            # Create a reply post
            reply_post = Post(
                id=1000001,  # Use a high ID to avoid conflicts
                rkey="test_reply",
                author_did="test_author",
                content="Test reply post",
                post_type=PostType.REPLY.value,  # Use the string value
                parent_post_id=parent_post.id,
                posted_at=datetime.now(timezone.utc)
            )
            self.db.session.add(reply_post)
            self.db.session.commit()
            logger.info(f"Created reply post: {reply_post.id} with parent {reply_post.parent_post_id}")

            # Add posts to filter
            parent_post.filters.append(test_filter)
            reply_post.filters.append(test_filter)
            self.db.session.commit()
            logger.info("Added posts to filter")

            # Get the reply post with parent posts included
            result = self.db.get_posts(
                filter_name="test_filter",  # Use the filter
                post_type=PostType.REPLY.value,  # Use the string value
                include_parent_posts=True,
                limit=10
            )
            posts_with_parents = result[0] if isinstance(result, tuple) else result
            
            logger.info(f"Found {len(posts_with_parents)} posts with parents")
            for post in posts_with_parents:
                logger.info(f"Post {post.id} with parent {post.parent_post_id}")

            self.assertIsNotNone(posts_with_parents)
            self.assertIsInstance(posts_with_parents, list)
            self.assertGreaterEqual(len(posts_with_parents), 1)

            # Find our test reply post
            test_reply = None
            for post in posts_with_parents:
                if post.id == reply_post.id:
                    test_reply = post
                    break

            self.assertIsNotNone(test_reply, "Test reply post not found in results")
            self.assertEqual(test_reply.parent_post_id, parent_post.id, "Test reply post has wrong parent ID")

            # Find our test parent post
            test_parent = None
            for post in posts_with_parents:
                if post.id == parent_post.id:
                    test_parent = post
                    break

            self.assertIsNotNone(test_parent, "Test parent post not found in results")
            self.assertEqual(test_parent.id, parent_post.id, "Test parent post has wrong ID")

            self._log_test_result("test_get_posts_include_parent_posts", start_time, True, len(posts_with_parents))

            # Clean up test data
            self.db.session.delete(reply_post)
            self.db.session.delete(parent_post)
            self.db.session.delete(test_filter)
            self.db.session.commit()
            logger.info("Cleaned up test data")

        except Exception as e:
            # Clean up test data even if test fails
            try:
                self.db.session.delete(reply_post)
                self.db.session.delete(parent_post)
                self.db.session.delete(test_filter)
                self.db.session.commit()
                logger.info("Cleaned up test data after failure")
            except:
                pass
            self._log_test_result("test_get_posts_include_parent_posts", start_time, False)
            raise e

    def test_get_posts_materialized_view(self):
        """Test materialized view usage."""
        if not self.test_filter:
            self.skipTest("No active filters found in database")

        start_time = time.time()
        logger.info("Testing materialized view usage...")
        try:
            # Test with materialized view
            logger.info("Testing with materialized view...")
            result = self.db.get_posts(
                filter_name=self.test_filter.name,
                use_materialized_view=True,
                limit=5
            )
            posts_with_view = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts_with_view)} posts with materialized view")
            
            self.assertIsNotNone(posts_with_view)
            self.assertIsInstance(posts_with_view, list)

            # Test without materialized view
            logger.info("Testing without materialized view...")
            result = self.db.get_posts(
                filter_name=self.test_filter.name,
                use_materialized_view=False,
                limit=5
            )
            posts_without_view = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts_without_view)} posts without materialized view")

            self.assertIsNotNone(posts_without_view)
            self.assertIsInstance(posts_without_view, list)

            # Results should be the same (though order might differ)
            self.assertEqual(len(posts_with_view), len(posts_without_view))
            self._log_test_result("test_get_posts_materialized_view", start_time, True, len(posts_with_view))
        except Exception as e:
            self._log_test_result("test_get_posts_materialized_view", start_time, False)
            raise e

    def test_get_posts_pagination(self):
        """Test pagination functionality."""
        start_time = time.time()
        logger.info("Testing pagination...")
        try:
            # Get first page
            logger.info("Getting first page...")
            result = self.db.get_posts(limit=5)
            posts, total_count = result
            logger.info(f"Found {len(posts)} posts on first page (total: {total_count})")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            first_page_ids = {post.id for post in posts}

            # Get second page
            logger.info("Getting second page...")
            result = self.db.get_posts(limit=5, offset=5)
            next_posts, next_total = result
            logger.info(f"Found {len(next_posts)} posts on second page (total: {next_total})")
            
            self.assertIsNotNone(next_posts)
            self.assertIsInstance(next_posts, list)
            self.assertLessEqual(len(next_posts), 5)
            second_page_ids = {post.id for post in next_posts}

            # Verify no overlap between pages
            overlap = first_page_ids & second_page_ids
            if overlap:
                logger.warning(f"Found overlapping posts: {overlap}")
            self.assertFalse(overlap)
            
            self._log_test_result("test_get_posts_pagination", start_time, True, len(posts) + len(next_posts))
        except Exception as e:
            self._log_test_result("test_get_posts_pagination", start_time, False)
            raise e

    def test_get_posts_with_combined_filters(self):
        """Test retrieving posts with combined filters."""
        if not self.test_filter or not self.test_author:
            self.skipTest("Missing required test data")

        start_time = time.time()
        logger.info("Testing combined filter retrieval...")
        try:
            end_time = datetime.now(timezone.utc)
            start_time_range = end_time - timedelta(days=7)
            total_posts = 0

            # Test filter + date range
            logger.info("Testing filter + date range...")
            result = self.db.get_posts(
                filter_name=self.test_filter.name,
                start_time=start_time_range,
                end_time=end_time,
                limit=5
            )
            posts = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts)} posts with filter + date range")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            total_posts += len(posts)

            # Test author + date range
            logger.info("Testing author + date range...")
            result = self.db.get_posts(
                author_did=self.test_author,
                start_time=start_time_range,
                end_time=end_time,
                limit=5
            )
            posts = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts)} posts with author + date range")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            total_posts += len(posts)

            # Test filter + fulltext search + date range
            logger.info("Testing filter + fulltext search + date range...")
            search_term = self.test_post.content.split()[0] if self.test_post.content else "test"
            logger.info(f"Using search term: {search_term}")
            
            result = self.db.get_posts(
                filter_name=self.test_filter.name,
                text_search=search_term,
                text_search_type='fulltext',
                start_time=start_time_range,
                end_time=end_time,
                limit=5
            )
            posts = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts)} posts with filter + fulltext search + date range")
            
            for post in posts:
                logger.info(f"Post {post.id}: {post.content[:50]}...")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            
            # Verify all posts are within date range
            for post in posts:
                post_time = post.posted_at.replace(tzinfo=timezone.utc) if post.posted_at.tzinfo is None else post.posted_at
                self.assertGreaterEqual(post_time, start_time_range)
                self.assertLessEqual(post_time, end_time)
            
            total_posts += len(posts)

            self._log_test_result("test_get_posts_with_combined_filters", start_time, True, total_posts)
        except Exception as e:
            self._log_test_result("test_get_posts_with_combined_filters", start_time, False)
            raise e

    def test_get_posts_with_text_search_fulltext(self):
        """Test text search using fulltext mode."""
        if not self.test_post:
            self.skipTest("No posts found in database")

        start_time = time.time()
        logger.info("Testing text search with fulltext mode...")
        try:
            search_term = self.test_post.content.split()[0] if self.test_post.content else "test"
            logger.info(f"Using search term: {search_term}")
            
            result = self.db.get_posts(text_search=search_term, text_search_type='fulltext', limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            logger.info(f"Found {len(posts)} posts matching search term")
            
            for post in posts:
                logger.info(f"Post {post.id}: {post.content[:50]}...")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            self._log_test_result("test_get_posts_with_text_search_fulltext", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_with_text_search_fulltext", start_time, False)
            raise e

def main():
    """Run the tests."""
    unittest.main()

if __name__ == '__main__':
    main() 