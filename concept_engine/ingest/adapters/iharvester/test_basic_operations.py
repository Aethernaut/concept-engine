#!/usr/bin/env python3
"""
Test script for basic database operations.

This script tests the basic functionality of the database client:
1. Database connection
2. Basic post retrieval
3. Filter retrieval
4. Author operations
5. Basic statistics
"""

import sys
from pathlib import Path
import time
import os
from dotenv import load_dotenv
from iharvester_client import InternationalHarvesterClient
from models import PostType, Post, Filter

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import unittest
from datetime import datetime, timedelta, timezone
from sqlalchemy import text
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TestBasicOperations(unittest.TestCase):
    """Test cases for basic database operations."""

    def setUp(self):
        """Set up test environment."""
        logger.info("Setting up test environment...")
        # Load environment variables
        load_dotenv()
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL not found in environment variables")

        # Initialize database client
        self.db = InternationalHarvesterClient(database_url)
        logger.info("Database client initialized")
        # Get some test data from the database
        self.test_filter = self.db.get_filters(active_only=True)[0] if self.db.get_filters(active_only=True) else None
        self.test_author = self.db.session.execute(text("SELECT author_did FROM posts LIMIT 1")).scalar()
        self.test_rkey = self.db.session.execute(text("SELECT rkey FROM posts LIMIT 1")).scalar()
        self.test_post = self.db.session.execute(text("SELECT * FROM posts LIMIT 1")).first()

    def tearDown(self):
        """Clean up test environment."""
        self.db.close()

    def _log_test_result(self, test_name: str, start_time: float, success: bool, result_count: int = None):
        """Helper method to log test results with timing information."""
        duration = time.time() - start_time
        status = "PASSED" if success else "FAILED"
        count_info = f" (retrieved {result_count} items)" if result_count is not None else ""
        logger.info(f"Test '{test_name}' {status} in {duration:.3f} seconds{count_info}")

    def test_connection(self):
        """Test database connection."""
        start_time = time.time()
        logger.info("Testing database connection...")
        try:
            with self.db.engine.connect() as conn:
                result = conn.execute(text("SELECT 1"))
                self.assertEqual(result.scalar(), 1)
            self._log_test_result("test_connection", start_time, True)
        except Exception as e:
            self._log_test_result("test_connection", start_time, False)
            raise e

    def test_get_posts_basic(self):
        """Test basic post retrieval."""
        start_time = time.time()
        logger.info("Testing basic post retrieval...")
        try:
            result = self.db.get_posts(limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            self._log_test_result("test_get_posts_basic", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_basic", start_time, False)
            raise e

    def test_get_posts_by_author(self):
        """Test retrieving posts by author."""
        if not self.test_author:
            self.skipTest("No posts found in database")
            
        start_time = time.time()
        logger.info("Testing retrieval of posts by author...")
        try:
            result = self.db.get_posts(author_did=self.test_author, limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            for post in posts:
                self.assertEqual(post.author_did, self.test_author)
            self._log_test_result("test_get_posts_by_author", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_by_author", start_time, False)
            raise e

    def test_get_posts_by_rkey(self):
        """Test retrieving posts by record key."""
        start_time = time.time()
        logger.info("Testing retrieval of posts by record key...")
        try:
            result = self.db.get_posts(rkey=self.test_rkey, limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            
            logger.info(f"Found {len(posts)} posts with rkey {self.test_rkey}")
            for post in posts:
                logger.info(f"Post {post.id} with rkey {post.rkey}")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            for post in posts:
                self.assertEqual(post.rkey, self.test_rkey)
            self._log_test_result("test_get_posts_by_rkey", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_by_rkey", start_time, False)
            raise e

    def test_get_posts_by_post_type(self):
        """Test retrieving posts by post type."""
        start_time = time.time()
        logger.info("Testing retrieval of posts by post type...")
        try:
            total_posts = 0
            for post_type in ['ORIGINAL', 'REPLY']:
                result = self.db.get_posts(post_type=post_type, limit=5)
                posts = result[0] if isinstance(result, tuple) else result
                self.assertIsNotNone(posts)
                self.assertIsInstance(posts, list)
                self.assertLessEqual(len(posts), 5)
                for post in posts:
                    self.assertEqual(post.post_type, post_type)
                total_posts += len(posts)
            self._log_test_result("test_get_posts_by_post_type", start_time, True, total_posts)
        except Exception as e:
            self._log_test_result("test_get_posts_by_post_type", start_time, False)
            raise e

    def test_get_posts_with_text_search_ilike(self):
        """Test text search using ilike mode."""
        start_time = time.time()
        logger.info("Testing text search with ilike mode...")
        try:
            search_term = self.test_post.content.split()[0] if self.test_post.content else "test"
            logger.info(f"Using search term: {search_term}")
            
            result = self.db.get_posts(text_search=search_term, text_search_type='ilike', limit=5)
            posts = result[0] if isinstance(result, tuple) else result
            
            logger.info(f"Found {len(posts)} posts matching search term")
            for post in posts:
                logger.info(f"Post {post.id}: {post.content[:50]}...")
            
            self.assertIsNotNone(posts)
            self.assertIsInstance(posts, list)
            self.assertLessEqual(len(posts), 5)
            self._log_test_result("test_get_posts_with_text_search_ilike", start_time, True, len(posts))
        except Exception as e:
            self._log_test_result("test_get_posts_with_text_search_ilike", start_time, False)
            raise e

    def test_get_posts_sorting(self):
        """Test sorting functionality."""
        start_time = time.time()
        logger.info("Testing sorting options...")
        try:
            # Test descending order
            result = self.db.get_posts(sort_by='posted_at', sort_order='desc', limit=5)
            posts_desc = result[0] if isinstance(result, tuple) else result
            
            # Test ascending order
            result = self.db.get_posts(sort_by='posted_at', sort_order='asc', limit=5)
            posts_asc = result[0] if isinstance(result, tuple) else result
            
            # Verify descending order
            for i in range(len(posts_desc) - 1):
                self.assertGreaterEqual(
                    posts_desc[i].posted_at,
                    posts_desc[i + 1].posted_at
                )
            
            # Verify ascending order
            for i in range(len(posts_asc) - 1):
                self.assertLessEqual(
                    posts_asc[i].posted_at,
                    posts_asc[i + 1].posted_at
                )
            
            self._log_test_result("test_get_posts_sorting", start_time, True, len(posts_desc) + len(posts_asc))
        except Exception as e:
            self._log_test_result("test_get_posts_sorting", start_time, False)
            raise e

    def test_get_filters(self):
        """Test retrieving filters."""
        start_time = time.time()
        logger.info("Testing retrieval of filters...")
        try:
            filters = self.db.get_filters()
            self.assertIsNotNone(filters)
            self.assertIsInstance(filters, list)
            self._log_test_result("test_get_filters", start_time, True, len(filters))
        except Exception as e:
            self._log_test_result("test_get_filters", start_time, False)
            raise e

    def test_get_filter_by_id(self):
        """Test retrieving filter by ID."""
        if not self.test_filter:
            self.skipTest("No filters found in database")
            
        start_time = time.time()
        logger.info("Testing retrieval of filter by ID...")
        try:
            filter_data = self.db.get_filter_by_id(self.test_filter.id)
            self.assertIsNotNone(filter_data)
            self.assertEqual(filter_data.id, self.test_filter.id)
            self._log_test_result("test_get_filter_by_id", start_time, True)
        except Exception as e:
            self._log_test_result("test_get_filter_by_id", start_time, False)
            raise e

    def test_get_filter_stats(self):
        """Test retrieving filter statistics."""
        if not self.test_filter:
            self.skipTest("No filters found in database")
            
        start_time = time.time()
        logger.info("Testing retrieval of filter statistics...")
        try:
            stats = self.db.get_filter_stats(self.test_filter.id)
            self.assertIsNotNone(stats)
            self._log_test_result("test_get_filter_stats", start_time, True)
        except Exception as e:
            self._log_test_result("test_get_filter_stats", start_time, False)
            raise e

    def test_get_author_stats(self):
        """Test retrieving author statistics."""
        if not self.test_author:
            self.skipTest("No posts found in database")
            
        start_time = time.time()
        logger.info("Testing retrieval of author statistics...")
        try:
            stats = self.db.get_author_stats(self.test_author)
            self.assertIsNotNone(stats)
            self._log_test_result("test_get_author_stats", start_time, True)
        except Exception as e:
            self._log_test_result("test_get_author_stats", start_time, False)
            raise e

    def test_get_author_filters(self):
        """Test retrieving filters for an author."""
        if not self.test_author:
            self.skipTest("No posts found in database")
            
        start_time = time.time()
        logger.info("Testing retrieval of filters for an author...")
        try:
            filters = self.db.get_author_filters(self.test_author)
            self.assertIsNotNone(filters)
            self.assertIsInstance(filters, list)
            self._log_test_result("test_get_author_filters", start_time, True, len(filters))
        except Exception as e:
            self._log_test_result("test_get_author_filters", start_time, False)
            raise e

def main():
    """Run the tests."""
    unittest.main()

if __name__ == '__main__':
    main() 