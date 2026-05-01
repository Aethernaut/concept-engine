from typing import Optional, List, Dict
from .iharvester_client import InternationalHarvesterClient
from concept_engine.ingest_config import BlueskyIHAdapterConfig
from concept_engine.models.document import Document, BlueskyMeta
from concept_engine.utils.helpers import generate_id, has_at_least_n_words, is_url
from ..base import BaseAdapter
from datetime import datetime
import dateutil.parser
import time
import logging

logger = logging.getLogger(__name__)

class BlueskyIHAdapter(BaseAdapter):
    """An adapter for retrieving Bluesky posts from the International Harvester database."""
    
    def __init__(self, config: BlueskyIHAdapterConfig):
        super().__init__(retry_config=config.retry_config)
        self.config = config
        self.client = None
    
    async def _connect_impl(self) -> None:
        """Connect to the International Harvester database."""
        self.client = InternationalHarvesterClient(self.config.database_url)
    
    async def _disconnect_impl(self) -> None:
        """Disconnect from the International Harvester database."""
        if self.client:
            self.client.session.close()
            self.client = None
    
    # async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[Dict]:
    #     """Fetch Bluesky posts from the International Harvester database."""
    #     if not self.client:
    #         raise RuntimeError("Not connected to database")
        
    #     # Query posts using configured parameters
    #     posts = self.client.get_posts(
    #         filter_name=self.config.filter_name,
    #         search_term=self.config.search_term,
    #         start_time=self.config.start_time,
    #         end_time=self.config.end_time,
    #         limit=self.config.max_docs
    #     )
        
    #     # Transform posts into expected format
    #     transformed_posts = []
    #     for post in posts:
    #         # Convert numeric ID to string
    #         post_id = str(post.get('id', ''))
            
    #         # Get created_at timestamp and ensure it's a datetime
    #         created_at = post.get('created_at')
    #         if created_at and isinstance(created_at, str):
    #             try:
    #                 created_at = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
    #             except ValueError:
    #                 created_at = None
            
    #         transformed_post = {
    #             'id': generate_id("bluesky", include_timestamp=False, uuid_length=16),
    #             'type': 'POST',  # Required field
    #             'pub_time': created_at,
    #             'text': post.get('text', ''),
    #             'original_text': post.get('text', ''),  # Required field
    #             'metadata': {  # Required field
    #                 'source': 'bluesky_ih',
    #                 'author': post.get('author', {}).get('handle', ''),
    #                 'uri': post.get('uri', ''),
    #                 'cid': post.get('cid', '')
    #             },
    #             'creator_email': post.get('author', {}).get('email', '')  # Required field
    #         }
    #         transformed_posts.append(transformed_post)
        
    #     return transformed_posts 
    
    async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[Document]:
        """
        Fetch Bluesky posts from the International Harvester database and transform them into Document objects.
        """
        if not self.client:
            raise RuntimeError("Not connected to database")
        
        start_time = time.time()
        
        # Query posts using configured parameters
        logger.info("Starting database query...")

        result = self.client.get_posts(
            filter_name=self.config.filter_name,
            text_search=self.config.search_term,
            text_search_type='ilike',
            start_time=self.config.start_time,
            end_time=self.config.end_time,
            limit=self.config.max_docs, 
            offset=0
        )

        posts = result[0] if isinstance(result, tuple) else result
        logger.info(f"Found {len(posts)} posts in filter {self.config.filter_name} with fulltext search for {self.config.search_term}")

        if posts:
            print("Example post:")
            print(posts[0].content)

        query_time = time.time() - start_time
        logger.info(f"Database query completed in {query_time:.2f} seconds. Retrieved {len(posts)} posts.")
        
        docs_list = []
        transform_start = time.time()
        for post in posts:
            # Skip posts with no content or invalid content
            if not post.content or not isinstance(post.content, str) or len(post.content.strip()) == 0:
                logger.warning(f"Skipping post {post.id} due to missing or invalid content")
                continue

            # Get created_at timestamp and ensure it's a datetime
            created_at = post.posted_at
            if created_at and isinstance(created_at, str):
                try:
                    created_at = dateutil.parser.parse(created_at)
                except (ValueError, TypeError):
                    created_at = None

            # Create Document object
            doc = Document(
                id=generate_id("bluesky", include_timestamp=False, uuid_length=16),
                type='POST',
                source="Bluesky",
                subsource=self.config.filter_name,
                pub_time=created_at,
                original_text=post.content.strip(),  # Ensure text is stripped
                creator_email='j.s.risch@gmail.com',
                metadata=None,                       # Generic metadata
                platform_meta=BlueskyMeta(           # Platform-specific metadata
                    rkey=post.rkey,                  # AT Protocol "Record Key"
                    did=post.author_did,             # User ID
                    uri="",                          # Construct the URI for this post (not native)
                    parent_uri="",                   # URI of parent post
                    root_uri="",                     # URI of root post
                    original_post={}                 # Full original post JSON
                ),
                enhancements=None                    # Added by processing pipeline later
            )
            docs_list.append(doc)
        
        transform_time = time.time() - transform_start
        logger.info(f"Post transformation completed in {transform_time:.2f} seconds.")
        
        # Clean up the text and drop docs that are too short or only contain a URL
        process_start = time.time()
        processed_docs = []
        for doc in docs_list:
            if not doc.original_text or not isinstance(doc.original_text, str):  # Skip if text is None or not a string
                continue
                
            processed_text = doc.original_text[:self.config.max_doc_chars].replace('\n', ' ').strip()
            if not processed_text:  # Skip if text is empty after processing
                continue
                
            if (has_at_least_n_words(processed_text, self.config.min_doc_words) and 
                not is_url(processed_text)):
                doc.original_text = processed_text
                processed_docs.append(doc)

        too_short = 0
        for doc in processed_docs:
            if has_at_least_n_words(processed_text, 10)==False:
                print(doc.original_text)
                too_short += 1
        print(f"Num too short: {too_short}")

        # Truncate the list if a limit has been specified
        processed_docs = processed_docs[:self.config.max_docs]
        
        process_time = time.time() - process_start
        total_time = time.time() - start_time
        logger.info(f"Text processing completed in {process_time:.2f} seconds.")
        logger.info(f"Total processing time: {total_time:.2f} seconds. Final document count: {len(processed_docs)}")
    
        return processed_docs