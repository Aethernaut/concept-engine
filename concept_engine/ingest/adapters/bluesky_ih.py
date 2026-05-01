from datetime import datetime
from typing import Optional, List
from .base import BaseAdapter
from concept_engine.ingest_config import BlueskyIHAdapterConfig
from concept_engine.models.document import Document, BlueskyMeta
# from concept_engine.ingest_config import RetryConfig
from concept_engine.ingest.adapters.iharvester.iharvester_client import InternationalHarvesterClient
from concept_engine.utils.helpers import has_at_least_n_words, is_url, generate_id
import logging

logger = logging.getLogger(__name__)

class BlueskyIHAdapter(BaseAdapter):
    """An adapter for retrieving Bluesky posts from the International Harvester database.
    
    This adapter connects to the International Harvester database and retrieves Bluesky posts
    based on configured filters, search terms, and date ranges. Posts are mapped to Document
    objects for further processing.
    """
    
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
    
    async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[Document]:
        """Fetch Bluesky posts from the International Harvester database.
        
        Args:
            query: Optional additional query parameters (not used in this implementation)
            
        Returns:
            List of Document objects containing the retrieved posts
        """
        if not self.client:
            raise RuntimeError("Not connected to database")
        
        # Query posts using configured parameters
        result = self.client.get_posts(
            filter_name=self.config.filter_name,
            text_search=self.config.search_term,
            text_search_type='fulltext',
            start_time=self.config.start_time,
            end_time=self.config.end_time,
            limit=self.config.max_docs,
            offset=0
        )

        posts = result[0] if isinstance(result, tuple) else result
        logger.info(f"Found {len(posts)} posts in filter {self.config.filter_name} with fulltext search for {self.config.search_term}")

        print("Example post:")
        print(posts[0].content)

        # Map posts to Document objects
        docs = []
        for post in posts:
            # Pre-process text before creating Document
            processed_text = post["content"][:self.config.max_doc_chars].replace('\n', ' ').strip()
            
            # Skip if text is too short or only contains a URL
            if not has_at_least_n_words(processed_text, self.config.min_doc_words) or is_url(processed_text):
                continue
                
            # Get language information if available
            lang_info = post.get("langs", [])
            detected_lang = lang_info[0] if lang_info else None
            
            doc = Document(
                id=generate_id("bluesky", include_timestamp=False, uuid_length=16),
                type="POST",
                source="bluesky",
                subsource=self.config.filter_name or "all",  # Use "all" if no filter specified
                pub_time=post["posted_at"],
                original_text=processed_text,  # Use pre-processed text
                creator_email=post.get("author_email"),  # Use if available
                metadata={
                    "detected_lang": detected_lang,
                    "search_term": self.config.search_term if self.config.search_term else None
                },
                platform_meta=BlueskyMeta(
                    rkey=post["rkey"],
                    did=post["author_did"],
                    uri=f"at://{post['author_did']}/app.bsky.feed.post/{post['rkey']}",
                    parent_uri=post.get("parent_uri"),  # Use correct field name
                    root_uri=post.get("root_uri"),  # Use if available
                    original_post=post
                ),
                enhancements=None  # Added by processing pipeline later
            )
            docs.append(doc)
        
        return docs 