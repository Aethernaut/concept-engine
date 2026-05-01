# reddit.py
from .base import BaseAdapter
from concept_engine.models.document import Document, RedditMeta
from concept_engine.ingest_config import RedditAdapterConfig
from concept_engine.utils.helpers import generate_id, has_at_least_n_words, is_url
from typing import Optional, Iterator, List, Dict
from pathlib import Path
import csv
import logging
from tqdm import tqdm
from datetime import datetime
import dateutil.parser

logger = logging.getLogger(__name__)

class RedditAdapter(BaseAdapter):
    """ An adapter for CSV data containing Reddit comments.
    
    This adapter loads data from CSV files containing Reddit comments 
    and converts them into Document objects for further processing.
    """
        
    def __init__(self, config: RedditAdapterConfig):
        retry_config = getattr(config, 'retry_config', None) # Handle case where retry_config is None
        super().__init__(retry_config=retry_config)          # Pass retry_config to parent
        self.config = config
    
    async def _connect_impl(self) -> None:
        """
        Implementation of connection logic. For file-based adapter, this is 
        a no-op since there's no persistent connection.
        """
        pass
    
    async def _disconnect_impl(self) -> None:
        """
        Implementation of disconnection logic. For file-based adapter, this is 
        a no-op since there's no persistent connection.
        """
        if hasattr(self, 'session') and self.session:
            await self.session.close()
            self.session = None

    async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[Document]:
        """
        Loads CSV files containing Reddit comments from the specified directory.

        Args:
            query: Optional dictionary for filtering the data (TBD)

        Returns:
            List[Document]: A list of Document objects containing the processed Reddit comments
        """
        # TODO: Filter input docs using a query param

        docs_list = []
        for comment in self.iter_reddit_comments(self.config.filepath):
            # Parse the datetime
            try:
                created_at = dateutil.parser.parse(comment['comment_utc'])
            except (ValueError, TypeError):
                # Fall back to current time if parsing fails
                created_at = datetime.now()
            
            # Convert comment_score to int if possible
            try:
                comment_score = int(comment['comment_score'])
            except (ValueError, TypeError):
                comment_score = None

            doc = Document(
                id=generate_id("reddit", include_timestamp=False, uuid_length=16),
                type='POST',
                source="Reddit",
                subsource=comment['subreddit_name'],
                pub_time=created_at,
                original_text=comment['comment_body'],
                creator_email='j.s.risch@gmail.com',
                metadata=None,                    # Generic metadata
                platform_meta=RedditMeta(         # Platform-specific metadata
                    submission_id=comment['submission_id'],
                    parent_id=comment['parent_id'],
                    comment_id=comment.get('comment_id'),
                    comment_score=comment_score
                ),
                enhancements=None                 # Added by processing pipeline later
            )
            docs_list.append(doc)

        # Clean up the text and drop docs that are too short or only contain a URL
        processed_docs = []
        for doc in docs_list:
            # Skip documents with None pub_time
            if doc.pub_time is None:
                logger.warning(f"Skipping document with ID {doc.id} due to missing publication time")
                continue

            processed_text = doc.original_text[:self.config.max_doc_chars].replace('\n', ' ').strip()
            if (has_at_least_n_words(processed_text, self.config.min_doc_words) and 
                not is_url(processed_text)):
                doc.original_text = processed_text
                processed_docs.append(doc)

        # Truncate the list if a limit has been specified
        processed_docs = processed_docs[:self.config.max_docs]
    
        return processed_docs

    def iter_reddit_comments(self, root_dir: Path) -> Iterator[Dict]:
        """
        Iterate through all Reddit comments from CSV files in the specified directory.
        Memory efficient as it yields comments one at a time.
        
        Args:
            root_dir: Path object pointing to directory containing the CSV files
                
        Yields:
            Comment dictionaries one at a time
        """
        if not root_dir.exists():
            raise FileNotFoundError(f"Directory not found: {root_dir}")
        
        # Find all CSV files
        csv_files = list(root_dir.glob("*.csv"))
        if not csv_files:
            logging.warning(f"No CSV files found in {root_dir}")
            return
        
        comment_count = 0
        file_count = 0
        
        # Show progress bar for files
        for csv_file in tqdm(csv_files, desc="Processing files"):
            try:
                with open(csv_file, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            comment_count += 1
                            yield row
                        except Exception as e:
                            logging.error(f"Error processing row in {csv_file}: {e}")
                            continue
                file_count += 1
            except Exception as e:
                logging.error(f"Error reading file {csv_file}: {e}")
                continue
        
        logging.info(f"Processed {comment_count} comments from {file_count} files") 