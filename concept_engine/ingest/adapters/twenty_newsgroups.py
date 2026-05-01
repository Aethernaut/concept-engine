from .base import BaseAdapter
from concept_engine.models.document import Document
from concept_engine.ingest_config import TwentyNewsgroupsAdapterConfig
from concept_engine.utils.helpers import generate_id, random_date, has_at_least_n_words, is_url
from typing import Optional, List
from datetime import datetime, timezone
from pathlib import Path
import json, logging

logger = logging.getLogger(__name__)
    
class TwentyNewsgroupsAdapter(BaseAdapter):
    def __init__(self, config: TwentyNewsgroupsAdapterConfig):
        super().__init__(retry_config=config.retry_config)  # Pass retry_config to parent
        self.config = config
    
    async def _connect_impl(self) -> None:
        pass
    
    async def _disconnect_impl(self) -> None:
        """
        Implementation of disconnection logic.
        For file-based adapter, this is a no-op since there's no persistent connection.
        """
        pass

    async def _fetch_data_impl(self, query: Optional[dict] = None) -> List[Document]:
        """
        Loads a jsonl file containing the scikit-learn "20 newsgroups" dataset.

        Returns:
            docs_df: A Pandas DataFrame with the following columns:
                doc_id: The document id
                pub_time: The publication datetime (randomly generated)
                text: The text of the document
                source: The source of the document
        """

        logger.info(f"Loading input file {self.config.filepath}")

        # Load input texts from jsonl file
        input_docs = []
        with open(self.config.filepath, 'r') as jsonl_file:
            for line in jsonl_file:
                data = json.loads(line)
                input_docs.append(data)
        in_docs = input_docs[:self.config.max_docs]

        # Convert the jsonl to a list of Documents
        docs_list = []
        for in_doc in in_docs:
            doc = Document(
                id = generate_id("20newsgroups", include_timestamp=False, uuid_length=16),
                type = 'POST',
                source = "20newsgroups",
                subsource = in_doc['metadata']['label_text'],
                pub_time=  random_date(
                    start_time=datetime(2024, 12, 1, tzinfo=timezone.utc),
                    end_time=datetime(2024, 12, 31, tzinfo=timezone.utc),
                    include_time=True
                ),
                original_text = in_doc['page_content'],
                creator_email = 'j.s.risch@gmail.com',
                metadata = None,
                platform_meta = None, # No source-specific metadata
                enhancements = None   # Added later
            )
            docs_list.append(doc)

        # Clean up the text and drop docs that are too short or only contain a URL
        processed_docs = []
        for doc in docs_list:
            processed_text = doc.original_text[:self.config.max_doc_chars].replace('\n', ' ').strip()
            if (has_at_least_n_words(processed_text, self.config.min_doc_words) and 
                not is_url(processed_text)):
                doc.original_text = processed_text
                processed_docs.append(doc)
    
        return processed_docs
