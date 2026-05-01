# bluesky.py
from .base import BaseAdapter
from concept_engine.models.document import Document, BlueskyMeta
from concept_engine.ingest_config import BlueskyAdapterConfig
from concept_engine.utils.helpers import generate_id, random_date, has_at_least_n_words, is_url
from typing import Optional, Iterator, List, Dict
from pathlib import Path
import json, logging
from tqdm import tqdm
import dateutil.parser

logger = logging.getLogger(__name__)

class BlueskyAdapter(BaseAdapter):
    """ An adapter for JSON List data produced by the Bluesky Jetstream 
    service. See the "Bluesky Harvester" notebook for an example of how
    to collect data from the Jetstream firehose. The Jetstream JSON schema
    is detailed below.
    """
        
    def __init__(self, config: BlueskyAdapterConfig):
        super().__init__(retry_config=config.retry_config)  # Pass retry_config to parent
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
        Loads jsonl files containing Bluesky posts from the directory structure generated
        by the Bluesky Harvester notebook.

        Returns:
            docs_df: A Pandas DataFrame with the following columns:
                doc_id: The document id
                pub_time: The publication datetime (Bluesky "createdAt")
                text: The text of the post
                source: The source of the document ("Bluesky")
                metadata: The full Jetstream JSON object
        """
        # TODO: Filter input docs using a query param

        docs_list = []
        for post in self.iter_archived_posts(self.config.filepath):
            # Parse the datetime and convert to date only
            created_at = dateutil.parser.parse(post['record']['createdAt'])

            doc = Document(
                id = generate_id("bluesky", include_timestamp=False, uuid_length=16),
                type = 'POST',
                source = "Bluesky",
                subsource = None,
                pub_time = created_at,
                original_text = post['record']['text'],
                creator_email = 'j.s.risch@gmail.com',
                metadata = None,                        # Generic metadata,
                platform_meta = BlueskyMeta(            # Platform-specific metadata
                    rkey = post['rkey'],                # AT Protocol "Record Key"
                    did = post['did'],                  # User ID
                    uri = self.get_post_uri(post),      # Construct the URI for this post (not native)
                    parent_uri = post.get('record', {}).get('reply', {}).get('parent', {}).get('uri'), # URI of parent post
                    root_uri = post.get('record', {}).get('reply', {}).get('root', {}).get('uri'),     # URI of root post
                    original_post = post                # Full original post JSON
                ), 
                enhancements = None                     # Added by processing pipeline later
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

        # Truncate the list if a limit has been specified
        processed_docs = processed_docs[:self.config.max_docs]
    
        return processed_docs

    def iter_archived_posts(self, root_dir: str | Path) -> Iterator[Dict]:
        """
        Iterate through all archived posts from the BlueskyArchiver directory structure.
        Memory efficient as it yields posts one at a time.
        
        Args:
            root_dir: Root directory containing the archived posts
            
        Yields:
            Post dictionaries one at a time
            
        Example:
            for post in iter_archived_posts("./bluesky_archive"):
                # Process each post

        """
        root_path = Path(root_dir)
        if not root_path.exists():
            raise FileNotFoundError(f"Directory not found: {root_dir}")
        
        # Find all JSONL files
        jsonl_files = list(root_path.rglob("*.jsonl"))
        if not jsonl_files:
            logging.warning(f"No JSONL files found in {root_dir}")
            return
        
        post_count = 0
        file_count = 0
        
        # Show progress bar for files
        for jsonl_file in tqdm(jsonl_files, desc="Processing files"):
            try:
                with open(jsonl_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            post = json.loads(line.strip())
                            post_count += 1
                            yield post
                        except json.JSONDecodeError as e:
                            logging.error(f"Error parsing JSON in {jsonl_file}: {e}")
                            continue
                file_count += 1
            except Exception as e:
                logging.error(f"Error reading file {jsonl_file}: {e}")
                continue

    def get_post_uri(self, post):
        """Derive a Bluesky post's URI from its did and rkey"""
        did = post.get('did')
        rkey = post.get('rkey')
        
        if did and rkey:
            return f"at://{did}/app.bsky.feed.post/{rkey}"
        return None
    
"""
Bluesky Jetstream JSON schema

### Base Post ###

The root post object. THe other objects below are optional components
that are included a "record" element of the post.
{
  "handle": null,
  "record": {
    "$type": "app.bsky.feed.post",
    "createdAt": "ISO-8601 timestamp",
    "text": "string",
    "langs": ["language_codes"],
  },
  "rkey": "string",
  "did": "string",
  "time_us": number
}

### Embed Types (Optional) ###
An Embed is a standalone content attachment that is displayed separately
from the post text. There are three types.

# External Link
A reference to an external object, in the form of a URI.

"embed": {
  "$type": "app.bsky.embed.external",
  "external": {
    "description": "string",
    "thumb": {
      "$type": "blob",
      "ref": { "$link": "string" },
      "mimeType": "string",
      "size": number
    },
    "title": "string",
    "uri": "string"
  }
}

# Image
An image embedded in a post.

"embed": {
  "$type": "app.bsky.embed.images",
  "images": [{
    "alt": "string",
    "aspectRatio": {
      "height": number,
      "width": number
    },
    "image": {
      "$type": "blob",
      "ref": { "$link": "string" },
      "mimeType": "string",
      "size": number
    }
  }]
}

# Record (Post) Reference
A CID or URI reference to another post.
"embed": {
  "$type": "app.bsky.embed.record",
  "record": {
    "cid": "string",
    "uri": "string"
  }
}

### Facets (Optional) ###
A Facet is an inline text decorator that marks up portions of the post 
text itself. Three types: Tags, Links, and (user) Mentions.

"facets": [{
  "features": [{
    "$type": "app.bsky.richtext.facet#tag|link|mention",
    "tag": "string",  // for tags
    "uri": "string",  // for links
    "did": "string"   // for mentions
  }],
  "index": {
    "byteEnd": number,
    "byteStart": number
  }
}]

### Replies (Optional) ###
Replies link together posts in a conversation thread using CIDs (Content 
Identifiers) and URIs to reference the other posts. Reply objects contain 
links to both the immediate parent and the root post of the thread

"reply": {
  "parent": {
    "cid": "string",
    "uri": "string"
  },
  "root": {
    "cid": "string",
    "uri": "string"
  }
}

"""



