from .factory import AdapterFactory
from .twenty_newsgroups import TwentyNewsgroupsAdapter, TwentyNewsgroupsAdapterConfig
from .bluesky import BlueskyAdapter, BlueskyAdapterConfig
from .reddit import RedditAdapter, RedditAdapterConfig
from .rss import RssAdapter, RssAdapterConfig
from .iharvester.adapter import BlueskyIHAdapter
from concept_engine.ingest_config import BlueskyIHAdapterConfig
import logging

logger = logging.getLogger(__name__)

def register_adapters():
    """Register all available data adapters with error handling and duplicate checking"""
    adapters_to_register = [
        ("twenty_newsgroups", TwentyNewsgroupsAdapter, TwentyNewsgroupsAdapterConfig),
        ("bluesky", BlueskyAdapter, BlueskyAdapterConfig),
        ("reddit", RedditAdapter, RedditAdapterConfig),
        ("rss", RssAdapter, RssAdapterConfig),
        ("bluesky_ih", BlueskyIHAdapter, BlueskyIHAdapterConfig)
    ]
    
    try:
        for name, adapter, config in adapters_to_register:
            if name in AdapterFactory.get_available_adapters():
                logger.warning(f"Adapter {name} already registered, skipping")
                continue
            AdapterFactory.register(name, adapter, config)
            logger.debug(f"Successfully registered adapter: {name}")
    except Exception as e:
        logger.error(f"Failed to register adapters: {str(e)}")
        raise

# Called when the package is imported
register_adapters()