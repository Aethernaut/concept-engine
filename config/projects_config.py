# projects_config.py
"""Configs for various test projects."""

from concept_engine.ingest_config import IngestConfig, AdapterConfig, PipelineConfig
from concept_engine.ingest_config import (
    TwentyNewsgroupsAdapterConfig, 
    BlueskyAdapterConfig,
    BlueskyIHAdapterConfig,
    RedditAdapterConfig
)
from concept_engine.config import TimeFramesConfig, TempSegPolicy
from concept_engine.config import settings
from datetime import date, datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

today = date.today()

# ### Ingest configuration for Twenty Newsgroups ###
# twenty_newgroups_ingest_config = IngestConfig[TwentyNewsgroupsAdapterConfig](
#     adapter = AdapterConfig[TwentyNewsgroupsAdapterConfig](
#         source = "twenty_newsgroups",
#         config = TwentyNewsgroupsAdapterConfig(
#             filepath = settings.data_paths.input_data / "20_newsgroups" / "20_newsgroups_15000.jsonl", 
#             max_docs = 15000,
#             max_doc_chars = 2000,    # Set to 500 if using all-MiniLM-Lx-v2 embedder
#             min_doc_words = 10       # Minimum number of words a document must contain to be included
#         )
#     ),
#     pipeline=PipelineConfig(
#         components = ["language_translator", "text_embedder", "emotion_detector"], # "entity_extractor"], # Uncomment to run NER
#         configs = [
#             {"assume_english": True},
#             {"batch_size": 128},
#             {"batch_size": 128},
#             # {"entity_types": ["Person", "Organization", "Place", "Event", "Artifact"]}                  # Uncomment to run NER
#         ]
#     )
# )
# twenty_newgroups_frames_config = TimeFramesConfig(
#     policy=TempSegPolicy.NONE,       # TempSegPolicy.NONE, TempSegPolicy.FIXED
#     is_dynamic = False,              # Whether or not the project supports streaming (TBD)
#     frames_start = today,            # Reset to earliest dataset date if TempSegPolicy.NONE
#     frame_duration_days = 7,         # Duration of a Frame time window, in days
#     frame_overlap = 0.25,            # Percent, gets rounded to days, max 0.5
#     num_active_frames = 3,           # Num mutable (unsealed) Frames 
#     embedding_dim = 10,              # Length of the reduced-dimensionality embeddings
#     max_documents = 50000            # Max docs per Frame
# )

# ### Ingest configuration for Reddit ###
# reddit_ingest_config = IngestConfig[RedditAdapterConfig](
#     adapter = AdapterConfig[RedditAdapterConfig](
#         source = "reddit",
#         config = RedditAdapterConfig(
#             filepath = settings.data_paths.input_data / "reddit_coronavirus", 
#             max_docs = 15000,
#             max_doc_chars = 2000,    # Set to 500 for all-MiniLM-Lx-v2
#             min_doc_words = 10       # Minimum number of words a document must contain to be included
#         )
#     ),
#     pipeline=PipelineConfig(
#         components = ["language_translator", "text_embedder", "emotion_detector", "entity_extractor"],
#         configs = [
#             {"assume_english": True},
#             {"batch_size": 128},
#             {"batch_size": 128},
#             {"entity_types": ["Person", "Organization", "Place", "Event", "Artifact"]}
#         ]
#     )
# )
# reddit_frames_config = TimeFramesConfig(
#     policy=TempSegPolicy.NONE,       # TempSegPolicy.NONE, TempSegPolicy.FIXED
#     is_dynamic = False,              # Whether or not the project supports streaming (TBD)
#     frames_start = today,            # Reset to earliest dataset date if TempSegPolicy.NONE
#     frame_duration_days = 7,         # Duration of a Frame time window, in days
#     frame_overlap = 0.25,            # Percent, gets rounded to days, max 0.5
#     num_active_frames = 3,           # Num mutable (unsealed) Frames 
#     embedding_dim = 10,              # Length of the reduced-dimensionality embeddings
#     max_documents = 50000            # Max docs per Frame
# )

### Ingest configuration for InternationalHarvester Bluesky posts ###
bluesky_ih_ingest_config = IngestConfig[BlueskyIHAdapterConfig](
    adapter = AdapterConfig[BlueskyIHAdapterConfig](
        source = "bluesky_ih",
        config = BlueskyIHAdapterConfig(
            database_url=os.getenv("IH_DATABASE_URL"),  
            filter_name="uaps",
            search_term="",
            start_time= None, #datetime(2025, 4, 1),
            end_time= None,   #datetime(2025, 4, 30),
            max_docs=20000,
            max_doc_chars=1000,
            min_doc_words=10
        )
    ),
    pipeline=PipelineConfig(
        components = ["language_translator", "emotion_detector", "text_embedder"],
        configs = [
            {"assume_english": True},
            {"batch_size": 128},
            {"batch_size": 128}
        ]
    )
)
bluesky_ih_frames_config = TimeFramesConfig(
    policy=TempSegPolicy.NONE,      # TempSegPolicy.NONE, TempSegPolicy.FIXED
    is_dynamic = False,              # Whether or not the project supports streaming (TBD)
    frames_start = '2025-01-15',     # Start date for the first Frame
    frame_duration_days = 7,         # Duration of a Frame time window, in days
    frame_overlap = 0.8,             # Percent overlap between adjacent frames
    num_active_frames = 3,           # Num mutable (unsealed) Frames used by AlignedUMAP
    embedding_dim = 10,              # Length of the reduced-dimensionality embeddings
    max_documents = 100000,          # Max docs per Frame
    stopwords = ['uap', 'ufo', 'uaps', 'ufos']   # strings to filter out of cluster labels, e.g. search terms
)

# ### Ingest configuration for Bluesky Taiwan posts ###
# bluesky_tai_ingest_config = IngestConfig[BlueskyAdapterConfig](
#     adapter = AdapterConfig[BlueskyAdapterConfig](
#         source = "bluesky",
#         config = BlueskyAdapterConfig(
#             filepath = settings.data_paths.input_data / "bluesky_taiwan", 
#             max_docs =10000,
#             max_doc_chars = 2000,          # Set to 500 for all-MiniLM-Lx-v2
#             min_doc_words = 10
#         )
#     ),
#     pipeline=PipelineConfig(
#         components = ["language_translator", "emotion_detector", "text_embedder"],
#         configs = [
#             {"assume_english": False}, # <-- NOTE
#             {"batch_size": 128},
#             {"batch_size": 128}
#         ]
#     )
# )
# bluesky_tai_frames_config = TimeFramesConfig(
#     policy=TempSegPolicy.FIXED,      # TempSegPolicy.NONE, TempSegPolicy.FIXED
#     is_dynamic = False,              # Whether or not the project supports streaming (TBD)
#     frames_start = '2025-01-15',     # Start date for the first Frame
#     frame_duration_days = 7,         # Duration of a Frame time window, in days
#     frame_overlap = 0.8,             # Percent overlap between adjacent frames
#     num_active_frames = 3,           # Num mutable (unsealed) Frames used by AlignedUMAP
#     embedding_dim = 10,              # Length of the reduced-dimensionality embeddings
#     max_documents = 100000,          # Max docs per Frame
#     stopwords = ['taiwan']           # strings to filter out of cluster labels, e.g. search terms
# )

# ### Ingest configuration for Bluesky Ukraine posts ###
# bluesky_ukr_ingest_config = IngestConfig[BlueskyAdapterConfig](
#     adapter = AdapterConfig[BlueskyAdapterConfig](
#         source = "bluesky",
#         config = BlueskyAdapterConfig(
#             filepath = settings.data_paths.input_data / "bluesky_ukraine", 
#             max_docs = 10000,
#             max_doc_chars = 2000,     # Set to 500 for all-MiniLM-Lx-v2
#             min_doc_words = 10
#         )
#     ),
#     pipeline=PipelineConfig(
#         components = ["language_translator", "emotion_detector", "text_embedder"],
#         configs = [
#             {"assume_english": True}, # Set to True for testing; content is actually multilingual
#             {"batch_size": 128},
#             {"batch_size": 128},
#             # {"entity_types": ["Person", "Organization", "Place", "Event", "Artifact"]}
#         ]
#     )
# )
# bluesky_ukr_frames_config = TimeFramesConfig(
#     policy=TempSegPolicy.FIXED,      # TempSegPolicy.NONE, TempSegPolicy.FIXED
#     is_dynamic = False,              # Whether or not the project supports streaming (TBD)
#     frames_start = '2025-01-15',     # Start date for the first Frame
#     frame_duration_days = 2,         # Duration of a Frame time window, in days
#     frame_overlap = 0.5,             # Percent, gets rounded to days, max 0.5
#     num_active_frames = 2,           # Num mutable (unsealed) Frames used by AlignedUMAP
#     embedding_dim = 10,              # Length of the reduced-dimensionality embeddings
#     max_documents = 100000,          # Max docs per Frame
#     stopwords = ['ukraine']          # strings to filter out of cluster labels, e.g. search terms
# )




