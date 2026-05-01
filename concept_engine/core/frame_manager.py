
from concept_engine.core.frame import Frame
from concept_engine.core.downproject import StaticUMAP, TimeSeriesUMAP
from concept_engine.core.frame_visitors import (
    ClusteringVisitor, 
    CentroidsVisitor, 
    NoiseAssignmentVisitor, 
    RepresentationVisitor,
    # SpatializationVisitor,
    ClientDataVisitor
)
from concept_engine.models.metadata import ProjectMetadata
from concept_engine.models.document import Document
from concept_engine.config import TimeFramesConfig, TempSegPolicy
from concept_engine.utils.helpers import generate_id
from sklearn.preprocessing import Normalizer
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tqdm import tqdm
import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from collections import defaultdict

import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')

logger = logging.getLogger(__name__)

class FrameManager:
    """
    Manages the collection of all Frames for a Project.
    """
    def __init__(self, frames_config: TimeFramesConfig, project_dir: Path, project_logger: logging.Logger = None):

        """
        Initializes FrameManager with Frame configuration, project directory, and logger.

        Args:
            frames_config: TimeFramesConfig object containing a temporal segmentation specification
            project_dir: Path object representing base directory for project storage
            project_logger: Logger instance for the parent project

        """
        self.project_dir = project_dir
        self.data_dir = self.project_dir / 'data'
        self.frames_dir = project_dir / 'frames'
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = project_logger
        self.policy = frames_config.policy                            # Temporal segmentation policy: NONE, FIXED, or AUTO (adaptive)
        self.is_dynamic = frames_config.is_dynamic                    # Whether or not the project dynamically updates with new data
        self.frames_start = frames_config.frames_start                # The start date of the first Frame
        self.frame_duration = frames_config.frame_duration            # The temporal duration of each Frame (timedelta)
        self.frame_overlap = frames_config.frame_overlap              # The percent of temporal overlap between Frames, max 0.5
        self.num_active_frames = frames_config.num_active_frames      # The number of "open" Frames that can still receive data
        self.embedding_dim = frames_config.embedding_dim              # Length of the reduced-dimensionality embeddings
        self.min_documents = frames_config.min_documents              # Minimum number of documents permitted per Frame
        self.max_documents = frames_config.max_documents              # Maximum number of documents permitted per Frame
        self.stopwords = frames_config.stopwords                      # Terms to filter out of cluster labels, e.g. search terms used to gen a dataset
        self.frames: Dict[str, Frame] = {}                            # List of all Frames in the project (dicts keyed by frame_id)
        self.active_frames: Dict[str, Frame] = {}                     # List of the currently active Frames

        # Convert frames start date to datetime with UTC timezone
        if isinstance(frames_config.frames_start, datetime):
            self.frames_start = frames_config.frames_start.replace(tzinfo=timezone.utc)
        else:  # if it's a date object
            self.frames_start = datetime.combine(
                frames_config.frames_start, 
                datetime.min.time(), 
                tzinfo=timezone.utc
            )

        # Initialize Frame visitors
        self.clustering_visitor = ClusteringVisitor(
            min_cluster_size=10,
            cluster_selection_method='eom'
        )
        self.centroids_visitor = CentroidsVisitor()
        self.noise_assignment_visitor = NoiseAssignmentVisitor()
        self.representation_visitor = RepresentationVisitor(
            stopwords=self.stopwords
        )
        # self.spatialization_visitor = SpatializationVisitor()
        self.client_data_visitor = ClientDataVisitor()

        self.logger.info(
            f"Initialized FrameManager with policy: {self.policy}, "
            f"  frames_start: {self.frames_start}, frame_duration: {self.frame_duration}, frame_overlap: {self.frame_overlap}, "
            f"  num_active_frames: {self.num_active_frames}, max_documents: {self.max_documents}, "
        )

    def build_frames(self):
        """
        Builds the Frames for the project.
        """
        self.logger.info(f"Building Frames using segmentation policy: {self.policy}")

        # Load processed data file from project data directory & rehydrate docs
        df = self.read_data_df()

        # Debug check embeddings
        self.logger.debug("\nEmbeddings check:")
        self.logger.debug(f"Sample of enhancements column:")
        sample_enhancements = df['enhancements'].head()
        for i, enh in enumerate(sample_enhancements):
            self.logger.debug(f"Row {i}: {enh}")
            if enh and 'embedding' in enh:
                self.logger.debug(f"Embedding shape: {len(enh['embedding'])}")
                # Set id as index for fast lookups
                if df.index.name != 'id':
                    df.set_index('id', drop=False, inplace=True)

        # Find time extents of input docs
        start_time = df['pub_time'].min()
        end_time = df['pub_time'].max()
        self.logger.info(f"Time range of input documents: {start_time} -> {end_time}")

        # Build Frames list according to specified temporal segmentation policy
        if self.policy == TempSegPolicy.NONE:
            # Update frames_start to match the earliest document time
            self.frames_start = start_time

            # Put everything into one Frame (do not segment into discrete time windows)
            frame_id = generate_id("f0", include_timestamp=False, uuid_length=16) 
            frame = Frame(
                id = frame_id,
                data_dir = self.frames_dir / frame_id,
                docs_df = df,
                sequence_num = 0,
                start_time = start_time,
                end_time = end_time,
            )
            self.frames[frame_id] = frame

            # Explicitly mark the frame as sealed since there's only one frame
            self.frames[frame_id].is_sealed = True

            # Create Frame data directory
            frame.data_dir.mkdir(parents=True, exist_ok=True)

            self.logger.info(f"Built 1 Frame:")
            framelist= list(self.frames.values())
            for i, frame in enumerate(framelist):
                self.logger.info(f"  {frame.sequence_num} [{frame.id}] {frame.start_time} -> {frame.end_time}: {len(frame.docs_df)} docs")

        elif self.policy == TempSegPolicy.FIXED:
            # First, create a Frame for each interval in the time range of the input documents
            current_start_time = self.frames_start

            # Use total_seconds to preserve fractional days
            frame_duration_seconds = self.frame_duration.total_seconds()
            overlap_seconds = frame_duration_seconds * self.frame_overlap
            step_size_seconds = frame_duration_seconds - overlap_seconds
            step_size = timedelta(seconds=step_size_seconds)
            
            self.logger.debug(f"Frame duration: {self.frame_duration}")
            self.logger.debug(f"Overlap fraction: {self.frame_overlap}")
            self.logger.debug(f"Step size: {step_size}")
            
            # Create empty Frames until we reach the end of the time range of the input documents
            sequence_ctr = 0
            while current_start_time <= end_time:
                # Calculate exact frame end time without rounding to days
                frame_end_time = current_start_time + self.frame_duration
                
                # Create a new Frame
                prefix = f"f{sequence_ctr}"
                frame_id = generate_id(prefix, include_timestamp=False, uuid_length=16)
                frame = Frame(
                    id = frame_id,
                    data_dir = self.frames_dir / frame_id,
                    docs_df = pd.DataFrame(),  # Initialize with an empty df
                    sequence_num = sequence_ctr,
                    start_time = current_start_time,
                    end_time = frame_end_time
                )
                self.frames[frame_id] = frame

                # Create Frame data directory
                frame.data_dir.mkdir(parents=True, exist_ok=True)

                # Move forward by exactly step_size
                current_start_time += step_size
                sequence_ctr += 1

            # Iterate through the input docs df and assign docs to Frames
            for frame in self.frames.values():
                # Debug log before assignment
                self.logger.info(f"Assigning docs to frame {frame.id}:")
                self.logger.info(f"  Frame time window: {frame.start_time} -> {frame.end_time}")

                # Use boolean masking to collect the documents that fall within the frame's time range
                # For end_time, use < rather than <= to avoid double-counting docs at exact boundaries
                mask = (df['pub_time'] >= frame.start_time) & (df['pub_time'] < frame.end_time)
                matching_rows = df[mask]

                # Debug logging
                self.logger.info(f"  Number of docs in mask: {mask.sum()}")
                self.logger.info(f"  Number of matching rows: {len(matching_rows)}")
                
                # Add them to the Frame's df
                frame.add_rows(matching_rows)

            # Remove any frames that have less than the minimum nunber of documents
            self._clean_small_frames(self.min_documents)

            self.logger.info(f"Built {len(self.frames)} Frames with overlap of {self.frame_overlap*100:.1f} percent:")
            framelist = list(self.frames.values())
            for i, frame in enumerate(framelist):
                self.logger.info(f"  {frame.sequence_num} [{frame.id}] {frame.start_time} -> {frame.end_time}: {len(frame.docs_df)} docs")

        elif self.policy == TempSegPolicy.AUTO:
            self.logger.warning(f"TempSegPolicy.AUTO is not yet implemented")
        else:
            raise ValueError(f"Unknown temporal segmentation policy: {self.policy}")

        # Down-project document embeddings by Frame
        self.downproject_embeddings(embedding_dim = self.embedding_dim) 

        # Check for sealed frames and build their topic models, if not yet built
        for frame in self.frames.values():
            if frame.is_sealed and not frame.is_built:
                # Build a topic model using the Visitor pattern
                frame.accept(self.clustering_visitor)                     # Cluster mid-level embeddings & create Topic objects
                frame.accept(self.centroids_visitor)                      # Find mid- and low-level cluster centroids
                frame.accept(self.noise_assignment_visitor)               # Assign noise documents to their nearest Topic
                frame.accept(self.representation_visitor)                 # Generate Topic representations (decriptive labels) minus opt stopwords
                # frame.accept(self.spatialization_visitor)               # Spatialize Frame contents for visualization
                frame.accept(self.client_data_visitor)                    # Generate Client input files
                frame.is_built = True

        # Save Frames to disk
        self.save_frames()
        self.logger.info("Finished building and saving Frames")

    def downproject_embeddings(self, embedding_dim: int=10) -> None:
        """Downprojects the embeddings of all Documents in each Frame."""
        
        self.logger.info(f"Downprojecting embeddings for {len(self.frames)} frames...")

        # Get all frames in order of sequence_num
        frames_list = sorted(self.frames.values(), key=lambda f: f.sequence_num)
        
        # Choose appropriate UMAP processor based on policy and number of frames
        if self.policy == TempSegPolicy.NONE or len(self.frames) == 1:
            # Static case - use regular UMAP
            processor = StaticUMAP(
                random_state = 42,
                n_neighbors = 10,
                n_components = embedding_dim,
                min_frame_size = self.min_documents,
                use_gpu = True
            )
        else:
            # Time series case - use Procrustes-aligned UMAP
            processor = TimeSeriesUMAP(
                random_state = 42,                   # Random seed for reproducibility
                n_neighbors = 10,                    # Number of neighbors for UMAP
                n_components = embedding_dim,        # Mid-dimensional embedding length to output
                min_frame_size = self.min_documents, # Minimum document count required per frame
                use_orthogonal = True,               # Use orthogonal Procrustes (no scaling) if True
                use_approximate_matches = True,     # Use cosine similarity to match similar docs when no exact overlap exists
                similarity_threshold = 0.95          # Minimum cosine similarity for approximate matching to count
                # frame_buffer_size = self.num_active_frames, TODO: OBE; remove, only needed for AlignedUMAP
            )

        # Process all frames; no need to manually update them since the frames objects are modified in-place
        processor.process_frames(frames_list)
        
        # Log results
        for frame_id, frame in self.frames.items():
            if frame.embeddings_mid_dim is None:
                self.logger.warning(f"Frame {frame_id}: No mid-dim embeddings generated")
            else:
                self.logger.info(f"Frame {frame_id}: Generated {len(frame.embeddings_mid_dim)} mid-dim embeddings")

    def _clean_small_frames(self, min_documents):
        """
        Remove frames that are too small from the frames collection.
        
        Rules:
        1. Remove all consecutive small frames at the start and end
        2. If there are intermediate small frames, raise an error
        3. Shift remaining valid frames to maintain sequential order
        """
        if not self.frames:
            return
        
        # Sort frames by sequence_num
        frames_by_seq = sorted(self.frames.items(), key=lambda x: x[1].sequence_num)
        frame_ids = [frame_id for frame_id, _ in frames_by_seq]
        
        # Check sizes and find small frames
        small_frames = []
        for frame_id, frame in frames_by_seq:
            if len(frame.docs_df) < min_documents:
                small_frames.append(frame_id)
        
        if not small_frames:
            self.logger.debug("No small frames to remove")
            return
        
        # Find consecutive small frames at the start
        start_small_frames = []
        for frame_id in frame_ids:
            if frame_id in small_frames:
                start_small_frames.append(frame_id)
            else:
                break
        
        # Find consecutive small frames at the end
        end_small_frames = []
        for frame_id in reversed(frame_ids):
            if frame_id in small_frames and frame_id not in start_small_frames:
                end_small_frames.append(frame_id)
            else:
                break
        end_small_frames.reverse()  # Restore original order
        
        # Check for intermediate small frames
        intermediate_small_frames = [
            frame_id for frame_id in small_frames 
            if frame_id not in start_small_frames and frame_id not in end_small_frames
        ]
        
        if intermediate_small_frames:
            intermediate_info = ", ".join([
                f"{self.frames[fid].sequence_num}[{fid}]({len(self.frames[fid].docs_df)} docs)" 
                for fid in intermediate_small_frames
            ])
            raise ValueError(
                f"Found intermediate small frames: {intermediate_info}. "
                f"This would break the continuity of frames."
            )
        
        # Remove small frames at start and end
        frames_to_remove = start_small_frames + end_small_frames
        for frame_id in frames_to_remove:
            frame = self.frames[frame_id]
            self.logger.warning(
                f"Removing small frame {frame.sequence_num}[{frame_id}] with only {len(frame.docs_df)} docs "
                f"(minimum required: {min_documents})"
            )
            # Delete frame directory if it exists
            if frame.data_dir.exists():
                import shutil
                try:
                    shutil.rmtree(frame.data_dir)
                    self.logger.debug(f"Deleted frame directory: {frame.data_dir}")
                except Exception as e:
                    self.logger.error(f"Failed to delete frame directory {frame.data_dir}: {e}")
            
            # Remove from frames dict
            del self.frames[frame_id]
        
        if not self.frames:
            self.logger.warning("All frames were removed because they were too small")
            return
        
        # Renumber remaining frames if we removed frames from the start
        if start_small_frames:
            # Get remaining frames in sequence order
            remaining_frames = sorted(self.frames.values(), key=lambda f: f.sequence_num)
            start_seq = remaining_frames[0].sequence_num
            
            # Renumber if needed
            if start_seq > 0:
                self.logger.info(f"Renumbering remaining {len(remaining_frames)} frames")
                for i, frame in enumerate(remaining_frames):
                    old_seq = frame.sequence_num
                    frame._sequence_num = i  # Update the sequence number
                    self.logger.debug(f"Renumbered frame {frame.id} from sequence {old_seq} to {i}")

    def save_frames(self) -> None:
        """
        Save all frames to disk, each in its own directory under frames/.
        Directory structure will be:
        frames/
            frame_id/
                docs.parquet
                topics.parquet
                f_data.parquet
                f_meta.json
            ...
        """
        for frame in self.frames.values():
            # frame_dir = self.frames_dir / frame.id
            frame.save(frame.data_dir)
            self.logger.debug(f"Saved frame {frame.id} to {frame.data_dir}")

    def load_frames(self) -> None:
        """Load all frames from disk."""
        # Clear existing frames
        self.frames = {}
        
        # Load each frame from its directory
        for frame_dir in self.frames_dir.glob('*'):
            if frame_dir.is_dir():  # ensure we only process directories
                frame_id = frame_dir.name
                frame = Frame.load(frame_dir, frame_id)
                self.frames[frame_id] = frame
                self.logger.debug(f"Loaded frame {frame_id} from {frame_dir}")

    def get_frames(self) -> Dict[str, Frame]:
        return self.frames
    
    def get_frame(self, frame_id):
        return self.frames[frame_id]
    
    def read_data_df(self) -> pd.DataFrame:
        """
        Read all parquet files from the project's data directory and combine into a single DataFrame.
        
        Args:
            None
            
        Returns:
            DataFrame containing the combined contents of all parquet files
            
        Raises:
            FileNotFoundError: If no parquet files are found in the data directory
        """
        parquet_files = list(self.data_dir.glob("*.parquet"))
        
        if not parquet_files:
            msg = f"No parquet files found in {self.data_dir}"
            self.logger.error(msg)
            raise FileNotFoundError(msg)

        try:
            # Read and concatenate all parquet files
            df = pd.concat([pd.read_parquet(f) for f in parquet_files])
            self.logger.info(f"Successfully read {len(parquet_files)} parquet files from {self.data_dir}")
            return df
        except Exception as e:
            self.logger.error(f"Failed to read parquet files: {str(e)}")
            raise
