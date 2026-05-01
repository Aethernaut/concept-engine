# concept_engine/core/downproject.py

from typing import List, Dict, Tuple, Any
import numpy as np
from umap import UMAP
from sklearn.preprocessing import StandardScaler, normalize, Normalizer
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics.pairwise import cosine_similarity
from concept_engine.core.frame import Frame
from tqdm import tqdm
import logging
import gc

# Import the RAPIDS client rather than direct RAPIDS imports
from concept_engine.core.rapids_client import run_umap

logger = logging.getLogger(__name__)

class TimeSeriesUMAP:
    """
    GPU-accelerated UMAP processor for time series of document embeddings with Procrustes alignment.

    This class reduces high-dimensional embeddings to lower-dimensional spaces (e.g. for visualization or clustering),
    while maintaining temporal consistency across a sequence of frames. It supports:

    - Mid-dimensional projection for clustering (e.g. 10D with cosine metric)
    - Low-dimensional projection for layout (e.g. 2D with Euclidean metric)
    - Alignment of projections using either exact document ID matches or approximate nearest-neighbor matching
    - Optional orthogonal Procrustes (rotation + translation only) or full Procrustes (including scaling)

    Args:
        random_state: Random seed for reproducibility
        n_neighbors: Number of neighbors for UMAP
        n_components: Number of mid-dimensional components
        min_frame_size: Minimum document count required per frame
        use_orthogonal: Use orthogonal Procrustes (no scaling) if True
        use_approximate_matches: Use cosine similarity to match similar docs when no exact overlap exists
        similarity_threshold: Minimum cosine similarity for approximate matching to count
        use_gpu: Whether to use GPU acceleration via RAPIDS subprocess
    """
  
    def __init__(
        self,
        random_state: int = 42,
        n_neighbors: int = 10,
        n_components: int = 10,
        min_frame_size: int = 5,
        use_orthogonal: bool = True,
        use_approximate_matches: bool = False,
        similarity_threshold: float = 0.95,
        use_gpu: bool = True
    ):
        # Set hyperparameters and alignment strategy
        self.random_state = random_state
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_frame_size = min_frame_size
        self.use_orthogonal = use_orthogonal
        self.use_approximate_matches = use_approximate_matches
        self.similarity_threshold = similarity_threshold
        self.use_gpu = use_gpu
        self.logger = logger

    def process_frames(self, frames: List[Frame]) -> List[Frame]:
            self.logger.info(f"Processing {len(frames)} frames with {'GPU' if self.use_gpu else 'CPU'} UMAP + Procrustes alignment")

            previous_low_dim = None
            previous_mid_dim = None
            previous_embeddings = None
            previous_ids = None

            for i, frame in enumerate(tqdm(frames, desc="Processing frames")):
                frame_id = getattr(frame, 'id', f'frame_{i}')
                self.logger.info(f"Processing frame {frame_id} ({i+1}/{len(frames)})")
                embeddings, doc_ids = self._extract_embeddings(frame)
                if embeddings is None or len(embeddings) < self.min_frame_size:
                    frame.is_sealed = True
                    continue

                embeddings = self._robust_normalize(embeddings)

                effective_n_neighbors = min(self.n_neighbors, len(embeddings) - 1)

                # UMAP for low-dimensional projection (2D)
                if self.use_gpu:
                    # Use RAPIDS service via subprocess
                    low_dim = run_umap(
                        data=embeddings,
                        n_components=2,
                        n_neighbors=effective_n_neighbors,
                        min_dist=0.1,
                        metric='euclidean',
                        random_state=self.random_state
                    )
                    # Fall back to CPU if GPU failed
                    if low_dim is None:
                        self.logger.warning("GPU UMAP for low-dim failed, falling back to CPU")
                        umap_low = UMAP(
                            n_neighbors=effective_n_neighbors,
                            n_components=2,
                            metric='euclidean',
                            min_dist=0.1,
                            random_state=self.random_state
                        )
                        low_dim = umap_low.fit_transform(embeddings)
                else:
                    # Use CPU UMAP
                    umap_low = UMAP(
                        n_neighbors=effective_n_neighbors,
                        n_components=2,
                        metric='euclidean',
                        min_dist=0.1,
                        random_state=self.random_state
                    )
                    low_dim = umap_low.fit_transform(embeddings)

                # UMAP for mid-dimensional projection (typically 10D)
                if self.use_gpu:
                    # Use RAPIDS service via subprocess
                    mid_dim = run_umap(
                        data=embeddings,
                        n_components=self.n_components,
                        n_neighbors=effective_n_neighbors,
                        metric='cosine',
                        random_state=self.random_state
                    )
                    # Fall back to CPU if GPU failed
                    if mid_dim is None:
                        self.logger.warning("GPU UMAP for mid-dim failed, falling back to CPU")
                        umap_mid = UMAP(
                            n_neighbors=effective_n_neighbors,
                            n_components=self.n_components,
                            metric='cosine',
                            random_state=self.random_state
                        )
                        mid_dim = umap_mid.fit_transform(embeddings)
                else:
                    # Use CPU UMAP
                    umap_mid = UMAP(
                        n_neighbors=effective_n_neighbors,
                        n_components=self.n_components,
                        metric='cosine',
                        random_state=self.random_state
                    )
                    mid_dim = umap_mid.fit_transform(embeddings)

                # Align current frame to previous frame if available
                if previous_low_dim is not None:
                    # Track overlap count for logging
                    overlap_ids = set(previous_ids) & set(doc_ids)
                    num_overlap = len(overlap_ids)
                    num_non_overlap = len(doc_ids) - num_overlap
                    self.logger.info(f"Frame {frame_id}: {num_overlap} overlapping, {num_non_overlap} non-overlapping documents")
                    aligned_low_dim = self._procrustes_align(previous_ids, previous_low_dim, doc_ids, low_dim, previous_embeddings, embeddings)
                    aligned_mid_dim = self._procrustes_align(previous_ids, previous_mid_dim, doc_ids, mid_dim, previous_embeddings, embeddings)
                else:
                    aligned_low_dim = low_dim
                    aligned_mid_dim = mid_dim

                # Normalize mid-dimensional vectors before clustering; do NOT normalize low_dim used for visualization
                normalizer = Normalizer(norm='l2')
                normalized_mid_dim = normalizer.fit_transform(aligned_mid_dim)

                # Log embeddings information before creating dictionaries
                self.logger.debug(f"Frame {frame_id}: Embeddings processing completed")
                self.logger.debug(f"  Original embeddings shape: {aligned_mid_dim.shape}")
                self.logger.debug(f"  Normalized embeddings shape: {normalized_mid_dim.shape}")
                self.logger.debug(f"  Embeddings dtype: {normalized_mid_dim.dtype}")
                
                # Validate normalized embeddings
                if np.any(np.isnan(normalized_mid_dim)):
                    nan_count = np.sum(np.isnan(normalized_mid_dim))
                    self.logger.error(f"Frame {frame_id}: Normalized embeddings contain {nan_count} NaN values")
                    continue
                    
                if np.any(np.isinf(normalized_mid_dim)):
                    inf_count = np.sum(np.isinf(normalized_mid_dim))
                    self.logger.error(f"Frame {frame_id}: Normalized embeddings contain {inf_count} infinite values")
                    continue
                    
                self.logger.info(f"Frame {frame_id}: Embeddings validation passed")

                # Store results in the frame
                frame.embeddings_mid_dim = {doc_id: emb for doc_id, emb in zip(doc_ids, normalized_mid_dim)}
                frame.embeddings_low_dim = {doc_id: emb for doc_id, emb in zip(doc_ids, aligned_low_dim)}
                frame.is_sealed = True

                # Update state for next frame
                previous_low_dim = aligned_low_dim
                previous_mid_dim = aligned_mid_dim
                previous_embeddings = embeddings
                previous_ids = doc_ids

                # Cleanup to manage memory
                del embeddings, low_dim, mid_dim, normalized_mid_dim, aligned_low_dim
                gc.collect()

            return frames

    def _extract_embeddings(self, frame: Frame) -> Tuple[np.ndarray, List[str]]:
        # Extract valid document embeddings and corresponding IDs
        doc_ids = frame.docs_df['id'].tolist()
        raw = frame.docs_df['enhancements'].apply(lambda x: x.get('embedding') if x else None)
        valid = raw.notna()
        if valid.sum() == 0:
            self.logger.warning(f"Frame {frame.id} has no valid embeddings")
            return None, []

        embeddings = np.stack(raw[valid].tolist())
        ids = [doc_ids[i] for i, v in enumerate(valid) if v]
        return embeddings, ids

    def _procrustes_align(self, base_ids, base_points, new_ids, new_points, base_embeddings=None, new_embeddings=None):
        # Create index mappings
        base_idx = {id_: i for i, id_ in enumerate(base_ids)}
        new_idx = {id_: i for i, id_ in enumerate(new_ids)}

        matched_pairs = []

        # Find alignment pairs based on cosine similarity if enabled
        if self.use_approximate_matches and base_embeddings is not None and new_embeddings is not None:
            sim_matrix = cosine_similarity(base_embeddings, new_embeddings)  # Pairwise similarity
            for i, row in enumerate(sim_matrix):
                j = row.argmax()
                if row[j] >= self.similarity_threshold:
                    matched_pairs.append((i, j))
        else:
            # Use exact ID matches between frames
            common = list(set(base_ids) & set(new_ids))
            for doc_id in common:
                matched_pairs.append((base_idx[doc_id], new_idx[doc_id]))

        if len(matched_pairs) < 2:
            self.logger.warning("Insufficient overlap for Procrustes alignment")
            return new_points

        # Extract matched points and center them
        base_mat = np.stack([base_points[i] for i, _ in matched_pairs])
        new_mat = np.stack([new_points[j] for _, j in matched_pairs])

        base_centered = base_mat - base_mat.mean(0)
        new_centered = new_mat - new_mat.mean(0)

        # Apply Procrustes alignment
        if self.use_orthogonal:
            R, _ = orthogonal_procrustes(new_centered, base_centered)
            aligned = (new_points - new_mat.mean(0)) @ R + base_mat.mean(0)  # Align all points
        else:
            from scipy.spatial import procrustes
            _, aligned, _ = procrustes(base_mat, new_mat)  # Includes scaling

        return aligned

    def _robust_normalize(self, vectors: np.ndarray) -> np.ndarray:
        # Standardize, normalize, clip to remove outliers and handle NaNs
        vectors = StandardScaler().fit_transform(vectors)
        vectors = normalize(vectors, norm='l2')
        vectors = np.nan_to_num(vectors)
        return np.clip(vectors, -1e6, 1e6)

class StaticUMAP:
    """
    Performs dimensionality reduction on a single frame using standard UMAP.
    
    This class handles the case where temporal alignment is not needed,
    such as with TempSegPolicy.NONE or when there is only one frame.
    """
    
    def __init__(
        self,
        random_state: int = 42,
        n_neighbors: int = 10,
        n_components: int = 10,
        min_frame_size: int = 5,
        use_gpu: bool = True
    ):
        """
        Initialize the StaticUMAP processor.
        
        Args:
            random_state: Random seed for reproducibility
            n_neighbors: Number of neighbors to consider in UMAP
            n_components: Number of dimensions for the mid-dimensional embeddings
            min_frame_size: Minimum number of documents required to process a frame
            use_gpu: Whether to use GPU acceleration via RAPIDS subprocess
        """
        self.random_state = random_state
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_frame_size = min_frame_size
        self.use_gpu = use_gpu
        self.logger = logger
        
    def process_frames(self, frames: List[Frame]) -> List[Frame]:
        """
        Process all frames independently using standard UMAP.
        
        Args:
            frames: List of Frame objects to process
            
        Returns:
            The same list of frames, now with embeddings added to each frame
        """
        self.logger.info(f"Processing {len(frames)} frames with static {'GPU' if self.use_gpu else 'CPU'} UMAP")
        
        # Process each frame independently
        for frame in tqdm(frames, desc="Processing frames with UMAP"):
            self._process_frame(frame)
            frame.is_sealed = True
            self.logger.debug(f"Sealed frame {frame.id}")
        
        self.logger.info("Completed static UMAP processing")
        return frames
        
    def _process_frame(self, frame: Frame) -> None:
        """
        Process a single frame with UMAP.
        
        Args:
            frame: A Frame object to process
        """
        # Extract document IDs and embeddings
        doc_ids = frame.docs_df['id'].tolist()
        
        # Extract embeddings from the enhancements column
        embeddings_high_dim = frame.docs_df['enhancements'].apply(
            lambda x: x.get('embedding') if x else None
        )
        
        # Log info about the frame
        self.logger.debug(f"Frame {frame.id}:")
        self.logger.debug(f"  Total docs: {len(frame.docs_df)}")
        self.logger.debug(f"  Docs with valid embeddings: {embeddings_high_dim.notna().sum()}")
        
        # Check if we have any valid embeddings
        if embeddings_high_dim.notna().sum() == 0:
            self.logger.warning(f"Frame {frame.id} has no valid embeddings")
            return
            
        # Stack embeddings into a numpy array
        try:
            embeddings = np.stack(embeddings_high_dim[embeddings_high_dim.notna()].tolist())
            valid_doc_ids = [doc_id for i, doc_id in enumerate(doc_ids) if embeddings_high_dim.iloc[i] is not None]
        except Exception as e:
            self.logger.error(f"Error stacking embeddings for frame {frame.id}: {e}")
            return
            
        # Skip if not enough documents
        if len(embeddings) < self.min_frame_size:
            self.logger.warning(f"Frame {frame.id} has only {len(embeddings)} documents with valid embeddings (min required: {self.min_frame_size})")
            return
            
        # Normalize the embeddings
        try:
            embeddings = self._robust_normalize(embeddings)
        except Exception as e:
            self.logger.error(f"Error normalizing embeddings for frame {frame.id}: {e}")
            return
            
        # # Adjust n_neighbors based on data size
        # effective_n_neighbors = min(self.n_neighbors, len(embeddings) - 1)
        # if effective_n_neighbors < 2:
        #     self.logger.warning(f"Frame {frame.id} has too few documents for UMAP")
        #     return
        
        # Reduce dimensions for mid-dimensional embeddings
        try:
            if self.use_gpu:
                # Use RAPIDS service via subprocess
                mid_dim = run_umap(
                    data=embeddings,
                    n_components=self.n_components,
                    # n_neighbors=effective_n_neighbors,
                    n_neighbors=self.n_neighbors,
                    metric='cosine',
                    random_state=self.random_state
                )
                
                # Fall back to CPU if GPU fails
                if mid_dim is None:
                    self.logger.warning("GPU UMAP for mid-dim failed, falling back to CPU")
                    umap_mid_dim = UMAP(
                        random_state=self.random_state,
                        # n_neighbors=effective_n_neighbors,
                        n_neighbors=self.n_neighbors,
                        n_components=self.n_components,
                        metric='cosine',
                        low_memory=True
                    )
                    mid_dim = umap_mid_dim.fit_transform(embeddings)
            else:
                # Use CPU UMAP
                umap_mid_dim = UMAP(
                    random_state=self.random_state,
                    # n_neighbors=effective_n_neighbors,
                    n_neighbors=self.n_neighbors,
                    n_components=self.n_components,
                    metric='cosine',
                    low_memory=True
                )
                mid_dim = umap_mid_dim.fit_transform(embeddings)
        except Exception as e:
            self.logger.error(f"Mid-dim UMAP failed for frame {frame.id}: {e}")
            return
        
        # Reduce dimensions for low-dimensional embeddings (2D)
        try:
            if self.use_gpu:
                # Use RAPIDS service via subprocess
                low_dim = run_umap(
                    data=embeddings,
                    n_components=2,
                    # n_neighbors=min(20, effective_n_neighbors),
                    n_neighbors=self.n_neighbors,
                    metric='euclidean',
                    min_dist=0.1,
                    random_state=self.random_state
                )
                
                # Fall back to CPU if GPU fails
                if low_dim is None:
                    self.logger.warning("GPU UMAP for low-dim failed, falling back to CPU")
                    umap_low_dim = UMAP(
                        random_state=self.random_state,
                        # n_neighbors=min(20, effective_n_neighbors),
                        n_neighbors=self.n_neighbors,
                        n_components=2,
                        metric='euclidean',
                        min_dist=0.1,
                        low_memory=True
                    )
                    low_dim = umap_low_dim.fit_transform(embeddings)
            else:
                # Use CPU UMAP
                umap_low_dim = UMAP(
                    random_state=self.random_state,
                    # n_neighbors=min(20, effective_n_neighbors),
                    n_neighbors=self.n_neighbors,
                    n_components=2,
                    metric='euclidean',
                    min_dist=0.1,
                    low_memory=True
                )
                low_dim = umap_low_dim.fit_transform(embeddings)
        except Exception as e:
            self.logger.error(f"Low-dim UMAP failed for frame {frame.id}: {e}")
            return
            
        # Normalize mid_dim for clustering
        normalizer = Normalizer(norm='l2')
        normalized_mid_dim = normalizer.fit_transform(mid_dim)
        
        # Do NOT normalize low_dim for visualization
        
        # Validate normalized embeddings
        if np.any(np.isnan(normalized_mid_dim)):
            nan_count = np.sum(np.isnan(normalized_mid_dim))
            self.logger.error(f"Frame {frame.id}: Normalized embeddings contain {nan_count} NaN values")
            return
            
        if np.any(np.isinf(normalized_mid_dim)):
            inf_count = np.sum(np.isinf(normalized_mid_dim))
            self.logger.error(f"Frame {frame.id}: Normalized embeddings contain {inf_count} infinite values")
            return
        
        # Create embedding dictionaries
        mid_dim_dict = {doc_id: emb for doc_id, emb in zip(valid_doc_ids, normalized_mid_dim)}
        low_dim_dict = {doc_id: emb for doc_id, emb in zip(valid_doc_ids, low_dim)}
        
        # Update frame with embeddings
        frame.embeddings_mid_dim = mid_dim_dict
        frame.embeddings_low_dim = low_dim_dict

        # For memory management, explicitly delete large intermediate objects
        del embeddings, mid_dim, low_dim, normalized_mid_dim
        gc.collect()
        
    def _robust_normalize(self, vectors: np.ndarray) -> np.ndarray:
        """
        Apply robust normalization to embedding vectors.
        
        Args:
            vectors: Array of shape (n_samples, n_features) containing embeddings
            
        Returns:
            Normalized vectors of the same shape
        """
        # First standardize
        vectors = StandardScaler().fit_transform(vectors)
        
        # Then normalize to unit length
        vectors = normalize(vectors, norm='l2')
        
        # Handle any problematic values
        vectors = np.nan_to_num(vectors)
        
        # Clip extreme values
        vectors = np.clip(vectors, -1e6, 1e6)
        
        return vectors
