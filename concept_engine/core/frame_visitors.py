# concept_engine/core/frame_visitors.py
from abc import ABC, abstractmethod
from concept_engine.core.interfaces import FrameVisitor, FrameInterface
from concept_engine.models.topic import Topic
from concept_engine.utils.helpers import generate_id, sanitize_name
from concept_engine.config import LLM_ROOT, NUM_TOPIC_LABEL_TERMS
from pathlib import Path
from typing import Dict, List, Tuple
import logging, os
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.cluster import BaseCluster
from sentence_transformers import SentenceTransformer
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import numpy as np

# Import RAPIDS client for GPU-accelerated clustering
from concept_engine.core.rapids_client import run_hdbscan

logger = logging.getLogger(__name__)

class FrameVisitor(ABC):
    @abstractmethod
    def visit_frame(self, frame: FrameInterface) -> None:
        pass

class ClusteringVisitor(FrameVisitor):
    """
    FrameVisitor for clustering a Frame's mid-level document embeddings. Generates corresponding
    Topic objects for each identified cluster.
    """
    def __init__(self, 
                min_cluster_size: int = 10,              # TODO: Make adaptive or configurable
                cluster_selection_method: str = 'eom',
                use_gpu: bool = True):

        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        if cluster_selection_method not in ['eom', 'leaf']:
            raise ValueError(f"Invalid cluster_selection_method: {cluster_selection_method}")

        # Consider using DBCV to determine optimal min cluster size:
        # min_cluster_size = dbcv_results['min_cluster_size']
        self.min_cluster_size = min_cluster_size
        self.cluster_selection_method = cluster_selection_method
        self.use_gpu = use_gpu

    def visit_frame(self, frame: FrameInterface) -> None:
        """Clusters the Frame's mid-level document embeddings."""
        # logger.info(f"Clustering document embeddings for Frame {frame.id}...")

        # # Grab the mid-level embeddings from the Frame
        # embeddings_dict_mid_dim = frame.embeddings_mid_dim

        # # Validate input
        # if not embeddings_dict_mid_dim:
        #     raise ValueError("Embeddings dictionary is empty")

        logger.info(f"Clustering document embeddings for Frame {frame.id}...")

        # Grab the mid-level embeddings from the Frame
        embeddings_dict_mid_dim = frame.embeddings_mid_dim
        embeddings_dict_low_dim = frame.embeddings_low_dim

        # Validate that we have matching keys
        mid_keys = set(embeddings_dict_mid_dim.keys())
        low_keys = set(embeddings_dict_low_dim.keys())
        
        if mid_keys != low_keys:
            logger.error(f"Mismatch between mid_dim and low_dim embeddings!")
            logger.error(f"Mid-dim only: {mid_keys - low_keys}")
            logger.error(f"Low-dim only: {low_keys - mid_keys}")
            logger.error(f"Mid-dim count: {len(mid_keys)}, Low-dim count: {len(low_keys)}")
            
            # Use intersection to ensure consistency
            common_keys = mid_keys & low_keys
            logger.warning(f"Using intersection of {len(common_keys)} documents")
            
            # Filter embeddings to only include common documents
            embeddings_dict_mid_dim = {k: v for k, v in embeddings_dict_mid_dim.items() if k in common_keys}
            frame.embeddings_mid_dim = embeddings_dict_mid_dim
            frame.embeddings_low_dim = {k: v for k, v in embeddings_dict_low_dim.items() if k in common_keys}

        # Create ordered lists of doc_ids and embeddings that maintain correspondence
        doc_ids = list(embeddings_dict_mid_dim.keys())
        embeddings = np.array([embeddings_dict_mid_dim[doc_id] for doc_id in doc_ids])

        # Compute clusters
        cluster_results = self._compute_clusters(embeddings)
        
        # Handle the case where clustering failed
        if cluster_results is None:
            logger.error(f"Clustering failed for Frame {frame.id}")
            frame.topics = []
            return
            
        # Extract cluster labels
        cluster_labels = cluster_results['labels']

        # Create a direct mapping of doc_id to cluster label
        doc_to_cluster = dict(zip(doc_ids, cluster_labels))

        # Get unique cluster labels (excluding noise) and sort them
        unique_clusters = sorted(label for label in set(cluster_labels) if label != -1)
        
        # Form dict of clusters w/ corresponding doc_ids, maintaining original cluster IDs
        clusters_dict = {
            label: [doc_id for doc_id, cluster_label in doc_to_cluster.items() 
                if cluster_label == label]
            for label in unique_clusters
        }

        # Log the results
        n_clusters = len(unique_clusters)
        n_noise = sum(1 for label in cluster_labels if label == -1)
        logger.info(f"  Found {n_clusters} clusters")
        logger.info(f"  Found {n_noise} noise documents ({n_noise/len(cluster_labels)*100:.1f}%)")

        # Add validation logging
        for label, docs in clusters_dict.items():
            logger.debug(f"Cluster {label}: {len(docs)} documents")

        cluster_metrics = self._compute_cluster_metrics(embeddings, cluster_labels)
        frame.cluster_metrics = cluster_metrics

        # Handle case where all points are noise
        if not clusters_dict:
            logger.warning(f"No clusters found in Frame {frame.id} (all points classified as noise)")
            frame.topics = []
            return
        
        # Now form Topic objects and assign them to the Frame
        # Important: Use the original cluster labels from HDBSCAN
        topics = []
        for cluster_label in unique_clusters:  # Use sorted cluster labels
            topic = Topic(
                id = generate_id("t", include_timestamp=False, uuid_length=16),
                cluster_id = cluster_label,  # Keep original HDBSCAN cluster label
                valid_doc_ids = clusters_dict[cluster_label],
                noise_doc_ids = None,
                label = None,
                representation = None,
                centroid_mid_dim = None,
                centroid_low_dim = None,
            )
            topics.append(topic)

        # Update frame's state
        frame.topics = topics

        logger.info(f"  Finished building {len(topics)} Topics")

    def _compute_clusters(self, embeddings):
        """Perform HDBSCAN clustering of the embeddings using RAPIDS service."""
        import hdbscan  # Import CPU fallback

        try:
            # Validate embeddings
            if not isinstance(embeddings, np.ndarray):
                logger.error("Clustering: Embeddings is not a numpy array")
                return None
                
            if embeddings.size == 0:
                logger.error("Clustering: Embeddings array is empty")
                return None
                
            # Check for NaN or infinite values
            if np.any(np.isnan(embeddings)):
                nan_count = np.sum(np.isnan(embeddings))
                logger.error(f"Clustering: Embeddings contains {nan_count} NaN values")
                return None
                
            if np.any(np.isinf(embeddings)):
                inf_count = np.sum(np.isinf(embeddings))
                logger.error(f"Clustering: Embeddings contains {inf_count} infinite values")
                return None
            
            # First try GPU clustering via RAPIDS service
            if self.use_gpu:
                logger.info("Using GPU-accelerated HDBSCAN via RAPIDS service")
                
                # Run HDBSCAN via the RAPIDS service
                result = run_hdbscan(
                    data=embeddings,
                    min_cluster_size=self.min_cluster_size,
                    metric='euclidean',  # Normalized embeddings, so euclidean ~ cosine
                    cluster_selection_method=self.cluster_selection_method,
                )
                
                # If GPU clustering succeeded, return the result
                if result is not None:
                    logger.info("GPU HDBSCAN completed successfully")
                    return result

                # If GPU clustering failed, log and fall back to CPU
                logger.warning("GPU HDBSCAN via RAPIDS service failed, falling back to CPU")
            
            # Fall back to CPU implementation
            logger.info("Using CPU implementation of HDBSCAN")
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=self.min_cluster_size, 
                metric='euclidean',  # Normalized embeddings, so euclidean ~ cosine  
                cluster_selection_method=self.cluster_selection_method,
                prediction_data=True
            )
            
            # Fit the model and extract labels
            clusterer.fit(embeddings)
            
            # Return results in the same format as the RAPIDS service
            return {
                'labels': clusterer.labels_,
                'probabilities': getattr(clusterer, 'probabilities_', None),
                'outlier_scores': getattr(clusterer, 'outlier_scores_', None),
                'exemplars': getattr(clusterer, 'exemplars_', None),
            }
            
        except Exception as e:
            logger.error(f"Error in clustering: {str(e)}")
            import traceback
            logger.error(f"Clustering traceback: {traceback.format_exc()}")
            return None

    def _compute_cluster_metrics(self, embeddings, labels):
        """Compute metrics for cluster quality."""
        from sklearn import metrics
        
        try:
            if len(set(labels)) <= 1:
                logger.warning("Cannot compute cluster metrics with 1 or fewer clusters")
                return {}
                
            # Filter out noise points for metric computation
            valid_mask = labels != -1
            if not valid_mask.any():
                logger.warning("Cannot compute cluster metrics with only noise points")
                return {}
                
            valid_embeddings = embeddings[valid_mask]
            valid_labels = labels[valid_mask]
                
            return {
                'silhouette_score': metrics.silhouette_score(valid_embeddings, valid_labels),
                'calinski_harabasz_score': metrics.calinski_harabasz_score(valid_embeddings, valid_labels),
                'davies_bouldin_score': metrics.davies_bouldin_score(valid_embeddings, valid_labels)
            }
        except Exception as e:
            logger.error(f"Failed to compute cluster metrics: {str(e)}")
            return {}

class CentroidsVisitor(FrameVisitor):
    def visit_frame(self, frame: FrameInterface) -> None:
        """ Calculates and set centroids for each topic cluster. Note does not take into account noise docs."""
        for topic in frame.topics:
            # Verify we have valid doc_ids
            valid_ids = [doc_id for doc_id in topic.valid_doc_ids if doc_id in frame.embeddings_mid_dim and doc_id in frame.embeddings_low_dim]
            
            if not valid_ids:
                logger.warning(f"No valid documents found for topic {topic.cluster_id}")
                continue

            # Calculate mid_dim centroid
            mid_dim_embeddings = np.array([frame.embeddings_mid_dim[doc_id] for doc_id in valid_ids])
            topic.centroid_mid_dim = np.mean(mid_dim_embeddings, axis=0).tolist()

            # Calculate low_dim centroid using same doc_ids in same order
            low_dim_embeddings = np.array([frame.embeddings_low_dim[doc_id] for doc_id in valid_ids])
            topic.centroid_low_dim = np.mean(low_dim_embeddings, axis=0).tolist()

            # Add some validation
            assert len(topic.centroid_low_dim) == 2, f"Low dim centroid should be 2D, got {len(topic.centroid_low_dim)}D"
            logger.debug(f"Topic {topic.cluster_id}: Centroid calculated from {len(valid_ids)} docs")

class NoiseAssignmentVisitor(FrameVisitor):
    def visit_frame(self, frame: FrameInterface) -> None:
        """Assigns noise documents to their nearest topic based on centroid distance."""
        logger.info(f"Assigning noise documents to nearest topics for Frame {frame.id}...")

        # Validate frame state
        if not frame.topics:
            logger.warning(f"No topics found in Frame {frame.id}")
            return
        if frame.embeddings_mid_dim is None:
            raise ValueError(f"Frame {frame.id} has no mid-dimensional embeddings")

        # Get all doc_ids that are in embeddings but not in any topic
        valid_topic_doc_ids = set()
        for topic in frame.topics:
            valid_topic_doc_ids.update(topic.valid_doc_ids)
        noise_doc_ids = set(frame.embeddings_mid_dim.keys()) - valid_topic_doc_ids
        
        if not noise_doc_ids:
            logger.info("No noise documents found to assign")
            return

        # Get topic centroids
        topic_centroids = [np.array(topic.centroid_mid_dim) for topic in frame.topics]

        # Assign each noise point to nearest topic
        assignments: Dict[int, List[str]] = {i: [] for i in range(len(frame.topics))}

        for doc_id in noise_doc_ids:
            try:
                # Get document embedding
                doc_embedding = np.array(frame.embeddings_mid_dim[doc_id])
                
                # Calculate distances to all centroids
                distances = [np.linalg.norm(doc_embedding - centroid) for centroid in topic_centroids]
                
                # Assign to nearest topic
                nearest_topic_idx = np.argmin(distances)
                assignments[nearest_topic_idx].append(doc_id)
                
            except Exception as e:
                logger.error(f"Error assigning noise document {doc_id}: {e}")
                continue

        # Update topics with their assigned noise documents
        for topic_idx, noise_docs in assignments.items():
            frame.topics[topic_idx].noise_doc_ids = noise_docs
            logger.debug(f"Assigned {len(noise_docs)} noise documents to topic {topic_idx}")

    def _calculate_distance(self, embedding: np.ndarray, centroid: np.ndarray) -> float:
        """Calculate Euclidean distance between a document embedding and a centroid."""
        return np.linalg.norm(embedding - centroid)
    
class RepresentationVisitor(FrameVisitor):
    """Uses BERTopic to generate natural language summaries of Topic contents."""
    
    def __init__(self, stopwords = None):
        self.stopwords = stopwords or []

    def visit_frame(self, frame: FrameInterface) -> None:
        """Generates representations (natural language summaries) for clusters."""
        if frame.topics is None:
            raise ValueError("Frame must be clustered before computing representations")

        # TODO: Filter out stopwords
        # TODO: Handle near-synonyms/words w/ common roots
        # TODO: Remove hashtags & URLs
        # TODO: Optionally remove non-dictionary terms
        # TODO: Find IDs of representative docs

        texts = []
        cluster_ids = []
        for topic in frame.topics:
            cluster_id = topic.cluster_id
            docs = [frame.get_document(doc_id) for doc_id in topic.valid_doc_ids]
            for doc in docs:
                # Skip documents with no text or invalid text
                if not doc.enhancements or not doc.enhancements.english_text or not isinstance(doc.enhancements.english_text, str):
                    logger.warning(f"Skipping document {doc.id} due to missing or invalid text")
                    continue
                    
                cluster_ids.append(cluster_id)
                texts.append(doc.enhancements.english_text)

        # Skip if no valid texts found
        if not texts:
            logger.warning("No valid texts found for topic representation")
            return

        try:
            # Generate topic representations and representative text using BERTopic.
            model_path = LLM_ROOT / "sentence-transformers" / "all-MiniLM-L6-v2"
            if not model_path.exists():
                raise ValueError(f"Embedding model path does not exist: {model_path}")
            embedding_model = SentenceTransformer(str(model_path))

            topic_model = BERTopic(
                hdbscan_model=BaseCluster(),
                representation_model=KeyBERTInspired(),
                embedding_model=embedding_model
            )

            # Get the mapping of original to transformed topics
            transformed_topics, _ = topic_model.fit_transform(texts, y=cluster_ids)

            # Retrieve results
            topic_info = topic_model.get_topic_info()
            topic_counts = topic_info.Count
            topic_ids = topic_info.Topic
            representations = topic_info.Representation
            representative_docs = topic_info.Representative_Docs

            # Create mapping from BERTopic's internal topic IDs to their info
            bertopic_info = {
                topic_id: {
                    'num_docs': topic_counts[i],
                    'representation': representations[i],
                    'representative_docs': representative_docs[i]
                }
                for i, topic_id in enumerate(topic_ids)
                if topic_id != -1
            }

            # Create a mapping from original cluster IDs to BERTopic's internal topic IDs
            cluster_to_topic_map = {}
            for orig_cluster, bert_topic in zip(cluster_ids, transformed_topics):
                if orig_cluster not in cluster_to_topic_map:
                    cluster_to_topic_map[orig_cluster] = bert_topic

            # Map the representations back to original cluster IDs
            topic_reps = {}
            for original_cluster_id, bertopic_id in cluster_to_topic_map.items():
                if bertopic_id in bertopic_info:
                    topic_reps[original_cluster_id] = bertopic_info[bertopic_id]

            logger.info(f"Finished generating topic representations.")
            logger.debug(f"Generated representations for topics: {list(topic_reps.keys())}")

            # Update each Topic object with its representation and representative docs
            for topic in frame.topics:
                cluster_id = topic.cluster_id
                if cluster_id in topic_reps: 
                    topic_rep = topic_reps[cluster_id]
                    topic.representation = topic_rep['representation']

                    if self.stopwords:
                        # filter representation terms containing any stopword as a substring
                        topic.representation = [w for w in topic.representation if not any(stopword in w for stopword in self.stopwords)]

                    topic.representative_doc_text = topic_rep['representative_docs']

                    # Create a short descriptive label for the topic for display purposes
                    if topic.cluster_id == -1:
                        topic.label = ''
                    else:
                        topic.label = ', '.join(topic.representation[:NUM_TOPIC_LABEL_TERMS])
                else:
                    logger.warning(f"No representation found for topic {cluster_id}")

        except Exception as e:
            logger.error(f"Error generating topic representations: {str(e)}")
            logger.error(f"Error details: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

class SpatializationVisitor(FrameVisitor):
    """Generates spatial representations of Frame contents for visualization."""

    def visit_frame(self, frame: FrameInterface) -> None:
        pass

class ClientDataVisitor(FrameVisitor):
    """Generates parquet files of Frame data for use by the client app."""

    def visit_frame(self, frame: FrameInterface) -> None:
        if frame.topics is None:
            raise ValueError("Frame topics must be computed before generating client data")

        docs_data = []
        topics_data = []
        for topic in frame.topics:
            # Create list of doc dicts
            for doc_id in topic.valid_doc_ids:

                # Get doc object corresponding to the doc_id
                try:
                    doc = frame.get_document(doc_id)
                except KeyError:
                    logger.warning(f"Valid Document {doc_id} not found")

                doc_row = {
                    'id': doc.id,
                    'pub_time': doc.pub_time,
                    'source': doc.source,
                    'subsource': doc.subsource,
                    'text': doc.enhancements.english_text,
                    'language': doc.enhancements.original_lang,
                    'primary_emotion': doc.enhancements.primary_emotion,
                    'primary_emotion_valence': doc.enhancements.primary_emotion_valence,
                    'urls': None,                                              # TODO: OBE?
                    'coords': frame.embeddings_low_dim[doc_id].tolist(),
                    'geometry': None, # TODO
                    'topic_id': topic.cluster_id,                              # Client expects an HDBSCAN cluster number
                    'topic_label': topic.label,
                    'is_noise': 0.0                                            # Lonboard wants a numeric val rather than bool
                }
                docs_data.append(doc_row)

            for doc_id in topic.noise_doc_ids:
                try:
                    doc = frame.get_document(doc_id)
                except KeyError:
                    logger.warning(f"Noise Document {doc_id} not found")

                doc_row = {
                    'id': doc.id,
                    'pub_time': doc.pub_time,
                    'source': doc.source,
                    'subsource': doc.subsource,
                    'text': doc.enhancements.english_text,
                    'language': doc.enhancements.original_lang,
                    'primary_emotion': doc.enhancements.primary_emotion,
                    'primary_emotion_valence': doc.enhancements.primary_emotion_valence,
                    'entities': doc.enhancements.entities,
                    'urls': None,                                              # TODO: OBE?
                    'coords': frame.embeddings_low_dim[doc_id].tolist(),
                    'geometry': None,
                    'topic_id': topic.cluster_id,                              # Client expects an HDBSCAN cluster number
                    'topic_label': topic.label,
                    'is_noise': 1.0                                            # Lonboard wants a numeric val rather than bool
                }
                docs_data.append(doc_row)

            # Create topics list
            topic_row = {
                'id': topic.cluster_id,                                        # Client expects a HDBSCAN cluster number
                'topic_group_id': None,                                        # TODO: Rename to "group_id"
                'label': topic.label,
                'representation': ', '.join(topic.representation),
                'coords': topic.centroid_low_dim,
                'geometry': None, 
                'doc_ids': topic.valid_doc_ids,
                'noise_doc_ids': topic.noise_doc_ids
            }
            topics_data.append(topic_row)

        # Create DataFrames and convert to GeoDataFrames
        docs_df = pd.DataFrame(docs_data)

        # Convert emotion Enums to lowercase strings, handling both Enum and float/NaN cases
        docs_df['primary_emotion'] = docs_df['primary_emotion'].apply(lambda x: x.value.lower() if x and not isinstance(x, float) else None)
        docs_df['primary_emotion_valence'] = docs_df['primary_emotion_valence'].apply(lambda x: x.value.lower() if x and not isinstance(x, float) else None)

        docs_gdf= self.create_geometry(docs_df)
        # Reorder the columns for dev clarity
        docs_gdf = docs_gdf[['id', 'pub_time', 'source', 'text', 'language', 'primary_emotion', 'primary_emotion_valence', 'urls', 'coords', 'geometry', 'topic_id', 'topic_label', 'is_noise']]

        topics_df = pd.DataFrame(topics_data)
        topics_gdf= self.create_geometry(topics_df)

        # Save dfs to Frame directory
        filepath = frame.data_dir / "docs.parquet"
        self.write_client_df(filepath, docs_gdf)
        filepath = frame.data_dir / "topics.parquet"
        self.write_client_df(filepath, topics_gdf)

    def create_geometry(self, df: pd.DataFrame) -> pd.DataFrame:

        # Make sure every doc has a 2D coord
        assert not df['coords'].isin([None]).any()
        assert df['coords'].apply(lambda x: isinstance(x, list) and 
            len(x) == 2 and 
            all(isinstance(n, float) for n in x)).all()

        # Make sure we've assigned a topic_group and a topic to every doc
        # assert not df['topic_group_id'].isin([None]).any()
        # assert not df['topic_id'].isin([None]).any()

        # split the coords into x and y columns
        df[['x', 'y']] = pd.DataFrame(df['coords'].tolist(), index=df.index)

        # Create a Shapely "Point" geometry column from x and y
        geometry = [Point(xy) for xy in zip(df['x'], df['y'])]

        # Convert df to a GeoDataFrame
        gdf = gpd.GeoDataFrame(df, geometry=geometry)

        # Set the coordinate reference system (CRS) to WGS 84
        gdf.set_crs("EPSG:4326", inplace=True)

        # Drop the coords columns
        gdf.drop(columns=['x', 'y'], inplace=True)

        return gdf

    def write_client_df(self, filepath: Path, df: pd.DataFrame) -> None:
        """
        Write a dataframe to the Frames's directory as a parquet file.
        
        Args:
            filepath: A fully qualified filepath
            df: DataFrame to save
            
        Returns:
            None
        """
        try:
            df.to_parquet(filepath)
            logger.info(f"Successfully saved client data file to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save client data file: {str(e)}")
            raise