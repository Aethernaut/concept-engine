# services/rapids_service.py
#!/usr/bin/env python3
"""
RAPIDS service for GPU-accelerated UMAP and HDBSCAN operations.
"""

import sys
import os
import numpy as np
import argparse
import traceback
from pathlib import Path

# Try to initialize RAPIDS memory management
try:
    import rmm
    try:
        # Initialize RMM with default settings
        rmm.reinitialize()
        print("✅ RAPIDS memory management initialized")
    except Exception as e:
        print(f"⚠️  Warning: Could not initialize RAPIDS memory management: {e}")
except ImportError:
    print("⚠️  Warning: RAPIDS memory management (rmm) not available")

# Try to import RAPIDS UMAP
try:
    from cuml import UMAP
    print("✅ RAPIDS UMAP successfully imported")
except ImportError:
    print("⚠️  Warning: RAPIDS UMAP not available, will use CPU implementation")
    from umap import UMAP

# Try to import RAPIDS HDBSCAN
try:
    from cuml.cluster import HDBSCAN
    print("✅ RAPIDS HDBSCAN successfully imported")
except ImportError:
    print("⚠️  Warning: RAPIDS HDBSCAN not available, will use CPU implementation")
    import hdbscan

def process_umap(input_path, output_path, n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42):
    """Process UMAP dimensionality reduction."""
    try:
        # Load input data
        input_data = np.load(input_path)
        
        # Create and fit UMAP
        umap = UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=random_state
        )
        
        # Fit and transform
        embedding = umap.fit_transform(input_data)
        
        # Save result
        np.save(output_path, embedding)
        
    except Exception as e:
        print(f"Error in UMAP processing: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

def process_hdbscan(input_path, output_path, min_cluster_size=5, min_samples=None, metric='euclidean', cluster_selection_method='eom'):
    """Process HDBSCAN clustering."""
    try:
        # Check if input file exists
        if not os.path.exists(input_path):
            print(f"HDBSCAN: ERROR - Input file does not exist: {input_path}")
            sys.exit(1)
        
        # Check input file size
        input_file_size = os.path.getsize(input_path)
        if input_file_size == 0:
            print(f"HDBSCAN: ERROR - Input file is empty")
            sys.exit(1)
        
        # Load input data
        input_data = np.load(input_path)
        
        # Validate loaded data
        if input_data.size == 0:
            print(f"HDBSCAN: ERROR - Loaded data is empty")
            sys.exit(1)
        
        if np.any(np.isnan(input_data)):
            nan_count = np.sum(np.isnan(input_data))
            print(f"HDBSCAN: ERROR - Loaded data contains {nan_count} NaN values")
            sys.exit(1)
        
        if np.any(np.isinf(input_data)):
            inf_count = np.sum(np.isinf(input_data))
            print(f"HDBSCAN: ERROR - Loaded data contains {inf_count} infinite values")
            sys.exit(1)
        
        # Create and fit HDBSCAN
        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            cluster_selection_method=cluster_selection_method,
            prediction_data=True
        )
        
        # Fit and get labels
        clusterer.fit(input_data)
        labels = clusterer.labels_
        
        # Save result
        # Save results in the format expected by the main process
        # The main process expects a dictionary with 'labels' and potentially other arrays
        result_dict = {
            'labels': labels
        }
        
        # Add other available attributes if they exist
        if hasattr(clusterer, 'probabilities_'):
            result_dict['probabilities'] = clusterer.probabilities_
        if hasattr(clusterer, 'outlier_scores_'):
            result_dict['outlier_scores'] = clusterer.outlier_scores_
        if hasattr(clusterer, 'exemplars_'):
            result_dict['exemplars'] = clusterer.exemplars_
        
        # Save as .npz file (compressed numpy archive)
        np.savez_compressed(output_path, **result_dict)
        
        # Verify output file was created
        if not os.path.exists(output_path):
            print(f"HDBSCAN: ERROR - Output file was not created")
            sys.exit(1)
        
    except Exception as e:
        print(f"HDBSCAN: Error in HDBSCAN processing: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='RAPIDS service for GPU-accelerated operations')
    parser.add_argument('operation', choices=['umap', 'hdbscan'], help='Operation to perform')
    parser.add_argument('--input', required=True, help='Input file path')
    parser.add_argument('--output', required=True, help='Output file path')
    parser.add_argument('--n-components', type=int, default=2, help='Number of components for UMAP')
    parser.add_argument('--n-neighbors', type=int, default=15, help='Number of neighbors for UMAP')
    parser.add_argument('--min-dist', type=float, default=0.1, help='Minimum distance for UMAP')
    parser.add_argument('--metric', type=str, default='euclidean', help='Distance metric for UMAP and HDBSCAN')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--min-cluster-size', type=int, default=5, help='Minimum cluster size for HDBSCAN')
    parser.add_argument('--min-samples', type=int, help='Minimum samples for HDBSCAN')
    parser.add_argument('--cluster-selection-method', type=str, default='eom', help='Cluster selection method for HDBSCAN')
    
    args = parser.parse_args()
    
    if args.operation == 'umap':
        process_umap(
            args.input,
            args.output,
            n_components=args.n_components,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            metric=args.metric,
            random_state=args.random_state
        )
    elif args.operation == 'hdbscan':
        process_hdbscan(
            args.input,
            args.output,
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples,
            metric=args.metric,
            cluster_selection_method=args.cluster_selection_method
        )

if __name__ == "__main__":
    main()