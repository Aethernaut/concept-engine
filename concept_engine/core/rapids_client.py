# concept_engine/core/rapids_client.py
"""
Client for the RAPIDS service.
This module runs in the Poetry environment and communicates with the RAPIDS service.
"""
import json
import numpy as np
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union
import logging

logger = logging.getLogger(__name__)

# Path to the conda Python interpreter
CONDA_PYTHON = os.environ.get('CONDA_PYTHON', '')
# Path to the RAPIDS service script
RAPIDS_SCRIPT = os.environ.get('RAPIDS_SCRIPT', '')

# Validate environment
if not CONDA_PYTHON or not RAPIDS_SCRIPT:
    logger.warning("RAPIDS environment variables not set. GPU acceleration will not be available.")
    logger.warning("Run the project using ./run-c-engine.sh to ensure proper environment setup.")

def ensure_gpu_memory_available():
    """
    Ensure GPU memory is available for RAPIDS subprocess by
    cleaning up PyTorch GPU memory.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()
    except ImportError:
        pass  # PyTorch not available

def run_rapids_command(
    operation: str,
    data: np.ndarray,
    output_suffix: str = '.npy',
    **kwargs: Any
) -> Tuple[bool, Optional[Union[np.ndarray, Dict[str, np.ndarray]]]]:
    """
    Run a RAPIDS operation via subprocess.
    
    Args:
        operation: Operation to perform ('umap' or 'hdbscan')
        data: Input data array
        output_suffix: Suffix for output file
        **kwargs: Additional parameters passed to the operation
    
    Returns:
        Tuple of (success, result)
    """
    input_path = None
    output_path = None
    
    try:
        # Validate input data
        if not isinstance(data, np.ndarray):
            logger.error(f"RAPIDS {operation.upper()}: Input data is not a numpy array")
            return False, None
            
        if data.size == 0:
            logger.error(f"RAPIDS {operation.upper()}: Input data is empty")
            return False, None
            
        # Check for NaN or infinite values
        if np.any(np.isnan(data)):
            nan_count = np.sum(np.isnan(data))
            logger.error(f"RAPIDS {operation.upper()}: Input data contains {nan_count} NaN values")
            return False, None
            
        if np.any(np.isinf(data)):
            inf_count = np.sum(np.isinf(data))
            logger.error(f"RAPIDS {operation.upper()}: Input data contains {inf_count} infinite values")
            return False, None
        
        # Create temporary files for input and output
        with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as input_file, \
             tempfile.NamedTemporaryFile(suffix=output_suffix, delete=False) as output_file:
            
            input_path = input_file.name
            output_path = output_file.name
        
        # Save input data
        np.save(input_path, data)
        
        # Verify file was written correctly
        if not os.path.exists(input_path):
            logger.error(f"RAPIDS {operation.upper()}: Input file was not created")
            return False, None
            
        file_size = os.path.getsize(input_path)
        if file_size == 0:
            logger.error(f"RAPIDS {operation.upper()}: Input file is empty")
            return False, None
        
        # Extract operation-specific parameters
        command_args = [CONDA_PYTHON, RAPIDS_SCRIPT, operation, '--input', input_path, '--output', output_path]
        
        # Extract params from kwargs if present
        params = kwargs.pop('params', {})
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        
        # Add all kwargs as command line arguments
        for key, value in kwargs.items():
            if value is not None:
                # Convert underscores to hyphens in argument names
                arg_name = key.replace('_', '-')
                command_args.extend([f'--{arg_name}', str(value)])
        
        # Add params as individual arguments
        for key, value in params.items():
            if value is not None:
                # Convert underscores to hyphens in argument names
                arg_name = key.replace('_', '-')
                command_args.extend([f'--{arg_name}', str(value)])
        
        # Run the process
        process = subprocess.run(
            command_args,
            capture_output=True,
            text=True,
            check=False  # Don't raise an exception on non-zero exit
        )
        
        # Check if successful
        if process.returncode != 0:
            logger.error(f"RAPIDS {operation.upper()}: Service failed with exit code {process.returncode}")
            logger.error(f"RAPIDS {operation.upper()}: STDOUT: {process.stdout}")
            logger.error(f"RAPIDS {operation.upper()}: STDERR: {process.stderr}")
            return False, None
        
        # Check if output file was created
        if not os.path.exists(output_path):
            logger.error(f"RAPIDS {operation.upper()}: Output file was not created")
            return False, None
            
        output_file_size = os.path.getsize(output_path)
        if output_file_size == 0:
            logger.error(f"RAPIDS {operation.upper()}: Output file is empty")
            return False, None
        
        # Load and return the result
        if output_suffix.endswith('.npz'):
            # For multiple arrays (HDBSCAN results)
            result = dict(np.load(output_path))
        else:
            # For single arrays (UMAP results)
            result = np.load(output_path)
            
        return True, result
    
    except Exception as e:
        logger.error(f"RAPIDS {operation.upper()}: Error running RAPIDS service: {str(e)}")
        import traceback
        logger.error(f"RAPIDS {operation.upper()}: Traceback: {traceback.format_exc()}")
        return False, None
    
    finally:
        # Clean up temporary files
        for path in [input_path, output_path]:
            if path is not None:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except (OSError, FileNotFoundError) as e:
                    logger.warning(f"RAPIDS {operation.upper()}: Could not clean up {path}: {e}")

def run_umap(
    data: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = 'euclidean',
    random_state: int = 42,
) -> Optional[np.ndarray]:
    """
    Run UMAP via the RAPIDS service.
    
    Args:
        data: Input data array
        n_components: Number of components
        n_neighbors: Number of neighbors
        min_dist: Minimum distance
        metric: Distance metric to use
        random_state: Random seed for reproducibility
        
    Returns:
        Embedded data or None if processing failed
    """
    ensure_gpu_memory_available()
    success, result = run_rapids_command(
        'umap',
        data,
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state
    )
    
    return result if success else None

def run_timeseries_umap(data: np.ndarray, n_components: int = 2) -> Optional[np.ndarray]:
    """Run time series UMAP via RAPIDS service"""
    # For now, just use regular UMAP
    return run_umap(data, n_components=n_components)

def run_aligned_umap(data_list: List[np.ndarray], n_components: int = 2) -> Optional[List[np.ndarray]]:
    """Run aligned UMAP via RAPIDS service"""
    # Process each dataset individually for now
    results = []
    for data in data_list:
        result = run_umap(data, n_components=n_components)
        if result is None:
            return None
        results.append(result)
    return results

def run_hdbscan(
    data: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: Optional[int] = None,
    metric: str = 'euclidean',
    cluster_selection_method: str = 'eom',
) -> Optional[Dict[str, np.ndarray]]:
    """
    Run HDBSCAN via the RAPIDS service.
    
    Args:
        data: Input data array
        min_cluster_size: Minimum cluster size
        min_samples: Minimum samples (None means same as min_cluster_size)
        metric: Distance metric to use
        cluster_selection_method: Method for selecting clusters
        
    Returns:
        Dictionary with 'labels', 'probabilities', etc. or None if processing failed
    """
    ensure_gpu_memory_available()
    success, result = run_rapids_command(
        'hdbscan',
        data,
        output_suffix='.npz',
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        cluster_selection_method=cluster_selection_method
    )
    
    return result if success else None