#!/usr/bin/env python3
"""
Combined script to run the Concept Engine with GPU support and configurable API server.
This script combines the functionality of run-c-engine.sh and run_api.py.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import numpy as np
import signal
import atexit

# Global variables to track processes
rapids_process = None
api_process = None

def cleanup():
    """Clean up processes and temporary files."""
    global rapids_process, api_process
    
    print("Cleaning up...")
    
    # Terminate processes
    for process, name in [(rapids_process, "RAPIDS service"), (api_process, "API server")]:
        if process and process.poll() is None:
            print(f"Stopping {name}...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print(f"{name} did not stop gracefully, forcing...")
                process.kill()
    
    # Clean up temporary files
    for temp_file in ["test_rapids_data.npy", "test_output.npy", "test_rapids_imports.py"]:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except OSError as e:
            print(f"Warning: Could not remove {temp_file}: {e}")

def signal_handler(signum, frame):
    """Handle termination signals."""
    print(f"\nReceived signal {signum}, shutting down...")
    sys.exit(0)

# Register cleanup function and signal handlers
atexit.register(cleanup)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def source_rapids_config():
    """Source the RAPIDS configuration file and get its environment variables."""
    project_dir = Path(__file__).parent
    config_path = project_dir / "config" / "rapids_config"
    
    if not config_path.exists():
        print("ERROR: RAPIDS configuration not found at", config_path)
        print("Please run setup_rapids_service.sh first.")
        sys.exit(1)
    
    try:
        # Use bash to source the config file and print the environment
        cmd = f"set -a; source {config_path}; set +a; env"
        result = subprocess.run(
            ["bash", "-c", cmd],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Parse the environment variables
        env_vars = {}
        for line in result.stdout.splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                env_vars[key] = value
        
        # Update the current environment
        os.environ.update(env_vars)
        return env_vars
    except subprocess.CalledProcessError as e:
        print(f"Error sourcing RAPIDS configuration: {e}")
        print("Error output:", e.stderr)
        return None
    except Exception as e:
        print(f"Error processing RAPIDS configuration: {e}")
        return None

def test_rapids_environment(conda_python):
    """Test if the RAPIDS environment is properly set up."""
    try:
        # Test CUDA availability
        cuda_test = subprocess.run(
            [conda_python, "-c", "import torch; print('CUDA available' if torch.cuda.is_available() else 'CUDA not available')"],
            capture_output=True,
            text=True,
            env=os.environ.copy()
        )
        print(f"CUDA status: {cuda_test.stdout.strip()}")
        
        # Test RAPIDS imports
        rapids_test = subprocess.run(
            [conda_python, "-c", """
import rmm
import cuml
print('RAPIDS imports successful')
            """],
            capture_output=True,
            text=True,
            env=os.environ.copy()
        )
        if "RAPIDS imports successful" in rapids_test.stdout:
            print("  ✅ RAPIDS environment is properly configured")
            print("  ✅ RAPIDS service has started")
            return True
        else:
            print("  ❌ RAPIDS environment test failed")
            print("Error output:", rapids_test.stderr)
            return False
    except Exception as e:
        print(f"  ❌ Error testing RAPIDS environment: {e}")
        return False

def test_rapids_service(conda_python, rapids_script):
    """Test if RAPIDS service is available and working."""
    try:
        # Test RAPIDS UMAP and HDBSCAN in a single Python process
        test_script = """
import sys
import traceback

def test_imports():
    try:
        from cuml import UMAP
        print('  ✅ RAPIDS UMAP available')
    except Exception as e:
        print(f'RAPIDS UMAP not available: {str(e)}')
        traceback.print_exc()
    
    try:
        from cuml.cluster import HDBSCAN
        print('  ✅ RAPIDS HDBSCAN available')
    except Exception as e:
        print(f'RAPIDS HDBSCAN not available: {str(e)}')
        traceback.print_exc()

if __name__ == '__main__':
    test_imports()
"""
        # Write test script to temporary file
        test_script_file = "test_rapids_imports.py"
        with open(test_script_file, "w") as f:
            f.write(test_script)
        
        try:
            # Run the test script
            import_test = subprocess.run(
                [conda_python, test_script_file],
                capture_output=True,
                text=True,
                env=os.environ.copy()  # Pass the current environment
            )
            
            print("Testing RAPIDS module...")
            print(import_test.stdout, end='')  # Remove trailing newline
            if import_test.stderr:
                print("\nRAPIDS Module Test Errors:")
                print(import_test.stderr)
            
            # Check if both modules are available
            if "RAPIDS UMAP available" in import_test.stdout and "RAPIDS HDBSCAN available" in import_test.stdout:
                print("  ✅ RAPIDS service is available and functioning correctly")
                print(f"   -> Using Python: {conda_python}")
                print(f"   -> Service script: {rapids_script}")
                return True
            else:
                print("  ❌ ERROR: RAPIDS modules not available")
                return False
                
        finally:
            # Clean up test script
            if os.path.exists(test_script_file):
                os.remove(test_script_file)
                
    except Exception as e:
        print(f"  ❌ ERROR: Failed to test RAPIDS service: {e}")
        return False

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run the Concept Engine with GPU support')
    
    # API server arguments
    parser.add_argument('--host', type=str, default='0.0.0.0',
                      help='Host to bind the server to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8001,
                      help='Port to bind the server to (default: 8001)')
    parser.add_argument('--reload', action='store_true',
                      help='Enable auto-reload on code changes (default: False)')
    parser.add_argument('--workers', type=int, default=1,
                      help='Number of worker processes (default: 1)')
    parser.add_argument('--log-level', type=str, default='debug',
                      choices=['critical', 'error', 'warning', 'info', 'debug', 'trace'],
                      help='Logging level (default: debug)')
    
    # GPU support arguments
    parser.add_argument('--no-gpu', action='store_true',
                      help='Disable GPU support (default: False)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Set CUDA environment variables
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    
    if not args.no_gpu:
        print("--------------------------------------------------------------------------------")
        print("Starting RAPIDS service...")
        
        # Source RAPIDS configuration
        env_vars = source_rapids_config()
        if not env_vars:
            print("ERROR: Failed to source RAPIDS configuration")
            sys.exit(1)
        
        # Get required variables
        conda_python = env_vars.get('CONDA_PYTHON')
        rapids_script = env_vars.get('RAPIDS_SCRIPT')
        
        if not conda_python or not rapids_script:
            print("ERROR: Missing required RAPIDS configuration variables")
            sys.exit(1)
        
        # Test RAPIDS environment
        if not test_rapids_environment(conda_python):
            print("\nThe application will continue, but GPU acceleration may not be available.")
            print("GPU-intensive operations will fall back to CPU implementations.")
        
        # Test RAPIDS service
        if not test_rapids_service(conda_python, rapids_script):
            print("\nThe application will continue, but GPU acceleration may not be available.")
            print("GPU-intensive operations will fall back to CPU implementations.")
    
    print("--------------------------------------------------------------------------------")
    print("Starting c-engine API server...")
    
    # Build the uvicorn command with all arguments
    uvicorn_args = [
        "uvicorn",
        "concept_engine.api.main:app",
        f"--host={args.host}",
        f"--port={args.port}",
        f"--log-level={args.log_level}",
        f"--workers={args.workers}"
    ]
    
    if args.reload:
        uvicorn_args.append("--reload")
    
    # Run the API server using Poetry
    try:
        global api_process
        api_process = subprocess.Popen(
            ["poetry", "run", *uvicorn_args],
            cwd=Path(__file__).parent,
            env=os.environ.copy()  # Pass the current environment
        )
        
        # Wait for the API server process
        api_process.wait()
        
    except FileNotFoundError:
        print("Error: Poetry not found. Please ensure Poetry is installed and in your PATH.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)
    except Exception as e:
        print(f"Error running API server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 