#!/bin/bash
# setup-c-engine.sh - Configuration script for concept-engine project

set -e  # Exit on any error

echo "Setting up concept-engine development environment..."

# Create project directories
mkdir -p config

# Get the absolute path to the project root
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check if the RAPIDS service script exists
if [ ! -f "$PROJECT_DIR/services/rapids_service.py" ]; then
    echo "ERROR: RAPIDS service script not found at $PROJECT_DIR/services/rapids_service.py"
    echo "Please ensure this file exists before running the setup script."
    exit 1
else
    echo "Found RAPIDS service script at $PROJECT_DIR/services/rapids_service.py"
    chmod +x "$PROJECT_DIR/services/rapids_service.py"
fi

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Warning: conda is not installed. RAPIDS functionality will not be available."
    CONDA_AVAILABLE=false
else
    CONDA_AVAILABLE=true
fi

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
    CUDA_COMPUTE_VERSION=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader | head -n 1 | cut -d. -f1)
    echo "Found NVIDIA GPU with driver version: $CUDA_VERSION (CUDA Compute $CUDA_COMPUTE_VERSION)"
    CUDA_AVAILABLE=true
else
    echo "No NVIDIA GPU detected, installing CPU-only versions"
    CUDA_AVAILABLE=false
fi

# Setup RAPIDS environment if CUDA and conda are available
if [ "$CUDA_AVAILABLE" = true ] && [ "$CONDA_AVAILABLE" = true ]; then
    echo "Checking for RAPIDS conda environment..."
    CONDA_ENV=$(conda info --envs | grep "rapids" | awk '{print $1}')
    
    if [ -z "$CONDA_ENV" ]; then
        echo "RAPIDS environment not found. Creating new RAPIDS environment..."
        
        # Determine CUDA toolkit version for RAPIDS
        if [ "$CUDA_COMPUTE_VERSION" -ge 12 ]; then
            RAPIDS_CUDA="11.8"  # RAPIDS doesn't yet support CUDA 12.x, use 11.8
        else
            RAPIDS_CUDA="11.8"  # Default to 11.8 for older CUDA versions
        fi
        
        echo "Creating RAPIDS environment with CUDA $RAPIDS_CUDA support..."
        conda create -y -n rapids python=3.10
        
        echo "Installing RAPIDS components..."
        conda install -y -n rapids -c rapidsai -c conda-forge -c nvidia \
            rapids=23.12 python=3.10 cudatoolkit=$RAPIDS_CUDA
        
        CONDA_ENV="rapids"
    else
        echo "Found existing RAPIDS environment: $CONDA_ENV"
    fi
    
    CONDA_PYTHON=$(conda run -n $CONDA_ENV which python)
    echo "RAPIDS Python interpreter: $CONDA_PYTHON"
else
    CONDA_PYTHON=$(which python)
fi

# Generate RAPIDS configuration
cat > "$PROJECT_DIR/config/rapids_config" << EOF
# RAPIDS configuration
export PROJECT_DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
export CONDA_PYTHON="${CONDA_PYTHON}"
export RAPIDS_SCRIPT="\$PROJECT_DIR/services/rapids_service.py"
export PYTHONPATH="\$PROJECT_DIR:\$PYTHONPATH"
EOF

echo "Created RAPIDS configuration at $PROJECT_DIR/config/rapids_config"

# Install dependencies with Poetry
echo "Installing project dependencies..."
cd "$PROJECT_DIR"
poetry install

# Install appropriate PyTorch version
if [ "$CUDA_AVAILABLE" = true ]; then
    echo "Installing CUDA-enabled PyTorch..."
    poetry run pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
else
    echo "Installing CPU-only PyTorch..."
    poetry run pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cpu
fi

echo "Setup complete! You can now run the project using:"
echo "python run-c-engine-api.py"