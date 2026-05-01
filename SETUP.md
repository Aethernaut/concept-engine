## ConceptEngine Project Setup

The following section describes how to install, configure and run the ConceptEngine service. This project was developed and tested on Ubuntu running under WSL 2.

1. **Prerequisites** 
   - Python 3.10+
   - Poetry
   - Conda/Miniconda
   - CUDA 12.x (optional, for GPU acceleration)
   - For GPU acceleration you'll need an NVIDIA GPU with a Compute Capability of 7.0 or greater.
   
   To check your setup:
   ```bash
   python --version
   nvidia-smi
   nvcc --version
   ```
   You can look up your GPU's compute capability here: https://developer.nvidia.com/cuda-gpus.
    
   In addition to CUDA, this project uses the NVIDIA RAPIDS data science library. Due to its complexity, RAPIDS is installed in a dedicated Conda environment and accessed via a Python service. The main application has its own Poetry-managed local environment. This is not optimal, but eliminates the potential for package conflicts, as the project uses different versions of some of the same packages for different purposes. A script is provided to automate the setup, including automatic creation of the RAPIDS environment if one doesn't already exist. Here's what the final project setup looks like:

   ```bash
        ┌───────────────────────┐         ┌───────────────────────┐         
        │ API Server            │         │ RAPIDS Service        │         
        │  .venv (Poetry env)   │  CALLS  │  rapids (Conda env)   │ 
        │   - Python 3.10       │ ------> │  - Python 3.10        │
        │   - FastAPI           │         │  - RAPIDS             │         
        │   - Project packages  │         │  - CUDA libraries     │         
        │   - Dependencies      │         └───────────────────────┘        
        └───────────────────────┘
   ```

2. **Install Poetry**
    ```bash
    # Install Poetry if not already installed
    curl -sSL https://install.python-poetry.org | python3 -

    # Configure Poetry to always use a local .venv
    poetry config virtualenvs.in-project true
    ```

3. **Clone the Repository**
    ```bash
    git clone https://github.com/CohereTechnology/concept-engine

    cd concept-engine
    ```
    Note the repository includes a VS Code settings.json file in the .vscode/directory that configures VS Code to automatically use the Python interpreter in the Poetry .venv. 

4. **Run the Setup Script**
    ```bash
    # Make setup script executable
    chmod +x setup-c-engine.sh

    # Run the setup script
    ./setup-c-engine.sh
    ```

    Here's what the setup does:

   - Environment Detection
      - Checks for conda: Detects if conda is installed on the system
      - Checks for CUDA: Detects if NVIDIA GPU is available and identifies the CUDA version
      - Determines project directory: Establishes the absolute path to the project root

   - RAPIDS Environment Setup
      - Looks for existing RAPIDS environment: Checks if a conda environment named "rapids" already exists
      - Creates RAPIDS environment if needed: If not found, creates a new conda environment with Python 3.10
      - Installs RAPIDS components: Installs the RAPIDS suite (cuML, cuDF, etc.) with the appropriate CUDA toolkit version
      - Gets Python path: Finds the absolute path to the Python interpreter in the RAPIDS environment

   - Project Structure Setup
      - Creates necessary directories: Makes config and services directories if they don't exist
      - Verifies the existence of the RAPIDS service script rapids_service.py in ./services
      - Makes the RAPIDS service script executable if found

   - Configuration Generation
      - Creates project-local RAPIDS config: Generates ./config/rapids_config with environment variables:
        - PROJECT_DIR: Path to the project root
        - CONDA_PYTHON: Absolute path to the Python interpreter in the RAPIDS environment
        - RAPIDS_SCRIPT: Path to the RAPIDS service script
      - Updates PYTHONPATH to include the project directory

   - Project Dependencies Installation
      - Runs **poetry install**: Installs all Python dependencies defined in pyproject.toml
      - Installs the appropriate version of PyTorch based on CUDA availability
        - If CUDA is available, Installs CUDA-enabled PyTorch
        - If not, Installs CPU-only PyTorch

5. **Download the LLMs**
    
    Download the following models from HuggingFace and put them in the llm directory. First, make sure you have Git Large File Storage (git-lfs) installed:
    ```bash
    curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | sudo bash
    sudo apt install git-lfs
    git lfs install
    ```
    Then clone the models using the command lines below and put them in the specified project directory.

    1.  **seamless-m4t-v2-large**
        ```bash
        git clone https://huggingface.co/facebook/seamless-m4t-v2-large
        ```
        USED FOR: Machine translation
        URL: https://huggingface.co/facebook/seamless-m4t-v2-large
        GOES IN: /llm

    2.  **gliner_medium-v2.1**
        ```bash
        git clone https://huggingface.co/urchade/gliner_medium-v2.1
        ```
        USED FOR: Named Entity Recognition (NER)
        URL: https://huggingface.co/urchade/gliner_medium-v2.1
        GOES IN: /llm
  
    3. **bert-base-cased-goemotions-original**
        ```bash
        git clone https://huggingface.co/monologg/bert-base-cased-goemotions-original
        ```
        USED FOR: Emotion classification
        URL: https://huggingface.co/monologg/bert-base-cased-goemotions-original
        GOES IN: /llm/goemotions
  
    4. **gte-modernbert-base**
        ```bash
        git clone https://huggingface.co/Alibaba-NLP/gte-modernbert-base
        ```
        USED FOR: Text embedding
        URL: https://huggingface.co/Alibaba-NLP/gte-modernbert-base
        GOES IN: /llm/sentence-transformers

    5. **all-MiniLM-L6-v2**
        ```bash
        git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
        ```
        USED FOR: Cluster representation
        URL: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
        GOES IN: /llm/sentence-transformers

    The llm directory should look something like this when you're done:

    ```bash
    ── llm
        ├── gliner_medium-v2.1
        ├── goemotions
        │   └── bert-base-cased-goemotions-original
        ├── seamless-m4t-v2-large
        └── sentence-transformers
            └── all-MiniLM-L6-v2
            └── gte-modernbert-base
    ```

6. **Run the API Server**
    ```bash
    # Start the API server
    python run-c-engine-api.py

    # Optional: Start with specific host/port
    python run-c-engine-api.py --host 127.0.0.1 --port 8001

    # Optional: Start with auto-reload for development
    python run-c-engine-api.py --reload
    ```

    The API server provides the following endpoints:
    - `/api/v1/users` - User management
    - `/api/v1/projects` - Project management
    - `/docs` - Interactive API documentation (Swagger UI)
    - `/redoc` - Alternative API documentation

7. **Build an Example Project**
    The repository includes an example API client in examples/ that demonstrates how to create a project using the 20 Newsgroups test data. To run it:

    ```bash
    # Make sure the API server is running first:
    python run-c-engine-api.py

    # In a new terminal, run the example client:
    python examples/api_client.py
    ```

    The example client will:
    1. Create a new user
    2. Create a new project that uses the 20 Newsgroups data adapter
    3. Configure the project with appropriate ingest and frame settings
    4. Start the data ingestion process
    5. Write the project output files to USER_PROJECTS_ROOT

    You can modify the example client to:
    - Change the project parameters
    - Use different adapters (Reddit, RSS, etc.)
    - Customize the ingest and frame configurations
    - Add more API calls

    The example client serves as a reference for how to interact with the API and can be used as a starting point for your own integrations.

## Troubleshooting

1. **RAPIDS Environment Issues**
   If you run into problems with the RAPIDS environment, try creating it manually:
   ```bash
   # Create Conda RAPIDS env
   conda create -n rapids -c rapidsai -c conda-forge -c nvidia rapids=23.12 python=3.10 cuda-version=12.0 pandas=1.5.3

   # Activate it
   conda activate rapids

   # Install PyTorch
   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
   ```

2. **API Server Issues**
   - Check the logs for detailed error messages
   - Ensure all LLM models are properly downloaded
   - Verify the RAPIDS environment is properly configured
   - Check if the required ports are available

3. **GPU Acceleration Issues**
   - Verify CUDA installation with `nvidia-smi`
   - Check RAPIDS environment with `conda list | grep rapids`
   - Ensure GPU memory is available
   - Check if the GPU meets the minimum compute capability requirement

### Important Notes

- The current version writes everything to disk
- PyArrow warnings during package imports can be safely ignored
- The GLiNER-based entity extraction ingestion processor is extremely slow, even though it's configured to run on the GPU; recommend you don't use it during development
- The Bluesky and Reddit adapters currently read data files from disk containing pre-retrieved data, rather the retrieving data directly from their corresponding services
- The International Harvester adapter connects directly to the Bluesky posts database and requires a valid database URL in the `.env` file

## Environment Variables

The project uses environment variables for sensitive configuration, such as database credentials. These are stored in a `.env` file in the project root directory. The `.env` file is not tracked in version control for security reasons.

Create a `.env` file with the following variables:

```bash
# Database Configuration
IH_DATABASE_URL=postgresql://username:password@host:port/database?sslmode=require
```

Replace the placeholder values with your actual database credentials. The `IH_DATABASE_URL` is used by the International Harvester adapter to connect to the International Harvester posts database.

Note: Make sure to add `.env` to your `.gitignore` file if it's not already there to prevent accidentally committing sensitive credentials.