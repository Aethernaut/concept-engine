#!/usr/bin/env python3
"""
Example script demonstrating how to use the Concept Engine API to:
1. Create a new user
2. Build a new project using the BlueskyIHAdapter

Usage:
    python api_client.py
"""

import requests
import json
from datetime import datetime, timezone
from pathlib import Path
import os

# API configuration
API_BASE_URL = "http://localhost:8001/api/v1"
DATABASE_URL = os.getenv(
    "IHARVESTER_DATABASE_URL",
    "postgresql://user:password@localhost:5432/defaultdb?sslmode=require",
)

def load_config(file_path: str) -> dict:
    """Load configuration from a JSON file."""
    try:
        with open(file_path, 'r') as f:
            config = json.load(f)
        return config
    except Exception as e:
        raise RuntimeError(f"Error loading config from {file_path}: {str(e)}")

def create_user(name: str) -> dict:
    """Create a new user."""
    response = requests.post(
        f"{API_BASE_URL}/users",
        json={"name": name}
    )
    response.raise_for_status()  # Raise exception for non-200 status codes
    return response.json()

def create_project(
    user_name: str,
    project_name: str,
    description: str,
    tags: list,
    ingest_config_path: str = None,
    frames_config_path: str = None
) -> dict:
    """Create and build a new project using configuration files."""
    
    # Load configurations
    script_dir = Path(__file__).parent
    ingest_config = load_config(script_dir / ingest_config_path)
    frames_config = load_config(script_dir / frames_config_path)
    
    # Handle frames_start configuration
    if frames_config["frames_start"] == "EARLIEST_DATE":
        # Use the start_time from ingest_config if available
        if ingest_config["adapter"]["config"].get("start_time"):
            frames_config["frames_start"] = ingest_config["adapter"]["config"]["start_time"]
        else:
            # If no start_time in ingest_config, use current date as fallback
            frames_config["frames_start"] = datetime.now().date().isoformat()
    elif not frames_config["frames_start"]:
        # If frames_start is empty/null, also use ingest start_time
        if ingest_config["adapter"]["config"].get("start_time"):
            frames_config["frames_start"] = ingest_config["adapter"]["config"]["start_time"]
        else:
            frames_config["frames_start"] = datetime.now().date().isoformat()
    
    # Prepare the project configuration
    project_config = {
        "user_name": user_name,
        "project_name": project_name,
        "description": description,
        "tags": tags,
        "ingest_config": ingest_config,
        "frames_config": frames_config,
        "force": True
    }
    
    # Create the project
    response = requests.post(
        f"{API_BASE_URL}/projects",
        json=project_config
    )
    response.raise_for_status()
    return response.json()

def main():
    # Create a new user; if user already exists, this will return the existing user
    user_name = "Test User"
    print(f"Creating user: {user_name}")
    user = create_user(user_name)
    print(f"User created: {json.dumps(user, indent=2)}")
    
    # Create a new project
    project_name = "Reddit r_coronavirus Test"
    print(f"\nCreating project: {project_name}")
    
    # Example project configuration
    project = create_project(
        user_name=user_name,
        project_name=project_name,
        description="Testing the Reddit project config",
        tags=["reddit", "coronavirus", "test"],
        ingest_config_path="reddit_coronavirus_ingest_config.json",
        frames_config_path="single_frames_config.json"
    )
    
    print(f"Project created: {json.dumps(project, indent=2)}")

if __name__ == "__main__":
    main() 
