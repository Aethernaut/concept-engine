# project_manager.py
from concept_engine.core.project import Project
from concept_engine.ingest_config import IngestConfig
from concept_engine.config import ProjectConfig, TimeFramesConfig
from concept_engine.utils.helpers import sanitize_name
from pathlib import Path
import shutil
from typing import List
import logging

logger = logging.getLogger(__name__)

class ProjectError(Exception):
    """Base exception for project-related errors."""
    pass

class UserNotFoundError(ProjectError):
    """Raised when attempting to access a non-existent user."""
    pass

class ProjectNotFoundError(ProjectError):
    """Raised when attempting to access a non-existent project."""
    pass

class ProjectManager:
    """
    Manages file storage for user data analysis projects.
    
    This class handles the creation and management of a hierarchical directory
    structure for multiple users and their associated projects.

    Attributes:
        root_dir (Path): Root directory where all user projects are stored
        _instance (ProjectManager): Singleton instance of ProjectManager
    """
    
    _instance = None
    
    def __new__(cls, root_dir: Path):
        """Ensure singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super(ProjectManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, root_dir: Path):
        """
        Initialize ProjectManager with root directory.

        Args:
            root_dir: Path object representing base directory for all project storage
        """
        if not hasattr(self, 'root_dir'):
            self.root_dir = root_dir
            self.root_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Initialized ProjectManager with root directory: {root_dir}")
    
    def create_user(self, user_name: str) -> Path:
        """
        Create a new user directory.

        Args:
            user_name: Name of the user to create

        Returns:
            Path object pointing to the created user directory
        """
        user_dir = self.root_dir / sanitize_name(user_name)
        user_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created user directory for {user_name}")
        return user_dir
    
    def delete_user(self, user_name: str) -> None:
        """
        Delete a user and all their projects.

        Args:
            user_name: Name of the user to delete

        Raises:
            UserNotFoundError: If user doesn't exist
        """
        user_dir = self._get_user_dir(user_name)
        shutil.rmtree(user_dir)
        logger.info(f"Deleted user {user_name} and all their projects")
    
    # def create_project(self, project_config: ProjectConfig) -> Project:
    def create_project(
        self, 
        user_name: str = None,
        project_name: str = None,
        description: str = None,
        tags: List[str] = [],
        ingest_config: IngestConfig = None,
        frames_config: TimeFramesConfig = None,
        force = False    
    ) -> Project:
        """
        Create a new project, optionally replacing an existing one.

        Args:
            user_name: Owner of the project
            project_name: Name of the project to create
            force: If True, delete existing project with same name if it exists

        Returns:
            Project object for the newly created project

        Raises:
            UserNotFoundError: If user doesn't exist
        """
        # Get user directory for storing the project
        user_dir = self._get_user_dir(user_name)

        # Get or set up the user's project directory
        project_dir = user_dir / sanitize_name(project_name)

        # Delete existing project with the same name if force=True
        # TODO: Use project IDs rather than project name
        if project_dir.exists():
            if force:
                logger.info(f'Deleting existing project "{project_name}"')
                shutil.rmtree(project_dir)
            else:
                raise ProjectError(f"Project {project_name} already exists for user {user_name}")
        
        # Build project configuration
        project_config = ProjectConfig(
            owner = user_name,
            name = project_name,
            description = description,
            tags = tags,
            ingest_config = ingest_config,
            frames_config = frames_config,
            force = force
        )

        # Create the project
        project = Project(project_config, project_dir)
        logger.info(f"Created project {project_name} for user {user_name}")
        
        return project
    
    def get_project(self, user_name: str, project_name: str) -> Project:
        """
        Get an existing project.

        Args:
            user_name: Owner of the project
            project_name: Name of the project

        Returns:
            Project object for the requested project

        Raises:
            UserNotFoundError: If user doesn't exist
            ProjectNotFoundError: If project doesn't exist
        """
        project_dir = self._get_project_dir(user_name, project_name)
        return Project(project_name, project_dir)
    
    def delete_project(self, user_name: str, project_name: str) -> None:
        """
        Delete a specific project.

        Args:
            user_name: Owner of the project
            project_name: Name of the project to delete

        Raises:
            UserNotFoundError: If user doesn't exist
            ProjectNotFoundError: If project doesn't exist
        """
        project_dir = self._get_project_dir(user_name, project_name)
        shutil.rmtree(project_dir)
        logger.info(f"Deleted project {project_name} for user {user_name}")
    
    def _get_user_dir(self, user_name: str) -> Path:
        """
        Get user directory path, ensuring it exists.

        Raises:
            UserNotFoundError: If user directory doesn't exist
        """
        user_dir = self.root_dir / sanitize_name(user_name)
        if not user_dir.exists():
            raise UserNotFoundError(f"User {user_name} does not exist")
        return user_dir
    
    def _get_project_dir(self, user_name: str, project_name: str) -> Path:
        """
        Get project directory path, ensuring it exists.

        Raises:
            UserNotFoundError: If user doesn't exist
            ProjectNotFoundError: If project doesn't exist
        """
        project_dir = self._get_user_dir(user_name) / sanitize_name(project_name)
        if not project_dir.exists():
            raise ProjectNotFoundError(f"Project {project_name} does not exist for user {user_name}")
        return project_dir

