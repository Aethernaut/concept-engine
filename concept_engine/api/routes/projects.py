from fastapi import APIRouter, HTTPException
from concept_engine.core.project_manager import ProjectManager, ProjectError, ProjectNotFoundError
from concept_engine.config import TimeFramesConfig, ProjectConfig
from concept_engine.ingest_config import IngestConfig
from ..models.schemas import ProjectCreate, ProjectResponse, ErrorResponse
from concept_engine.config import settings
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/projects", 
            response_model=ProjectResponse,
            responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def create_project(project: ProjectCreate):
    """Create a new project and build its data."""
    try:
        logger.debug(f"Creating project for user {project.user_name}: {project.project_name}")
        logger.debug(f"Project root directory: {settings.USER_PROJECTS_ROOT}")
        
        # Create the project directory if it doesn't exist
        project_dir = settings.USER_PROJECTS_ROOT / project.user_name / project.project_name
        project_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created project directory: {project_dir}")

        # Create the project data directory if it doesn't exist
        project_data_dir = project_dir / "data"
        project_data_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created project data directory: {project_data_dir}")

        # Initialize ProjectManager
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        
        # Convert request models to internal configs
        frames_config = TimeFramesConfig(
            policy=project.frames_config.policy,
            is_dynamic=project.frames_config.is_dynamic,
            frames_start=project.frames_config.frames_start,
            frame_duration_days=project.frames_config.frame_duration_days,
            frame_overlap=project.frames_config.frame_overlap,
            num_active_frames=project.frames_config.num_active_frames,
            embedding_dim=project.frames_config.embedding_dim,
            min_documents=project.frames_config.min_documents,
            max_documents=project.frames_config.max_documents,
            stopwords=project.frames_config.stopwords
        )
        logger.debug(f"Created frames config: {frames_config}")
        
        # Convert IngestConfigRequest to IngestConfig
        ingest_config = IngestConfig(
            adapter=project.ingest_config.adapter.model_dump(),
            pipeline=project.ingest_config.pipeline.model_dump()
        )
        logger.debug(f"Created ingest config: {ingest_config}")

        # Create project
        project_obj = project_manager.create_project(
            user_name=project.user_name,
            project_name=project.project_name,
            description=project.description,
            tags=project.tags,
            ingest_config=ingest_config,
            frames_config=frames_config,
            force=project.force
        )
        logger.debug("Project object created successfully")
        
        # Build project data
        logger.debug("Starting data ingestion...")
        await project_obj.get_data()
        logger.debug("Data ingestion completed")
        
        return ProjectResponse(
            owner=project_obj.owner,
            name=project_obj.name,
            description=project_obj.description,
            tags=project_obj.tags,
            status=project_obj.metadata.status,
            created_at=project_obj.metadata.created_at,
            updated_at=project_obj.metadata.updated_at
        )
    except ProjectError as e:
        logger.error(f"Project error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error in create_project:")  # This will log the full traceback
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/projects/{user_name}/{project_name}", 
           response_model=ProjectResponse,
           responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def get_project(user_name: str, project_name: str):
    """Get project details."""
    try:
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        project = project_manager.get_project(user_name, project_name)
        return ProjectResponse(
            owner=project.owner,
            name=project.name,
            description=project.description,
            tags=project.tags,
            status=project.metadata.status,
            created_at=project.metadata.created_at,
            updated_at=project.metadata.updated_at
        )
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Error in get_project:")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/projects/{user_name}/{project_name}",
              responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def delete_project(user_name: str, project_name: str):
    """Delete a project."""
    try:
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        project_manager.delete_project(user_name, project_name)
        return {"message": f"Project {project_name} deleted successfully"}
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Error in delete_project:")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/projects/{user_name}/{project_name}/archive",
            responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def archive_project(user_name: str, project_name: str):
    """Archive a project."""
    try:
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        project = project_manager.get_project(user_name, project_name)
        project.archive()
        return {"message": f"Project {project_name} archived successfully"}
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Error in archive_project:")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/projects/{user_name}/{project_name}/activate",
            responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def activate_project(user_name: str, project_name: str):
    """Activate a project."""
    try:
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        project = project_manager.get_project(user_name, project_name)
        project.activate()
        return {"message": f"Project {project_name} activated successfully"}
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Error in activate_project:")
        raise HTTPException(status_code=500, detail=str(e)) 