from fastapi import APIRouter, HTTPException
from concept_engine.core.project_manager import ProjectManager, UserNotFoundError
from ..models.schemas import UserCreate, UserResponse, ProjectListResponse, ErrorResponse
from concept_engine.config import settings
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/users", 
            response_model=UserResponse, 
            responses={
                500: {"model": ErrorResponse}
            })
async def create_user(user: UserCreate):
    """Create a new user or return existing user."""
    try:
        logger.debug(f"Creating/getting user directory for: {user.name}")
        logger.debug(f"Project data path: {settings.USER_PROJECTS_ROOT}")
        
        project_manager = ProjectManager(settings.USER_PROJECTS_ROOT)
        logger.debug(f"ProjectManager root_dir: {project_manager.root_dir}")
        
        # create_user uses mkdir with exist_ok=True, so it's safe to call even if directory exists
        user_dir = project_manager.create_user(user.name)
        logger.debug(f"User directory created/accessed: {user_dir}")
        
        return UserResponse(
            name=user.name,
            created_at=datetime.now()
        )
    except Exception as e:
        logger.exception("Error in create_user:")  # This will log the full traceback
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/users/{user_name}/projects", 
           response_model=ProjectListResponse,
           responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def list_user_projects(user_name: str):
    """List all projects for a given user."""
    try:
        project_manager = ProjectManager(settings.data_paths.project_data)
        user_dir = project_manager._get_user_dir(user_name)
        projects = [d.name for d in user_dir.iterdir() if d.is_dir()]
        return ProjectListResponse(projects=projects)
    except UserNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/users/{user_name}", 
              responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def delete_user(user_name: str):
    """Delete a user and all their projects."""
    try:
        project_manager = ProjectManager(settings.data_paths.project_data)
        project_manager.delete_user(user_name)
        return {"message": f"User {user_name} and all their projects deleted successfully"}
    except UserNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) 