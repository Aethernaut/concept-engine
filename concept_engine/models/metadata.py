from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional

class ProjectMetadata(BaseModel):
    """Metadata for a project instance."""
    name: str
    description: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    creator: str
    tags: List[str] = []
    status: str = "active"  # active, archived, deleted