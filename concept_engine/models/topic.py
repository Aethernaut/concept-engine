from typing import Dict, List, Optional
from pydantic import BaseModel, field_validator, ValidationInfo

class Topic(BaseModel):
    id: str                                              # System unique identifier
    cluster_id: int = None                               # HDBSCAN cluster identifier for this Topic
    valid_doc_ids: List[str] = None                      # List of "core" documents assigned to the cluster
    noise_doc_ids: Optional[List[str]] = None            # List of "noise" (ancillary) documents assigned to the cluster
    centroid_mid_dim: Optional[List[float]] = None       # The cluster's mid-level (typically 5-10D) centroid
    centroid_low_dim: Optional[List[float]] = None       # The cluster's low-level (2D) centroid
    label: Optional[str] = None                          # A short descriptive label for the topic cluster
    representation: Optional[List[str]] = None           # A longer list of descriptive terms for the topic cluster
    representative_doc_text: Optional[List[str]] = None  # Text extracted from representative documents
    representative_doc_ids: Optional[List[str]] = None   # the IDs of representative documents
    

    class Config:
        validate_assignment = True  # Validate when attributes are set

    # @field_validator('label')
    # def validate_labels(cls, v):
    #     if not v:
    #         raise ValueError("Labels cannot be empty")
    #     if min(v) < 0:
    #         raise ValueError("Cluster labels must be non-negative")
    #     return v
    
    # @field_validator('centroids', mode='after')
    # def validate_centroids(cls, v, info: ValidationInfo):
    #     labels = info.data.get('labels', [])
    #     if v.shape[0] != len(set(labels)):  # access to other fields via ValidationInfo
    #         raise ValueError("Number of centroids must match number of unique clusters")
    #     return v