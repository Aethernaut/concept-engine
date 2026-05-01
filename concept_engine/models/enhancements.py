from pydantic import BaseModel, ConfigDict, field_validator
import numpy as np
from typing import Optional, List, Dict
from .goemotions import GoEmotion, GoEmotionValence

class Enhancements(BaseModel):

    original_lang: Optional[str] = None                           # ISO code for the original language of the text
    english_text: Optional[str] = None                            # English translated text
    translation_perplexity: Optional[float] = None                # Measure of model's translation uncertainty (lower is better)
    translation_confidence: Optional[float] = None                # Normalized translation confidence score (between 0 and 1, higher is better)
    primary_emotion: Optional[GoEmotion] = None                   # One of the 27 + NEUTRAL GoEmotions emotions
    primary_emotion_valence: Optional[GoEmotionValence] = None    # POSITIVE, NEGATIVE, or AMBIGUOUS
    embedding: Optional[np.ndarray] = None                        # Text embedding of length "embedding_length"
    entities: Optional[List[Dict]] = None                         # List of entity dicts w/ start & end offsets, entity type, label, and score 

    model_config = ConfigDict(arbitrary_types_allowed=True)       # To allow numpy types (Pydantic v2)

    @field_validator('embedding')
    def validate_embedding(cls, v):
        if v is None:
            return v
        if v.dtype != np.float64:
            raise ValueError('Embedding must contain floats')
        if v.ndim != 1:
            raise ValueError('Embedding must be 1-dimensional')
        return v