"""
Pydantic Models
Request and response models for the API
"""
from typing import List, Optional
from pydantic import BaseModel, Field, validator


class GenerateRequest(BaseModel):
    """Request model for audio generation"""
    
    query: str = Field(
        ..., 
        description="Text description of the sound or music to generate",
        min_length=1,
        max_length=500,
        example="peaceful rain on leaves"
    )
    
    audio_type: str = Field(
        default="auto",
        description="Type of audio: 'auto', 'sfx', or 'music'",
        pattern="^(auto|sfx|music)$"
    )
    
    duration: float = Field(
        default=30.0,
        description="Duration in seconds (5-60)",
        ge=5.0,
        le=60.0,
        example=30.0
    )
    
    top_k: int = Field(
        default=5,
        description="Number of similar sounds to retrieve (1-10)",
        ge=1,
        le=10,
        example=5
    )
    
    @validator('query')
    def query_not_empty(cls, v):
        """Validate that query is not just whitespace"""
        if not v.strip():
            raise ValueError('Query cannot be empty or whitespace')
        return v.strip()
    
    class Config:
        schema_extra = {
            "example": {
                "query": "peaceful rain on leaves",
                "audio_type": "auto",
                "duration": 30.0,
                "top_k": 5
            }
        }


class SoundMatch(BaseModel):
    """Model for a matching sound from vector search"""
    
    rank: int = Field(description="Rank of the match (1-based)")
    id: str = Field(description="Unique identifier of the sound")
    score: float = Field(description="Similarity score (0-1)")
    description: str = Field(description="Description of the sound")
    tags: List[str] = Field(description="Tags associated with the sound")
    
    class Config:
        schema_extra = {
            "example": {
                "rank": 1,
                "id": "1",
                "score": 0.95,
                "description": "Dark suspenseful music with deep bass",
                "tags": ["music", "scary", "dark", "suspense"]
            }
        }


class GenerateResponse(BaseModel):
    """Response model for successful audio generation"""
    
    success: bool = Field(default=True, description="Whether the generation was successful")
    query: str = Field(description="Original user query")
    audio_type: str = Field(description="Detected or specified audio type")
    optimized_prompt: str = Field(description="The optimized prompt used for generation")
    audio_url: Optional[str] = Field(description="URL or path to the generated audio file")
    duration: float = Field(description="Duration of the generated audio in seconds")
    matches: List[SoundMatch] = Field(description="List of matching sounds from vector search")
    processing_time: float = Field(description="Total processing time in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "query": "peaceful rain on leaves",
                "audio_type": "sfx",
                "optimized_prompt": "Generate sound effect: peaceful rain...",
                "audio_url": "/outputs/audio_1234567890.mp3",
                "duration": 30.0,
                "matches": [],
                "processing_time": 15.5
            }
        }


class ErrorResponse(BaseModel):
    """Response model for errors"""
    
    success: bool = Field(default=False)
    error: str = Field(description="Error message")
    error_code: str = Field(description="Error code for debugging")
    details: Optional[str] = Field(description="Additional error details")
    
    class Config:
        schema_extra = {
            "example": {
                "success": False,
                "error": "Failed to generate audio",
                "error_code": "AUDIO_GENERATION_ERROR",
                "details": "ElevenLabs API returned error: Invalid API key"
            }
        }


class HealthResponse(BaseModel):
    """Health check response"""
    
    status: str = Field(default="healthy")
    version: str = Field(default="1.0.0")
    timestamp: str
    services: dict
