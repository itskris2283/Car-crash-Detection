"""
Pydantic models for request/response validation in the car accident detector API.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class UploadRequest(BaseModel):
    """Request parameters for video upload"""
    conf: float = Field(default=0.5, ge=0.0, le=1.0, description="Confidence threshold for car detection")
    downsample_n: int = Field(default=1, ge=1, description="Process every Nth frame")
    enable_tracking: bool = Field(default=True, description="Enable car tracking across frames")
    email: Optional[str] = Field(default=None, description="Email to send alerts to")


class UploadResponse(BaseModel):
    """Response from video upload endpoint"""
    job_id: str
    message: str
    status: str = "started"


class JobStatusResponse(BaseModel):
    """Response from job status endpoint"""
    job_id: str
    status: str  # "started", "processing", "completed", "failed"
    progress: float = Field(ge=0.0, le=1.0)
    current_frame: int = 0
    total_frames: int = 0
    message: Optional[str] = None


class CarColorInfo(BaseModel):
    """Model for car color information"""
    color: str
    rgb: List[int] = Field(min_items=3, max_items=3, description="RGB color values")
    confidence: float = Field(ge=0.0, le=1.0, description="Color detection confidence")
    bbox_area: int = Field(default=0, description="Bounding box area")


class EventModel(BaseModel):
    """Model for accident event data"""
    event_id: str
    job_id: str
    timestamp: float
    impact_frame: int
    involved_tracks: List[int]
    iou: float
    reason: str
    confidence: float
    snapshot_path: Optional[str] = None
    gif_path: Optional[str] = None
    car_colors: Optional[Dict[int, CarColorInfo]] = Field(default=None, description="Color info for involved cars by track ID")


class ColorStatistics(BaseModel):
    """Model for color statistics in video analysis"""
    total_cars: int
    color_counts: Dict[str, int]
    color_percentages: Dict[str, float]
    most_common_color: str


class ResultResponse(BaseModel):
    """Response from result endpoint"""
    job_id: str
    status: str
    annotated_video_path: Optional[str] = None
    events: List[EventModel] = []
    total_cars_detected: int = 0
    total_events: int = 0
    processing_time: Optional[float] = None
    color_statistics: Optional[ColorStatistics] = Field(default=None, description="Color distribution statistics")


class ChatRequest(BaseModel):
    """Request for chatbot endpoint"""
    question: str = Field(min_length=1, description="Question about the video analysis")


class ChatResponse(BaseModel):
    """Response from chatbot endpoint"""
    answer: str
    refs: List[str] = []  # List of thumbnail/image URLs
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DetectionBox(BaseModel):
    """Model for a single car detection"""
    xyxy: List[float] = Field(min_items=4, max_items=4, description="Bounding box [x1, y1, x2, y2]")
    conf: float = Field(ge=0.0, le=1.0, description="Detection confidence")
    cls: int = Field(default=3, description="COCO class ID (3 for car)")
    track_id: Optional[int] = None
    color_info: Optional[CarColorInfo] = Field(default=None, description="Car color information")