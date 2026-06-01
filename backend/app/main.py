"""
FastAPI main application for car accident detection system.
Provides endpoints for video upload, processing status, results, and chatbot.
"""
import os
import json
import logging
from datetime import datetime
from typing import List, Optional, Dict
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pymongo import MongoClient
from dotenv import load_dotenv

from models import (
    UploadResponse, JobStatusResponse, ResultResponse, 
    ChatRequest, ChatResponse, EventModel
)
import jobs, utils
from jobs import update_job_progress, get_job_progress

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Car Accident Detection API",
    description="API for detecting car accidents in CCTV footage",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration from environment
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
UPLOAD_DIR = "data/uploads"
JOBS_DIR = "data/jobs"

# SMTP configuration
SMTP_CONFIG = {
    "host": os.getenv("SMTP_HOST", ""),
    "port": os.getenv("SMTP_PORT", "465"),
    "user": os.getenv("SMTP_USER", ""),
    "pass": os.getenv("SMTP_PASS", "")
}

# Create directories
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(JOBS_DIR, exist_ok=True)

# Mount static files for serving videos and images
app.mount("/static", StaticFiles(directory=JOBS_DIR), name="static")


@app.on_event("startup")
async def startup_event():
    """Initialize database connection and collections."""
    logger.info("Starting Car Accident Detection API...")
    
    try:
        client = MongoClient(MONGO_URI)
        db = client.cctv_detector
        
        # Create indexes
        db.jobs.create_index("job_id", unique=True)
        db.events.create_index([("job_id", 1), ("timestamp", 1)])
        
        client.close()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.warning(f"Database connection failed (will continue without MongoDB): {e}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Car Accident Detection API",
        "version": "1.0.0"
    }


@app.post("/api/upload", response_model=UploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    processing_mode: str = Form("fast"),
    conf: float = Form(0.4),
    downsample_n: int = Form(3),
    max_side: int = Form(640),
    enable_tracking: bool = Form(True),
    enable_colors: bool = Form(True),
    email: Optional[str] = Form(None)
):
    """
    Upload video file and start processing with speed optimizations.
    
    Args:
        file: Video file to process
        processing_mode: Processing speed mode ("ultra_fast", "fast", "balanced", "quality")
        conf: Confidence threshold for car detection (0.0-1.0)
        downsample_n: Process every Nth frame (higher = faster)
        max_side: Maximum resolution for processing (lower = faster)
        enable_tracking: Enable car tracking across frames
        enable_colors: Enable color detection (slower but more features)
        email: Email address for accident alerts
        
    Returns:
        Upload response with job_id
    """
    try:
        # Validate file type
        if not file.content_type.startswith("video/"):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        # Apply processing mode optimizations
        if processing_mode == "ultra_fast":
            downsample_n = max(downsample_n, 10)  # At least every 10th frame
            max_side = min(max_side, 320)         # Max 320px
            enable_tracking = False               # Disable for speed
            enable_colors = False                 # Disable for speed
            conf = min(conf, 0.3)                # Lower confidence for speed
        elif processing_mode == "fast":
            downsample_n = max(downsample_n, 5)   # At least every 5th frame
            max_side = min(max_side, 480)         # Max 480px
            conf = min(conf, 0.4)                # Slightly lower confidence
        elif processing_mode == "balanced":
            downsample_n = max(downsample_n, 2)   # At least every 2nd frame
            max_side = min(max_side, 640)         # Max 640px
        # "quality" mode uses user settings as-is
        
        # Generate job ID
        job_id = utils.generate_job_id()
        
        # Save uploaded file
        filename = utils.sanitize_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{filename}")
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"File uploaded: {file_path} ({len(content)} bytes)")
        
        # Store job in MongoDB
        client = MongoClient(MONGO_URI)
        db = client.cctv_detector
        
        job_doc = {
            "job_id": job_id,
            "filename": filename,
            "file_path": file_path,
            "status": "started",
            "params": {
                "processing_mode": processing_mode,
                "conf": conf,
                "downsample_n": downsample_n,
                "max_side": max_side,
                "enable_tracking": enable_tracking,
                "enable_colors": enable_colors,
                "email": email
            },
            "created_at": datetime.now(),
            "progress": 0.0
        }
        
        db.jobs.insert_one(job_doc)
        client.close()
        
        # Prepare processing parameters
        params = {
            "processing_mode": processing_mode,
            "conf": conf,
            "downsample_n": downsample_n,
            "max_side": max_side,
            "enable_tracking": enable_tracking,
            "enable_colors": enable_colors,
            "batch_size": 8,  # For batch processing
            "email": email,
            "decel_thresh": float(os.getenv("DECELERATION_THRESHOLD", -5.0)),
            "iou_threshold": float(os.getenv("IOU_THRESHOLD", 0.25)),
            "device": os.getenv("DEVICE", "auto")
        }
        
        # Start background processing - use ultra-fast for ultra_fast mode
        if processing_mode == "ultra_fast":
            background_tasks.add_task(
                jobs.process_video_ultra_fast,
                job_id=job_id,
                input_path=file_path,
                params=params,
                progress_callback=update_job_progress,
                mongo_uri=MONGO_URI,
                smtp_config=SMTP_CONFIG if all(SMTP_CONFIG.values()) else None
            )
        else:
            background_tasks.add_task(
                jobs.process_video,
                job_id=job_id,
                input_path=file_path,
                params=params,
                progress_callback=update_job_progress,
                mongo_uri=MONGO_URI,
            smtp_config=SMTP_CONFIG if all(SMTP_CONFIG.values()) else None
        )
        
        return UploadResponse(
            job_id=job_id,
            message="Video uploaded successfully. Processing started.",
            status="started"
        )
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get processing status for a job.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Job status information
    """
    try:
        # Check in-memory progress first
        progress_data = get_job_progress(job_id)
        
        if progress_data:
            return JobStatusResponse(
                job_id=job_id,
                status=progress_data.get("status", "processing"),
                progress=progress_data.get("progress", 0.0),
                current_frame=progress_data.get("current_frame", 0),
                total_frames=progress_data.get("total_frames", 0),
                message=progress_data.get("message")
            )
        
        # Fall back to MongoDB
        client = MongoClient(MONGO_URI)
        db = client.cctv_detector
        
        job = db.jobs.find_one({"job_id": job_id})
        client.close()
        
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        return JobStatusResponse(
            job_id=job_id,
            status=job.get("status", "unknown"),
            progress=job.get("progress", 0.0),
            current_frame=0,
            total_frames=0,
            message=job.get("error") if job.get("status") == "failed" else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/result/{job_id}", response_model=ResultResponse)
async def get_job_result(job_id: str):
    """
    Get processing results for a completed job.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Job results with events and video path
    """
    try:
        client = MongoClient(MONGO_URI)
        db = client.cctv_detector
        
        job = db.jobs.find_one({"job_id": job_id})
        
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        if job["status"] != "completed":
            raise HTTPException(
                status_code=400, 
                detail=f"Job not completed. Status: {job['status']}"
            )
        
        # Get events for this job
        events = list(db.events.find({"job_id": job_id}))
        
        # Convert events to response format
        event_models = []
        for event in events:
            # Convert car_colors to proper format
            car_colors_response = {}
            if "car_colors" in event:
                for track_id, color_info in event["car_colors"].items():
                    car_colors_response[int(track_id)] = {
                        "color": color_info.get("color", "unknown"),
                        "rgb": color_info.get("rgb", [128, 128, 128]),
                        "confidence": color_info.get("confidence", 0.0),
                        "bbox_area": color_info.get("bbox_area", 0)
                    }
            
            event_model = EventModel(
                event_id=event["event_id"],
                job_id=event["job_id"],
                timestamp=event["timestamp"],
                impact_frame=event["impact_frame"],
                involved_tracks=event["involved_tracks"],
                iou=event["iou"],
                reason=event["reason"],
                confidence=event["confidence"],
                snapshot_path=event.get("snapshot_path"),
                gif_path=event.get("gif_path"),
                car_colors=car_colors_response if car_colors_response else None
            )
            event_models.append(event_model)
        
        client.close()
        
        # Get video path for serving
        result = job.get("result", {})
        video_path = result.get("annotated_video_path")
        
        if video_path:
            # Convert to static URL
            relative_path = os.path.relpath(video_path, JOBS_DIR)
            video_url = f"/static/{relative_path.replace(os.sep, '/')}"
        else:
            video_url = None
        
        return ResultResponse(
            job_id=job_id,
            status=job["status"],
            annotated_video_path=video_url,
            events=event_models,
            total_cars_detected=result.get("total_cars_detected", 0),
            total_events=len(event_models),
            processing_time=result.get("processing_time"),
            color_statistics=result.get("color_statistics")
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Result fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/{job_id}", response_model=ChatResponse)
async def chat_about_job(job_id: str, request: ChatRequest):
    """
    Chat interface for asking questions about job results.
    
    Args:
        job_id: Job identifier
        request: Chat request with question
        
    Returns:
        Chat response with answer and references
    """
    try:
        client = MongoClient(MONGO_URI)
        db = client.cctv_detector
        
        job = db.jobs.find_one({"job_id": job_id})
        
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Get events for this job
        events = list(db.events.find({"job_id": job_id}))
        
        # Get job result for color statistics
        job_result = job.get("result", {})
        
        client.close()
        
        # Simple rule-based chatbot
        question = request.question.lower()
        answer, refs, confidence = _process_chat_question(question, events, job, job_result)
        
        return ChatResponse(
            answer=answer,
            refs=refs,
            confidence=confidence
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/thumbnail/{job_id}/{filename}")
async def get_thumbnail(job_id: str, filename: str):
    """
    Serve thumbnail images for events.
    
    Args:
        job_id: Job identifier
        filename: Image filename
        
    Returns:
        Image file
    """
    try:
        file_path = os.path.join(JOBS_DIR, job_id, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        
        return FileResponse(file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Thumbnail serve failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _process_chat_question(question: str, events: List[Dict], job: Dict, job_result: Dict = None) -> tuple:
    """
    Process chat question using rule-based approach with color support.
    
    Args:
        question: User question (lowercase)
        events: List of accident events
        job: Job document
        job_result: Job result with color statistics
        
    Returns:
        Tuple of (answer, refs, confidence)
    """
    refs = []
    confidence = 0.8
    
    # Color-related queries
    if any(color in question for color in ['red', 'blue', 'white', 'black', 'silver', 'green', 'yellow', 'orange', 'brown', 'purple', 'gray']):
        return _handle_color_questions(question, events, job, job_result)
    
    elif "color" in question:
        if "most common" in question or "popular" in question:
            color_stats = job_result.get("color_statistics", {}) if job_result else {}
            most_common = color_stats.get("most_common_color", "none")
            if most_common != "none":
                answer = f"The most common car color detected was {most_common}."
                color_counts = color_stats.get("color_counts", {})
                if color_counts:
                    count_text = []
                    for color, count in sorted(color_counts.items(), key=lambda x: x[1], reverse=True):
                        count_text.append(f"{color}: {count} cars")
                    answer += f" Color breakdown: {', '.join(count_text)}"
            else:
                answer = "No color information is available for this video."
            confidence = 1.0
        
        elif "how many" in question and "different" in question:
            color_stats = job_result.get("color_statistics", {}) if job_result else {}
            color_counts = color_stats.get("color_counts", {})
            num_colors = len(color_counts)
            answer = f"I detected {num_colors} different car colors in this video."
            if color_counts:
                colors = list(color_counts.keys())
                answer += f" The colors were: {', '.join(colors)}."
            confidence = 1.0
        
        else:
            color_stats = job_result.get("color_statistics", {}) if job_result else {}
            if color_stats:
                total_cars = color_stats.get("total_cars", 0)
                color_counts = color_stats.get("color_counts", {})
                answer = f"Color analysis detected {total_cars} cars total. "
                if color_counts:
                    sorted_colors = sorted(color_counts.items(), key=lambda x: x[1], reverse=True)
                    color_list = [f"{color} ({count})" for color, count in sorted_colors]
                    answer += f"Colors found: {', '.join(color_list)}."
                else:
                    answer += "No specific colors could be identified."
            else:
                answer = "No color analysis data is available for this video."
            confidence = 0.9
    
    elif "when" in question and ("crash" in question or "accident" in question):
        if events:
            event = events[-1]  # Latest event
            timestamp = event.get("timestamp", 0)
            answer = f"The most recent accident was detected at {timestamp:.2f} seconds into the video."
            
            # Add color information if available
            car_colors = event.get("car_colors", {})
            if car_colors:
                color_info = []
                for track_id_str, color_data in car_colors.items():
                    color_name = color_data.get("color", "unknown")
                    confidence_val = color_data.get("confidence", 0) * 100
                    color_info.append(f"Car-{track_id_str} ({color_name}, {confidence_val:.0f}% confident)")
                if color_info:
                    answer += f" Involved vehicles: {', '.join(color_info)}."
            
            # Add thumbnail reference if available
            if event.get("snapshot_path"):
                refs.append(f"/api/thumbnail/{job['job_id']}/{os.path.basename(event['snapshot_path'])}")
        else:
            answer = "No accidents were detected in this video."
            confidence = 1.0
    
    elif "how many" in question and "car" in question:
        result = job.get("result", {})
        total_cars = result.get("total_cars_detected", 0)
        if "involved" in question or "accident" in question:
            if events:
                involved = set()
                for event in events:
                    involved.update(event.get("involved_tracks", []))
                answer = f"{len(involved)} cars were involved in accidents."
            else:
                answer = "No cars were involved in accidents."
        else:
            answer = f"{total_cars} cars were detected in total."
        confidence = 1.0
    
    elif "list" in question and "event" in question:
        if events:
            event_list = []
            for i, event in enumerate(events, 1):
                timestamp = event.get("timestamp", 0)
                tracks = len(event.get("involved_tracks", []))
                event_list.append(f"{i}. Accident at {timestamp:.2f}s involving {tracks} cars")
            answer = "Detected events:\n" + "\n".join(event_list)
            
            # Add thumbnail references
            for event in events:
                if event.get("snapshot_path"):
                    refs.append(f"/api/thumbnail/{job['job_id']}/{os.path.basename(event['snapshot_path'])}")
        else:
            answer = "No accident events were detected."
        confidence = 0.9
    
    elif "show" in question and "frame" in question:
        # Try to extract time from question
        import re
        time_match = re.search(r'(\d+(?:\.\d+)?)', question)
        if time_match and events:
            requested_time = float(time_match.group(1))
            closest_event = min(events, key=lambda e: abs(e.get("timestamp", 0) - requested_time))
            answer = f"Showing frame closest to {requested_time}s (accident at {closest_event.get('timestamp', 0):.2f}s)"
            
            if closest_event.get("snapshot_path"):
                refs.append(f"/api/thumbnail/{job['job_id']}/{os.path.basename(closest_event['snapshot_path'])}")
        else:
            answer = "Please specify a time in seconds, e.g., 'show frame around 30 seconds'"
        confidence = 0.7
    
    else:
        # Default response
        result = job.get("result", {})
        total_cars = result.get("total_cars_detected", 0)
        total_events = len(events)
        
        answer = f"This video analysis detected {total_cars} cars and {total_events} accident events. " \
                f"You can ask me about: when accidents happened, how many cars were involved, " \
                f"or ask me to list all events."
        confidence = 0.5
    
    return answer, refs, confidence


def _handle_color_questions(question: str, events: List[Dict], job: Dict, job_result: Dict) -> tuple:
    """Handle color-specific questions."""
    refs = []
    confidence = 0.8
    
    # Extract color from question
    colors = ['red', 'blue', 'white', 'black', 'silver', 'green', 'yellow', 'orange', 'brown', 'purple', 'gray']
    mentioned_color = None
    for color in colors:
        if color in question:
            mentioned_color = color
            break
    
    if not mentioned_color:
        return "I couldn't identify which color you're asking about.", [], 0.5
    
    # Check for accidents involving specific colors
    if "accident" in question or "crash" in question:
        color_accidents = []
        for event in events:
            car_colors = event.get("car_colors", {})
            for track_id_str, color_data in car_colors.items():
                if color_data.get("color") == mentioned_color:
                    timestamp = event.get("timestamp", 0)
                    confidence_val = color_data.get("confidence", 0) * 100
                    color_accidents.append({
                        "timestamp": timestamp,
                        "track_id": track_id_str,
                        "confidence": confidence_val,
                        "event": event
                    })
                    # Add thumbnail reference
                    if event.get("snapshot_path"):
                        refs.append(f"/api/thumbnail/{job['job_id']}/{os.path.basename(event['snapshot_path'])}")
        
        if color_accidents:
            if len(color_accidents) == 1:
                acc = color_accidents[0]
                answer = f"Yes, a {mentioned_color} car (Car-{acc['track_id']}) was involved in an accident at {acc['timestamp']:.2f} seconds. Color detection confidence: {acc['confidence']:.0f}%."
            else:
                timestamps = [f"{acc['timestamp']:.2f}s" for acc in color_accidents]
                answer = f"Yes, {mentioned_color} cars were involved in {len(color_accidents)} accidents at: {', '.join(timestamps)}."
        else:
            answer = f"No {mentioned_color} cars were involved in accidents in this video."
        confidence = 0.9
    
    # Check how many cars of a specific color
    elif "how many" in question:
        color_stats = job_result.get("color_statistics", {}) if job_result else {}
        color_counts = color_stats.get("color_counts", {})
        count = color_counts.get(mentioned_color, 0)
        
        if count > 0:
            total_cars = color_stats.get("total_cars", 0)
            percentage = (count / total_cars) * 100 if total_cars > 0 else 0
            answer = f"I detected {count} {mentioned_color} car{'s' if count != 1 else ''} in this video ({percentage:.1f}% of all cars)."
        else:
            answer = f"No {mentioned_color} cars were detected in this video."
        confidence = 1.0
    
    # Show/find specific color cars
    elif "show" in question or "find" in question:
        color_stats = job_result.get("color_statistics", {}) if job_result else {}
        color_counts = color_stats.get("color_counts", {})
        count = color_counts.get(mentioned_color, 0)
        
        if count > 0:
            answer = f"Found {count} {mentioned_color} car{'s' if count != 1 else ''} in the video. "
            answer += "Check the annotated video to see them highlighted with their track IDs."
            
            # If there were accidents involving this color, mention them
            color_accidents = 0
            for event in events:
                car_colors = event.get("car_colors", {})
                for color_data in car_colors.values():
                    if color_data.get("color") == mentioned_color:
                        color_accidents += 1
                        break
            
            if color_accidents > 0:
                answer += f" {color_accidents} of these {mentioned_color} cars were involved in accidents."
        else:
            answer = f"No {mentioned_color} cars were found in this video."
        confidence = 0.9
    
    else:
        # General color question
        color_stats = job_result.get("color_statistics", {}) if job_result else {}
        color_counts = color_stats.get("color_counts", {})
        count = color_counts.get(mentioned_color, 0)
        
        if count > 0:
            answer = f"I found {count} {mentioned_color} car{'s' if count != 1 else ''} in this video."
        else:
            answer = f"No {mentioned_color} cars were detected in this video."
        confidence = 0.8
    
    return answer, refs, confidence


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )