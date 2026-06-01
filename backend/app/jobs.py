"""
Background job processing for video analysis and accident detection.
Handles the complete pipeline from video upload to annotated output.
"""
import os
import json
import time
import logging
from typing import Dict, Callable, Optional
import cv2
import numpy as np
from datetime import datetime
from pymongo import MongoClient

import detector, tracker, accident, video_io, emailer, utils, color_detector
from models import EventModel

logger = logging.getLogger(__name__)

# Global storage for job progress (in-memory for MVP)
JOB_PROGRESS = {}


def process_video(
    job_id: str,
    input_path: str,
    params: Dict,
    progress_callback: Callable,
    mongo_uri: str,
    smtp_config: Optional[Dict] = None
) -> Dict:
    """
    Process video for car detection, tracking, and accident analysis.
    
    Args:
        job_id: Unique job identifier
        input_path: Path to input video file
        params: Processing parameters from upload request
        progress_callback: Function to call with progress updates
        mongo_uri: MongoDB connection string
        smtp_config: SMTP configuration for email alerts
        
    Returns:
        Processing result dictionary
    """
    logger.info(f"Starting video processing for job {job_id}")
    
    # Initialize MongoDB connection
    client = MongoClient(mongo_uri)
    db = client.cctv_detector
    jobs_collection = db.jobs
    events_collection = db.events
    
    # Create job folder
    job_folder = f"data/jobs/{job_id}"
    os.makedirs(job_folder, exist_ok=True)
    
    result = {
        "job_id": job_id,
        "status": "processing",
        "annotated_video_path": None,
        "events": [],
        "total_cars_detected": 0,
        "processing_time": 0
    }
    
    start_time = time.time()
    
    try:
        # Get video info
        video_info = video_io.get_video_info(input_path)
        total_frames = video_info["total_frames"]
        fps = video_info["fps"]
        size = (video_info["width"], video_info["height"])
        
        logger.info(f"Video info: {total_frames} frames, {fps} FPS, {size}")
        
        # Load detection model
        progress_callback(job_id, {
            "status": "processing",
            "progress": 0.05,
            "message": "Loading AI model..."
        })
        
        device = params.get("device", "auto")
        model = detector.load_model(device)
        
        # Initialize color detector
        progress_callback(job_id, {
            "status": "processing",
            "progress": 0.07,
            "message": "Initializing color detector..."
        })
        car_color_detector = color_detector.CarColorDetector()
        
        # Mark job as processing in MongoDB so frontend that polls DB knows state
        try:
            jobs_collection.update_one(
                {"job_id": job_id},
                {"$set": {"status": "processing", "progress": 0.05, "started_at": datetime.now()}}
            )
        except Exception:
            # Non-fatal: keep going even if DB update fails
            logger.debug("Could not update job status to processing in DB")
        
        # Initialize tracker if enabled
        enable_tracking = params.get("enable_tracking", True)
        car_tracker = None
        if enable_tracking:
            car_tracker = tracker.SimpleTracker(
                max_lost=5,
                iou_threshold=0.3
            )
        
        # Initialize frame buffer for output video
        frame_buffer = video_io.FrameBuffer(max_size=50)
        
        # Processing parameters
        conf_threshold = params.get("conf", 0.5)
        downsample_n = params.get("downsample_n", 1)
        decel_thresh = params.get("decel_thresh", -5.0)
        iou_threshold = params.get("iou_threshold", 0.25)
        
        # Counters and data storage
        processed_frames = 0
        total_detections = 0
        car_ids_seen = set()
        events = []
        all_car_colors = {}  # track_id -> color_info
        
        # CSV data for detections
        detection_data = []
        
        # Process video frames
        frames_generator = video_io.read_frames(input_path, every_n=downsample_n)
        adjusted_total_frames = total_frames // downsample_n
        
        for frame_idx, timestamp, frame in frames_generator:
            # Optionally resize frame for faster inference (maintain aspect ratio)
            max_side = params.get("max_side", 800)
            h, w = frame.shape[:2]
            scale = 1.0
            if max(h, w) > max_side:
                scale = max_side / float(max(h, w))
                new_w = int(w * scale)
                new_h = int(h * scale)
                small_frame = cv2.resize(frame, (new_w, new_h))
            else:
                small_frame = frame
            
            # Detect cars in frame (use resized frame for speed)
            # Detect cars in frame
            try:
                detections = detector.detect_frame(
                    model, small_frame, conf_threshold, device
                )
                
                # Add color detection for each detection
                for detection in detections:
                    try:
                        color_info = car_color_detector.detect_car_color(small_frame, detection["xyxy"])
                        detection["color"] = color_info["color"]
                        detection["color_confidence"] = color_info["confidence"]
                        detection["color_rgb"] = color_info["rgb"]
                    except Exception as color_exc:
                        logger.debug(f"Color detection failed: {color_exc}")
                        detection["color"] = "unknown"
                        detection["color_confidence"] = 0.0
                        detection["color_rgb"] = [128, 128, 128]
                
            except Exception as det_exc:
                logger.error(f"Detection failed on frame {frame_idx}: {det_exc}")
                detections = []
            
            total_detections += len(detections)
            
            # Update tracker if enabled
            if enable_tracking and car_tracker:
                detections = car_tracker.update(detections, frame_idx, timestamp)
                
                # Track unique car IDs and their colors
                for det in detections:
                    if "track_id" in det:
                        track_id = det["track_id"]
                        car_ids_seen.add(track_id)
                        
                        # Store color info for this track (update with latest detection)
                        if det.get("color") != "unknown":
                            all_car_colors[str(track_id)] = {
                                "color": det["color"],
                                "rgb": det["color_rgb"],
                                "confidence": float(det["color_confidence"]),  # Ensure native Python float
                                "bbox_area": int((det["xyxy"][2] - det["xyxy"][0]) * (det["xyxy"][3] - det["xyxy"][1]))  # Ensure native Python int
                            }
                
                # Check for accidents
                frame_events = accident.detect_accidents(
                    car_tracker,
                    frame_idx,
                    iou_threshold=iou_threshold,
                    decel_thresh=decel_thresh
                )
                
                # Process any detected accidents
                for event in frame_events:
                    event["job_id"] = job_id
                    
                    # Add color information for involved cars
                    event_car_colors = {}
                    for track_id in event.get("involved_tracks", []):
                        str_track_id = str(track_id)
                        if str_track_id in all_car_colors:
                            # Convert track_id to string for MongoDB compatibility
                            # Also convert numpy types to native Python types
                            color_info = all_car_colors[str_track_id].copy()
                            # Convert numpy float64 to regular float
                            if hasattr(color_info.get("confidence"), 'item'):
                                color_info["confidence"] = float(color_info["confidence"])
                            event_car_colors[str_track_id] = color_info
                    event["car_colors"] = event_car_colors
                    
                    events.append(event)
                    
                    # Save snapshot and GIF for accident
                    _save_accident_media(
                        event, frame, frame_buffer.get_frames()[-10:],
                        job_folder, fps
                    )
                    
                    # Send email alert if configured
                    if smtp_config and params.get("email"):
                        _send_accident_email(
                            smtp_config, params["email"], event,
                            job_id, os.path.basename(input_path),
                            len(car_ids_seen)
                        )
                    
                    # Save event to MongoDB
                    event_doc = dict(event)
                    event_doc["created_at"] = datetime.now()
                    # Clean the event document for MongoDB compatibility
                    event_doc = _clean_for_mongodb(event_doc)
                    events_collection.insert_one(event_doc)
                    
                    logger.warning(f"Accident detected at frame {frame_idx}")
            
            # If we resized for detection, annotate on the resized frame and store that.
            annotated_frame = _annotate_frame(small_frame, detections)
            frame_buffer.add_frame(annotated_frame)
            
            # Save detection data
            for det in detections:
                detection_data.append({
                    "frame_idx": frame_idx,
                    "timestamp": timestamp,
                    "track_id": det.get("track_id", -1),
                    "bbox": det["xyxy"],
                    "confidence": det["conf"],
                    "color": det.get("color", "unknown"),
                    "color_confidence": det.get("color_confidence", 0.0),
                    "color_rgb": det.get("color_rgb", [128, 128, 128])
                })
            
            processed_frames += 1
            
            # Update progress
            progress = 0.1 + (processed_frames / adjusted_total_frames) * 0.8
            progress_payload = {
                "status": "processing",
                "progress": progress,
                "current_frame": processed_frames,
                "total_frames": adjusted_total_frames,
                "message": f"Processing frame {processed_frames}/{adjusted_total_frames}"
            }
            progress_callback(job_id, progress_payload)
            # Also persist progress to MongoDB so other processes can see it
            try:
                jobs_collection.update_one({"job_id": job_id}, {"$set": {"progress": progress, "last_message": progress_payload.get("message")}})
            except Exception:
                logger.debug("Could not persist progress to DB")
        
        # Write annotated video
        progress_callback(job_id, {
            "status": "processing",
            "progress": 0.9,
            "message": "Saving annotated video..."
        })
        
        output_video_path = os.path.join(job_folder, "annotated.mp4")
        # Determine output size from buffered frames (they may be resized for speed)
        buffered = frame_buffer.get_frames()
        if buffered:
            out_h, out_w = buffered[0].shape[:2]
            out_size = (out_w, out_h)
        else:
            out_size = size

        video_io.write_video(
            buffered,
            output_video_path,
            int(fps),
            out_size
        )
        
        # Save detection CSV
        _save_detection_csv(detection_data, os.path.join(job_folder, "detections.csv"))
        
        # Save events JSON
        _save_events_json(events, os.path.join(job_folder, "events.json"))
        
        # Generate color statistics
        color_stats = car_color_detector.get_color_statistics([
            {"color": info["color"]} for info in all_car_colors.values()
        ])
        _save_color_statistics(color_stats, os.path.join(job_folder, "color_stats.json"))
        
        # Update result
        processing_time = time.time() - start_time
        result.update({
            "status": "completed",
            "annotated_video_path": output_video_path,
            "events": events,
            "total_cars_detected": len(car_ids_seen) if enable_tracking else total_detections,
            "processing_time": processing_time,
            "color_statistics": color_stats,
            "car_colors": all_car_colors
        })
        
        # Update job in MongoDB
        cleaned_result = _clean_for_mongodb(result)
        jobs_collection.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "completed",
                    "result": cleaned_result,
                    "completed_at": datetime.now(),
                    "processing_time": processing_time
                }
            }
        )
        
        progress_callback(job_id, {
            "status": "completed",
            "progress": 1.0,
            "message": f"Processing completed. Found {len(events)} accidents."
        })
        
        logger.info(f"Video processing completed for job {job_id}: {len(events)} accidents detected")
        
    except Exception as e:
        logger.error(f"Error processing video for job {job_id}: {e}")
        
        result.update({
            "status": "failed",
            "error": str(e)
        })
        
        # Update job status in MongoDB
        jobs_collection.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "failed",
                    "error": str(e),
                    "completed_at": datetime.now()
                }
            }
        )
        
        progress_callback(job_id, {
            "status": "failed",
            "progress": 0.0,
            "message": f"Processing failed: {str(e)}"
        })
    
    finally:
        client.close()
    
    return result


def _annotate_frame(frame: np.ndarray, detections: list) -> np.ndarray:
    """Annotate frame with detection boxes, track IDs, and colors."""
    annotated = frame.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        conf = det["conf"]
        
        # Get color for track
        if "track_id" in det:
            color = utils.color_by_id(det["track_id"])
            car_color = det.get("color", "unknown")
            color_conf = det.get("color_confidence", 0.0)
            label = f"Car-{det['track_id']} {conf:.2f} ({car_color} {color_conf:.1f})"
        else:
            color = (0, 255, 0)  # Green for detections without tracking
            car_color = det.get("color", "unknown")
            color_conf = det.get("color_confidence", 0.0)
            label = f"Car {conf:.2f} ({car_color} {color_conf:.1f})"
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(
            annotated,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )
        
        # Draw small color indicator
        if det.get("color_rgb"):
            rgb = det["color_rgb"]
            bgr_color = (int(rgb[2]), int(rgb[1]), int(rgb[0]))  # Convert RGB to BGR
            cv2.circle(annotated, (x2 - 15, y1 + 15), 8, bgr_color, -1)
            cv2.circle(annotated, (x2 - 15, y1 + 15), 8, (255, 255, 255), 1)
    
    return annotated


def _save_accident_media(event: Dict, frame: np.ndarray, recent_frames: list, job_folder: str, fps: float):
    """Save snapshot and GIF for accident event."""
    try:
        # Save snapshot
        snapshot_filename = f"accident_{event['event_id']}_snapshot.jpg"
        snapshot_path = os.path.join(job_folder, snapshot_filename)
        video_io.save_snapshot(frame, snapshot_path)
        event["snapshot_path"] = snapshot_path
        
        # Save GIF animation if we have recent frames
        if recent_frames:
            gif_filename = f"accident_{event['event_id']}_animation.gif"
            gif_path = os.path.join(job_folder, gif_filename)
            video_io.save_gif(recent_frames, gif_path, fps=int(fps))
            event["gif_path"] = gif_path
            
    except Exception as e:
        logger.error(f"Failed to save accident media: {e}")


def _send_accident_email(smtp_config: Dict, email: str, event: Dict, job_id: str, filename: str, total_cars: int):
    """Send email alert for accident."""
    try:
        emailer.send_accident_alert(
            smtp_config,
            email,
            event,
            job_id,
            filename,
            event.get("snapshot_path"),
            event.get("gif_path"),
            total_cars
        )
    except Exception as e:
        logger.error(f"Failed to send accident email: {e}")


def process_video_ultra_fast(
    job_id: str,
    input_path: str,
    params: Dict,
    progress_callback: Callable,
    mongo_uri: str,
    smtp_config: Optional[Dict] = None
) -> Dict:
    """
    Ultra-fast video processing with aggressive optimizations for speed.
    
    Args:
        job_id: Unique job identifier
        input_path: Path to input video file
        params: Processing parameters (optimized for speed)
        progress_callback: Function to call with progress updates
        mongo_uri: MongoDB connection string
        smtp_config: SMTP configuration for email alerts
        
    Returns:
        Processing result dictionary
    """
    logger.info(f"Starting ULTRA-FAST video processing for job {job_id}")
    
    # Initialize MongoDB connection
    client = MongoClient(mongo_uri)
    db = client.cctv_detector
    jobs_collection = db.jobs
    
    # Create job folder
    job_folder = f"data/jobs/{job_id}"
    os.makedirs(job_folder, exist_ok=True)
    
    start_time = time.time()
    
    # ULTRA-FAST PARAMETERS - Aggressive optimization
    conf_threshold = max(params.get("conf", 0.25), 0.2)  # Lower confidence for speed
    downsample_n = max(params.get("downsample_n", 15), 10)  # Process every 10-15th frame
    max_side = min(params.get("max_side", 320), 400)  # Very small resolution
    enable_tracking = params.get("enable_tracking", False)  # Disabled by default
    enable_colors = params.get("enable_colors", False)  # Disabled by default
    batch_size = params.get("batch_size", 8)  # Large batches
    model_type = "ultra_fast"
    
    logger.info(f"ULTRA-FAST MODE: downsample={downsample_n}, max_side={max_side}, "
                f"tracking={enable_tracking}, colors={enable_colors}")
    
    result = {
        "job_id": job_id,
        "status": "processing",
        "annotated_video_path": None,
        "events": [],
        "total_cars_detected": 0,
        "processing_time": 0,
        "ultra_fast_mode": True
    }
    
    try:
        # Get video info
        video_info = video_io.get_video_info(input_path)
        total_frames = video_info["total_frames"]
        fps = video_info["fps"]
        size = (video_info["width"], video_info["height"])
        
        # Calculate frames to process
        frames_to_process = total_frames // downsample_n
        logger.info(f"Video info: {total_frames} total frames, processing every {downsample_n}th = {frames_to_process} frames")
        
        # Load ultra-fast model
        progress_callback(job_id, {
            "status": "processing",
            "progress": 0.05,
            "message": f"Loading ultra-fast model... ({frames_to_process} frames to process)"
        })
        
        device = params.get("device", "auto")
        model = detector.load_model(device, model_type="ultra_fast")
        
        # Skip color detector for speed unless explicitly enabled
        car_color_detector = None
        if enable_colors:
            car_color_detector = color_detector.CarColorDetector()
        
        # Initialize minimal tracker if enabled
        car_tracker = None
        if enable_tracking:
            car_tracker = tracker.SimpleTracker(max_lost=2, iou_threshold=0.3)
        
        # Mark job as processing in MongoDB
        try:
            jobs_collection.update_one(
                {"job_id": job_id},
                {"$set": {"status": "processing", "progress": 0.05, "started_at": datetime.now()}}
            )
        except Exception:
            logger.debug("Could not update job status in DB")
        
        # Initialize frame buffer for output video
        frame_buffer = video_io.FrameBuffer(max_size=30)  # Smaller buffer for speed
        
        # Counters and data storage
        processed_frames = 0
        total_detections = 0
        car_ids_seen = set()
        events = []
        all_car_colors = {}
        detection_data = []
        
        # ULTRA-FAST PROCESSING: Large batch processing
        frame_batch = []
        frame_indices = []
        frame_timestamps = []
        frame_originals = []
        
        logger.info("Starting ultra-fast frame processing...")
        
        # Process video frames in large batches
        frames_generator = video_io.read_frames(input_path, every_n=downsample_n)
        
        for frame_idx, timestamp, frame in frames_generator:
            # Immediate resize for speed
            h, w = frame.shape[:2]
            if max(h, w) > max_side:
                scale = max_side / float(max(h, w))
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            frame_batch.append(frame)
            frame_indices.append(frame_idx)
            frame_timestamps.append(timestamp)
            frame_originals.append(frame)
            
            # Process large batches for efficiency
            if len(frame_batch) >= batch_size:
                
                # Ultra-fast batch detection
                batch_detections = detector.detect_batch_fast(
                    model, frame_batch, conf_threshold, device, max_side
                )
                
                # Process each frame in the batch quickly
                for i, (detections, original_frame, curr_frame_idx, curr_timestamp) in enumerate(
                    zip(batch_detections, frame_originals, frame_indices, frame_timestamps)
                ):
                    
                    # Skip color detection for speed unless enabled
                    if enable_colors and car_color_detector:
                        for detection in detections:
                            try:
                                color_info = car_color_detector.detect_car_color(original_frame, detection['xyxy'])
                                detection['color'] = color_info['color']
                                detection['color_confidence'] = color_info['confidence']
                                detection['color_rgb'] = color_info.get('rgb', [128, 128, 128])
                            except:
                                detection['color'] = 'gray'
                                detection['color_confidence'] = 0.5
                                detection['color_rgb'] = [128, 128, 128]
                    else:
                        # Default values for speed
                        for detection in detections:
                            detection['color'] = 'detected'
                            detection['color_confidence'] = 0.5
                            detection['color_rgb'] = [0, 255, 0]
                    
                    # Minimal tracking if enabled
                    if car_tracker and enable_tracking:
                        tracked_detections = car_tracker.update(detections, curr_frame_idx, curr_timestamp)
                        
                        # Store minimal color info
                        for detection in tracked_detections:
                            if 'track_id' in detection:
                                track_id_str = str(detection['track_id'])
                                all_car_colors[track_id_str] = {
                                    'color': detection['color'],
                                    'rgb': detection['color_rgb'],
                                    'confidence': float(detection['color_confidence']),
                                    'bbox_area': int((detection['xyxy'][2] - detection['xyxy'][0]) * 
                                                   (detection['xyxy'][3] - detection['xyxy'][1]))
                                }
                                car_ids_seen.add(detection['track_id'])
                        
                        # Skip accident detection for ultra-fast mode
                        # Could enable with: if curr_frame_idx % 10 == 0:
                    else:
                        tracked_detections = detections
                    
                    # Count detections
                    total_detections += len(tracked_detections)
                    
                    # Ultra-fast annotation
                    annotated_frame = detector.draw_minimal_boxes(original_frame, tracked_detections)
                    frame_buffer.add_frame(annotated_frame, curr_frame_idx)
                    
                    # Save minimal detection data
                    for det in tracked_detections:
                        track_id = det.get('track_id', -1)
                        detection_data.append({
                            'frame': curr_frame_idx,
                            'timestamp': curr_timestamp,
                            'track_id': track_id,
                            'bbox': det['xyxy'],
                            'confidence': det['conf'],
                            'color': det.get('color', 'detected')
                        })
                    
                    processed_frames += 1
                    
                    # Update progress less frequently for speed
                    if processed_frames % 20 == 0:
                        progress = (processed_frames / frames_to_process) * 100
                        progress_callback(job_id, {
                            "status": "processing",
                            "progress": min(progress, 95),
                            "current_frame": processed_frames,
                            "total_frames": frames_to_process,
                            "message": f"Ultra-fast processing: {processed_frames}/{frames_to_process} frames"
                        })
                
                # Clear batch
                frame_batch = []
                frame_indices = []
                frame_timestamps = []
                frame_originals = []
        
        # Process any remaining frames
        if frame_batch:
            batch_detections = detector.detect_batch_fast(
                model, frame_batch, conf_threshold, device, max_side
            )
            for detections, frame in zip(batch_detections, frame_originals):
                annotated_frame = detector.draw_minimal_boxes(frame, detections)
                frame_buffer.add_frame(annotated_frame, processed_frames)
                total_detections += len(detections)
                processed_frames += 1
        
        logger.info(f"Ultra-fast processing completed: {processed_frames} frames, {total_detections} detections")
        
        # Quick video save
        progress_callback(job_id, {
            "status": "processing",
            "progress": 0.95,
            "message": "Saving ultra-fast video..."
        })
        
        output_video_path = os.path.join(job_folder, "annotated.mp4")
        buffered = frame_buffer.get_frames()
        if buffered:
            out_h, out_w = buffered[0].shape[:2]
            out_size = (out_w, out_h)
        else:
            out_size = (max_side, max_side)

        # Save with fast encoding
        video_io.write_video(
            buffered,
            output_video_path,
            max(int(fps / downsample_n), 1),  # Adjusted FPS
            out_size
        )
        
        # Save minimal data files
        _save_detection_csv(detection_data, os.path.join(job_folder, "detections.csv"))
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create minimal result
        result.update({
            "status": "completed",
            "annotated_video_path": output_video_path,
            "events": events,  # Empty for ultra-fast mode
            "total_cars_detected": len(car_ids_seen) if enable_tracking else total_detections,
            "processing_time": processing_time,
            "color_statistics": {
                "total_cars": len(car_ids_seen) if enable_tracking else total_detections,
                "color_counts": {"detected": total_detections},
                "color_percentages": {"detected": 100.0},
                "most_common_color": "detected"
            } if not enable_colors else (
                car_color_detector.get_color_statistics([all_car_colors[k] for k in all_car_colors]) 
                if car_color_detector and all_car_colors else {
                    "total_cars": 0,
                    "color_counts": {},
                    "color_percentages": {},
                    "most_common_color": "none"
                }
            ),
            "car_colors": all_car_colors
        })
        
        # Save result to MongoDB
        cleaned_result = _clean_for_mongodb(result)
        jobs_collection.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "completed",
                    "result": cleaned_result,
                    "completed_at": datetime.now(),
                    "processing_time": processing_time
                }
            }
        )
        
        progress_callback(job_id, {
            "status": "completed",
            "progress": 100,
            "message": f"Ultra-fast processing complete! {processed_frames} frames in {processing_time:.1f}s"
        })
        
        logger.info(f"Ultra-fast processing completed for job {job_id} in {processing_time:.2f} seconds")
        
        return result

    except Exception as e:
        logger.error(f"Ultra-fast processing failed for job {job_id}: {e}")
        progress_callback(job_id, {
            "status": "failed",
            "message": f"Ultra-fast processing failed: {str(e)}"
        })
        
        # Update job status in MongoDB
        try:
            jobs_collection.update_one(
                {"job_id": job_id},
                {"$set": {"status": "failed", "message": str(e), "completed_at": datetime.now()}}
            )
        except Exception:
            logger.debug("Could not update failed job status in DB")
        
        raise e
    finally:
        client.close()


def _save_detection_csv(detection_data: list, filepath: str):
    """Save detection data to CSV file."""
    try:
        import pandas as pd
        df = pd.DataFrame(detection_data)
        df.to_csv(filepath, index=False)
        logger.info(f"Detection data saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save detection CSV: {e}")


def _save_events_json(events: list, filepath: str):
    """Save events data to JSON file."""
    try:
        with open(filepath, 'w') as f:
            json.dump(events, f, indent=2, default=str)
        logger.info(f"Events data saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save events JSON: {e}")


def _clean_for_mongodb(obj):
    """Convert numpy types and ensure MongoDB-compatible data types."""
    import numpy as np
    
    if isinstance(obj, dict):
        return {str(k): _clean_for_mongodb(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_clean_for_mongodb(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, 'item'):  # numpy scalar
        return obj.item()
    elif hasattr(obj, 'tolist'):  # numpy array
        return obj.tolist()
    else:
        return obj


def _save_color_statistics(color_stats: dict, filepath: str):
    """Save color statistics to JSON file."""
    try:
        with open(filepath, 'w') as f:
            json.dump(color_stats, f, indent=2, default=str)
        logger.info(f"Color statistics saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save color statistics: {e}")


def update_job_progress(job_id: str, progress_data: Dict):
    """Update job progress in global storage."""
    JOB_PROGRESS[job_id] = progress_data
    logger.debug(f"Progress updated for job {job_id}: {progress_data}")
    # Also try to persist progress to MongoDB so other processes can read it
    try:
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
        client = MongoClient(mongo_uri)
        db = client.cctv_detector
        # Update progress fields; keep status and last_message
        update_fields = {"progress": progress_data.get("progress", 0.0)}
        if "status" in progress_data:
            update_fields["status"] = progress_data["status"]
        if "message" in progress_data:
            update_fields["last_message"] = progress_data["message"]
        db.jobs.update_one({"job_id": job_id}, {"$set": update_fields})
        client.close()
    except Exception:
        logger.debug("Could not persist progress update to MongoDB")


def get_job_progress(job_id: str) -> Optional[Dict]:
    """Get job progress from global storage."""
    return JOB_PROGRESS.get(job_id)