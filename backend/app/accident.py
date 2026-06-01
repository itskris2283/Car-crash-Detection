"""
Accident detection module using heuristic analysis of car tracking data.
Detects accidents based on sudden deceleration and IoU spikes between cars.
"""
import numpy as np
from typing import List, Dict, Optional
import logging
import uuid
from utils import compute_iou, euclidean_distance

logger = logging.getLogger(__name__)


def detect_accidents(
    tracker,  # SimpleTracker instance
    frame_idx: int,
    iou_threshold: float = 0.25,
    decel_thresh: float = -5.0,
    min_history: int = 3
) -> List[Dict]:
    """
    Detect accidents using heuristic analysis of tracking data.
    
    Args:
        tracker: SimpleTracker instance with track histories
        frame_idx: Current frame index
        iou_threshold: Minimum IoU between cars to consider collision
        decel_thresh: Acceleration threshold (negative = deceleration)
        min_history: Minimum history frames required for analysis
        
    Returns:
        List of accident event dictionaries
    """
    events = []
    tracks = tracker.get_tracks()
    
    # Need at least 2 tracks to detect accidents
    if len(tracks) < 2:
        return events
    
    # Analyze each pair of tracks
    track_ids = list(tracks.keys())
    for i, track_id_a in enumerate(track_ids):
        for j, track_id_b in enumerate(track_ids[i+1:], i+1):
            
            track_a = tracks[track_id_a]
            track_b = tracks[track_id_b]
            
            # Check if both tracks have sufficient history
            if (len(track_a["history"]) < min_history or 
                len(track_b["history"]) < min_history):
                continue
            
            # Analyze potential accident between these tracks
            event = _analyze_track_pair(
                track_id_a, track_a,
                track_id_b, track_b,
                frame_idx, iou_threshold, decel_thresh
            )
            
            if event:
                events.append(event)
                logger.warning(f"Accident detected between tracks {track_id_a} and {track_id_b}")
    
    return events


def _analyze_track_pair(
    track_id_a: int, track_a: Dict,
    track_id_b: int, track_b: Dict,
    frame_idx: int,
    iou_threshold: float,
    decel_thresh: float
) -> Optional[Dict]:
    """
    Analyze a pair of tracks for potential accident.
    
    Returns:
        Event dictionary if accident detected, None otherwise
    """
    # Get recent history for both tracks
    history_a = list(track_a["history"])
    history_b = list(track_b["history"])
    
    # Calculate current IoU
    current_iou = compute_iou(track_a["bbox"], track_b["bbox"])
    
    # Check if cars are close enough (high IoU)
    if current_iou < iou_threshold:
        return None
    
    # Analyze acceleration for both tracks
    accel_a = _calculate_acceleration(history_a)
    accel_b = _calculate_acceleration(history_b)
    
    # Check for sudden deceleration in either track
    sudden_decel_a = accel_a is not None and accel_a < decel_thresh
    sudden_decel_b = accel_b is not None and accel_b < decel_thresh
    
    if not (sudden_decel_a or sudden_decel_b):
        return None
    
    # Check for IoU spike (cars getting closer)
    iou_spike = _detect_iou_spike(history_a, history_b, current_iou, iou_threshold)
    
    if not iou_spike:
        return None
    
    # Calculate confidence based on multiple factors
    confidence = _calculate_confidence(
        current_iou, accel_a, accel_b, decel_thresh, iou_threshold
    )
    
    # Create accident event
    event = {
        "event_id": str(uuid.uuid4()),
        "job_id": "",  # Will be set by caller
        "timestamp": history_a[-1]["timestamp"],
        "impact_frame": frame_idx,
        "involved_tracks": [track_id_a, track_id_b],
        "iou": current_iou,
        "reason": f"sudden_decel+iou_spike (accel_a: {accel_a:.2f}, accel_b: {accel_b:.2f})",
        "confidence": confidence
    }
    
    return event


def _calculate_acceleration(history: List[Dict]) -> Optional[float]:
    """
    Calculate acceleration from track history using centroid positions.
    
    Args:
        history: Track history with centroid positions and timestamps
        
    Returns:
        Acceleration in pixels/second^2, or None if insufficient data
    """
    if len(history) < 3:
        return None
    
    # Use last 3 points for acceleration calculation
    p1 = history[-3]
    p2 = history[-2]
    p3 = history[-1]
    
    # Calculate velocities
    dt1 = p2["timestamp"] - p1["timestamp"]
    dt2 = p3["timestamp"] - p2["timestamp"]
    
    if dt1 <= 0 or dt2 <= 0:
        return None
    
    # Calculate distances
    dist1 = euclidean_distance(p1["centroid"], p2["centroid"])
    dist2 = euclidean_distance(p2["centroid"], p3["centroid"])
    
    # Calculate speeds
    speed1 = dist1 / dt1
    speed2 = dist2 / dt2
    
    # Calculate acceleration
    dt_avg = (dt1 + dt2) / 2
    acceleration = (speed2 - speed1) / dt_avg
    
    return acceleration


def _detect_iou_spike(
    history_a: List[Dict],
    history_b: List[Dict],
    current_iou: float,
    iou_threshold: float
) -> bool:
    """
    Detect if IoU has spiked (cars getting closer).
    
    Args:
        history_a: History of track A
        history_b: History of track B
        current_iou: Current IoU between tracks
        iou_threshold: Threshold for significant IoU
        
    Returns:
        True if IoU spike detected
    """
    # Look at IoU history over last few frames
    min_frames = min(len(history_a), len(history_b))
    if min_frames < 3:
        return False
    
    # Calculate IoU for previous frames
    previous_ious = []
    for i in range(max(0, min_frames - 3), min_frames - 1):
        bbox_a = history_a[i]["bbox"]
        bbox_b = history_b[i]["bbox"]
        iou = compute_iou(bbox_a, bbox_b)
        previous_ious.append(iou)
    
    if not previous_ious:
        return False
    
    # Check if current IoU is significantly higher than previous
    avg_previous_iou = np.mean(previous_ious)
    iou_increase = current_iou - avg_previous_iou
    
    # Consider it a spike if IoU increased by more than threshold/2
    spike_threshold = iou_threshold / 2
    return iou_increase > spike_threshold


def _calculate_confidence(
    current_iou: float,
    accel_a: Optional[float],
    accel_b: Optional[float],
    decel_thresh: float,
    iou_threshold: float
) -> float:
    """
    Calculate confidence score for accident detection.
    
    Args:
        current_iou: Current IoU between cars
        accel_a: Acceleration of car A
        accel_b: Acceleration of car B
        decel_thresh: Deceleration threshold
        iou_threshold: IoU threshold
        
    Returns:
        Confidence score between 0 and 1
    """
    confidence = 0.0
    
    # IoU component (higher IoU = higher confidence)
    iou_component = min(current_iou / (iou_threshold * 2), 1.0) * 0.4
    confidence += iou_component
    
    # Deceleration component
    decel_component = 0.0
    if accel_a is not None and accel_a < decel_thresh:
        decel_severity = abs(accel_a) / abs(decel_thresh)
        decel_component += min(decel_severity, 1.0) * 0.3
    
    if accel_b is not None and accel_b < decel_thresh:
        decel_severity = abs(accel_b) / abs(decel_thresh)
        decel_component += min(decel_severity, 1.0) * 0.3
    
    confidence += decel_component
    
    # Ensure confidence is between 0 and 1
    confidence = max(0.0, min(1.0, confidence))
    
    return confidence