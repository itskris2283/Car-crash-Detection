"""
Simple car tracking using centroid tracking and Hungarian algorithm for assignment.
Maintains track histories for accident detection.
"""
import numpy as np
from collections import deque, defaultdict
from typing import List, Dict, Optional, Tuple
from scipy.optimize import linear_sum_assignment
import logging

from utils import compute_iou, centroid, euclidean_distance

logger = logging.getLogger(__name__)


class SimpleTracker:
    """
    Simple multi-object tracker using centroid tracking and IoU-based matching.
    Maintains track histories for downstream accident detection.
    """
    
    def __init__(self, max_lost: int = 5, iou_threshold: float = 0.3):
        """
        Initialize tracker.
        
        Args:
            max_lost: Maximum frames a track can be lost before deletion
            iou_threshold: Minimum IoU for track-detection matching
        """
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self.next_id = 0
        
        # Track storage: {track_id: track_data}
        self.tracks = {}
        
        logger.info(f"SimpleTracker initialized with max_lost={max_lost}, iou_threshold={iou_threshold}")
    
    def update(self, detections: List[Dict], frame_idx: int, timestamp: float) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dictionaries
            frame_idx: Current frame index
            timestamp: Current timestamp
            
        Returns:
            Updated detections with track_id assigned
        """
        if not detections:
            # No detections, increment lost counter for all tracks
            self._increment_lost_tracks()
            self._cleanup_lost_tracks()
            return []
        
        # If no existing tracks, create new tracks for all detections
        if not self.tracks:
            return self._create_new_tracks(detections, frame_idx, timestamp)
        
        # Compute cost matrix based on IoU
        cost_matrix = self._compute_cost_matrix(detections)
        
        # Solve assignment problem
        matched_tracks, matched_detections, unmatched_tracks, unmatched_detections = \
            self._solve_assignment(cost_matrix, detections)
        
        # Update matched tracks
        updated_detections = []
        for track_idx, det_idx in zip(matched_tracks, matched_detections):
            track_id = list(self.tracks.keys())[track_idx]
            detection = detections[det_idx].copy()
            detection["track_id"] = track_id
            
            self._update_track(track_id, detection, frame_idx, timestamp)
            updated_detections.append(detection)
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            detection = detections[det_idx].copy()
            track_id = self._create_track(detection, frame_idx, timestamp)
            detection["track_id"] = track_id
            updated_detections.append(detection)
        
        # Increment lost counter for unmatched tracks
        for track_idx in unmatched_tracks:
            track_id = list(self.tracks.keys())[track_idx]
            self.tracks[track_id]["lost"] += 1
        
        # Cleanup lost tracks
        self._cleanup_lost_tracks()
        
        logger.debug(f"Frame {frame_idx}: {len(updated_detections)} tracked cars, {len(self.tracks)} active tracks")
        return updated_detections
    
    def get_tracks(self) -> Dict:
        """Get current track data."""
        return self.tracks.copy()
    
    def _compute_cost_matrix(self, detections: List[Dict]) -> np.ndarray:
        """
        Compute cost matrix based on IoU between tracks and detections.
        Higher IoU = lower cost.
        """
        n_tracks = len(self.tracks)
        n_detections = len(detections)
        
        cost_matrix = np.ones((n_tracks, n_detections))
        
        track_ids = list(self.tracks.keys())
        
        for i, track_id in enumerate(track_ids):
            track_bbox = self.tracks[track_id]["bbox"]
            
            for j, detection in enumerate(detections):
                det_bbox = detection["xyxy"]
                iou = compute_iou(track_bbox, det_bbox)
                
                # Convert IoU to cost (higher IoU = lower cost)
                cost_matrix[i, j] = 1.0 - iou
        
        return cost_matrix
    
    def _solve_assignment(self, cost_matrix: np.ndarray, detections: List[Dict]) -> Tuple:
        """
        Solve assignment problem using Hungarian algorithm.
        """
        if cost_matrix.size == 0:
            return [], [], [], list(range(len(detections)))
        
        # Solve assignment
        track_indices, detection_indices = linear_sum_assignment(cost_matrix)
        
        # Filter out assignments with low IoU
        matched_tracks = []
        matched_detections = []
        
        for track_idx, det_idx in zip(track_indices, detection_indices):
            cost = cost_matrix[track_idx, det_idx]
            iou = 1.0 - cost
            
            if iou >= self.iou_threshold:
                matched_tracks.append(track_idx)
                matched_detections.append(det_idx)
        
        # Find unmatched tracks and detections
        unmatched_tracks = [i for i in range(cost_matrix.shape[0]) if i not in matched_tracks]
        unmatched_detections = [i for i in range(len(detections)) if i not in matched_detections]
        
        return matched_tracks, matched_detections, unmatched_tracks, unmatched_detections
    
    def _create_track(self, detection: Dict, frame_idx: int, timestamp: float) -> int:
        """Create a new track from detection."""
        track_id = self.next_id
        self.next_id += 1
        
        bbox = detection["xyxy"]
        center = centroid(bbox)
        
        track_data = {
            "bbox": bbox,
            "centroid": center,
            "history": deque([{
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "centroid": center,
                "bbox": bbox,
                "conf": detection["conf"]
            }], maxlen=30),  # Keep last 30 frames
            "last_frame": frame_idx,
            "lost": 0
        }
        
        self.tracks[track_id] = track_data
        logger.debug(f"Created new track {track_id}")
        return track_id
    
    def _create_new_tracks(self, detections: List[Dict], frame_idx: int, timestamp: float) -> List[Dict]:
        """Create new tracks for all detections when no tracks exist."""
        updated_detections = []
        
        for detection in detections:
            detection_copy = detection.copy()
            track_id = self._create_track(detection_copy, frame_idx, timestamp)
            detection_copy["track_id"] = track_id
            updated_detections.append(detection_copy)
        
        return updated_detections
    
    def _update_track(self, track_id: int, detection: Dict, frame_idx: int, timestamp: float):
        """Update existing track with new detection."""
        bbox = detection["xyxy"]
        center = centroid(bbox)
        
        # Update track data
        self.tracks[track_id]["bbox"] = bbox
        self.tracks[track_id]["centroid"] = center
        self.tracks[track_id]["last_frame"] = frame_idx
        self.tracks[track_id]["lost"] = 0
        
        # Add to history
        self.tracks[track_id]["history"].append({
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "centroid": center,
            "bbox": bbox,
            "conf": detection["conf"]
        })
    
    def _increment_lost_tracks(self):
        """Increment lost counter for all tracks."""
        for track_id in self.tracks:
            self.tracks[track_id]["lost"] += 1
    
    def _cleanup_lost_tracks(self):
        """Remove tracks that have been lost for too long."""
        tracks_to_remove = []
        
        for track_id, track_data in self.tracks.items():
            if track_data["lost"] > self.max_lost:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            logger.debug(f"Removing lost track {track_id}")
            del self.tracks[track_id]