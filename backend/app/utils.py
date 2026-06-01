"""
Utility functions for car accident detection system.
"""
import numpy as np
import hashlib
from datetime import datetime
from typing import Tuple
import re


def compute_iou(boxA: list, boxB: list) -> float:
    """
    Compute Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        boxA: [x1, y1, x2, y2] format
        boxB: [x1, y1, x2, y2] format
        
    Returns:
        IoU value between 0 and 1
    """
    # Determine the coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    # Compute the area of intersection
    interArea = max(0, xB - xA) * max(0, yB - yA)
    
    # Compute the area of both bounding boxes
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    # Compute the intersection over union
    iou = interArea / float(boxAArea + boxBArea - interArea)
    
    return iou


def color_by_id(track_id: int) -> Tuple[int, int, int]:
    """
    Generate a deterministic RGB color based on track ID.
    
    Args:
        track_id: Unique track identifier
        
    Returns:
        RGB tuple (r, g, b) with values 0-255
    """
    # Use hash for deterministic color generation
    hash_obj = hashlib.md5(str(track_id).encode())
    hash_hex = hash_obj.hexdigest()
    
    # Extract RGB values from hash
    r = int(hash_hex[0:2], 16)
    g = int(hash_hex[2:4], 16)
    b = int(hash_hex[4:6], 16)
    
    # Ensure colors are bright enough
    r = max(r, 100)
    g = max(g, 100)
    b = max(b, 100)
    
    return (r, g, b)


def sanitize_filename(name: str) -> str:
    """
    Sanitize a filename by removing invalid characters.
    
    Args:
        name: Original filename
        
    Returns:
        Sanitized filename safe for filesystem
    """
    # Remove invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', name)
    
    # Remove multiple underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    
    # Remove leading/trailing underscores and dots
    sanitized = sanitized.strip('_.')
    
    # Ensure not empty
    if not sanitized:
        sanitized = "unnamed"
    
    return sanitized


def format_timestamp(seconds: float) -> str:
    """
    Format timestamp in seconds to ISO string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        ISO formatted datetime string
    """
    dt = datetime.fromtimestamp(seconds)
    return dt.isoformat()


def centroid(bbox: list) -> Tuple[float, float]:
    """
    Calculate centroid of a bounding box.
    
    Args:
        bbox: [x1, y1, x2, y2] format
        
    Returns:
        (center_x, center_y) coordinates
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    return (center_x, center_y)


def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance between two points.
    
    Args:
        point1: (x1, y1) coordinates
        point2: (x2, y2) coordinates
        
    Returns:
        Euclidean distance
    """
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def generate_job_id() -> str:
    """
    Generate a unique job ID based on current timestamp.
    
    Returns:
        Unique job identifier
    """
    timestamp = datetime.now().isoformat()
    hash_obj = hashlib.md5(timestamp.encode())
    return hash_obj.hexdigest()[:12]