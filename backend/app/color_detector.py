"""
Car color detection module using K-means clustering and color classification.
Extracts dominant colors from detected car bounding boxes.
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.cluster import KMeans
import warnings

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class CarColorDetector:
    """
    Car color detector using K-means clustering and color name classification.
    """
    
    def __init__(self):
        """Initialize color detector with predefined color mappings."""
        # Define color ranges for classification
        self.color_ranges = {
            'white': [(200, 200, 200), (255, 255, 255)],
            'black': [(0, 0, 0), (80, 80, 80)],
            'silver': [(160, 160, 160), (200, 200, 200)],
            'gray': [(80, 80, 80), (160, 160, 160)],
            'red': [(100, 0, 0), (255, 100, 100)],
            'blue': [(0, 0, 100), (100, 100, 255)],
            'green': [(0, 100, 0), (100, 255, 100)],
            'yellow': [(200, 200, 0), (255, 255, 100)],
            'orange': [(200, 100, 0), (255, 200, 100)],
            'brown': [(50, 25, 0), (150, 100, 50)],
            'purple': [(100, 0, 100), (200, 100, 200)]
        }
        
        # Reference colors for distance calculation
        self.reference_colors = {
            'white': [255, 255, 255],
            'black': [0, 0, 0],
            'silver': [192, 192, 192],
            'gray': [128, 128, 128],
            'red': [255, 0, 0],
            'blue': [0, 0, 255],
            'green': [0, 128, 0],
            'yellow': [255, 255, 0],
            'orange': [255, 165, 0],
            'brown': [139, 69, 19],
            'purple': [128, 0, 128]
        }
        
        logger.info("Car color detector initialized")
    
    def detect_car_color(self, frame: np.ndarray, bbox: List[int]) -> Dict:
        """
        Detect the dominant color of a car from its bounding box.
        
        Args:
            frame: Input frame in BGR format
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            
        Returns:
            Dictionary with color information
        """
        try:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            
            # Validate bounding box
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(x1, min(x2, w))
            y2 = max(y1, min(y2, h))
            
            if x2 <= x1 or y2 <= y1:
                return self._default_color_result()
            
            # Extract car region
            car_region = frame[y1:y2, x1:x2]
            
            if car_region.size == 0:
                return self._default_color_result()
            
            # Resize for faster processing
            target_size = 64
            car_region = cv2.resize(car_region, (target_size, target_size))
            
            # Get dominant color using K-means
            dominant_color = self._get_dominant_color(car_region)
            
            # Classify color name
            color_name, confidence = self._classify_color(dominant_color)
            
            return {
                "color": color_name,
                "rgb": dominant_color.tolist(),
                "confidence": float(confidence),  # Ensure it's a native Python float
                "bbox_area": int((x2 - x1) * (y2 - y1))  # Ensure it's a native Python int
            }
            
        except Exception as e:
            logger.error(f"Error detecting car color: {e}")
            return self._default_color_result()
    
    def _get_dominant_color(self, image: np.ndarray, k: int = 3) -> np.ndarray:
        """
        Extract dominant color using K-means clustering.
        
        Args:
            image: Input image region
            k: Number of clusters
            
        Returns:
            RGB values of dominant color
        """
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Reshape image to pixel array
            pixels = image_rgb.reshape(-1, 3)
            
            # Remove very dark and very bright pixels (shadows, reflections)
            brightness = np.mean(pixels, axis=1)
            mask = (brightness > 30) & (brightness < 220)
            
            if np.sum(mask) > 10:  # Need at least 10 pixels
                pixels = pixels[mask]
            
            # Apply K-means clustering
            kmeans = KMeans(n_clusters=min(k, len(pixels)), random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            # Find the most frequent cluster
            labels, counts = np.unique(kmeans.labels_, return_counts=True)
            dominant_cluster = labels[np.argmax(counts)]
            
            return kmeans.cluster_centers_[dominant_cluster].astype(int)
            
        except Exception as e:
            logger.debug(f"K-means clustering failed: {e}")
            # Fallback to simple mean
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return np.mean(image_rgb.reshape(-1, 3), axis=0).astype(int)
    
    def _classify_color(self, rgb: np.ndarray) -> Tuple[str, float]:
        """
        Classify RGB color to nearest color name.
        
        Args:
            rgb: RGB color values
            
        Returns:
            Tuple of (color_name, confidence)
        """
        min_distance = float('inf')
        closest_color = "unknown"
        
        for color_name, reference_rgb in self.reference_colors.items():
            # Calculate Euclidean distance in RGB space
            distance = np.linalg.norm(rgb - np.array(reference_rgb))
            
            if distance < min_distance:
                min_distance = distance
                closest_color = color_name
        
        # Calculate confidence based on distance
        # Closer colors have higher confidence
        max_distance = 441.67  # sqrt(255^2 + 255^2 + 255^2)
        confidence = max(0.1, 1.0 - (min_distance / max_distance))
        
        # Boost confidence for very close matches
        if min_distance < 50:
            confidence = min(1.0, confidence + 0.2)
        
        return closest_color, confidence
    
    def _default_color_result(self) -> Dict:
        """Return default result for failed color detection."""
        return {
            "color": "unknown",
            "rgb": [128, 128, 128],
            "confidence": 0.0,
            "bbox_area": 0
        }
    
    def get_color_statistics(self, detections: List[Dict]) -> Dict:
        """
        Get color statistics from a list of detections.
        
        Args:
            detections: List of detection dictionaries with color info
            
        Returns:
            Color statistics dictionary
        """
        color_counts = {}
        total_detections = len(detections)
        
        for detection in detections:
            color = detection.get("color", "unknown")
            if color != "unknown":
                color_counts[color] = color_counts.get(color, 0) + 1
        
        # Calculate percentages
        color_percentages = {}
        for color, count in color_counts.items():
            color_percentages[color] = (count / total_detections) * 100 if total_detections > 0 else 0
        
        return {
            "total_cars": total_detections,
            "color_counts": color_counts,
            "color_percentages": color_percentages,
            "most_common_color": max(color_counts.items(), key=lambda x: x[1])[0] if color_counts else "none"
        }