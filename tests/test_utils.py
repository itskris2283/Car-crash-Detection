"""
Unit tests for utility functions in the car accident detection system.
"""
import pytest
import numpy as np
from backend.app.utils import compute_iou, color_by_id, sanitize_filename, centroid, euclidean_distance


class TestComputeIou:
    """Test IoU (Intersection over Union) calculations."""
    
    def test_identical_boxes(self):
        """Test IoU of identical boxes should be 1.0."""
        box = [10, 10, 50, 50]
        iou = compute_iou(box, box)
        assert iou == 1.0
    
    def test_no_overlap(self):
        """Test IoU of non-overlapping boxes should be 0.0."""
        box1 = [0, 0, 10, 10]
        box2 = [20, 20, 30, 30]
        iou = compute_iou(box1, box2)
        assert iou == 0.0
    
    def test_partial_overlap(self):
        """Test IoU of partially overlapping boxes."""
        box1 = [0, 0, 20, 20]    # Area: 400
        box2 = [10, 10, 30, 30]  # Area: 400
        # Intersection: [10, 10, 20, 20] = Area: 100
        # Union: 400 + 400 - 100 = 700
        # IoU: 100/700 ≈ 0.143
        iou = compute_iou(box1, box2)
        expected_iou = 100.0 / 700.0
        assert abs(iou - expected_iou) < 1e-6
    
    def test_one_box_inside_another(self):
        """Test IoU when one box is completely inside another."""
        box1 = [0, 0, 100, 100]  # Large box, area: 10000
        box2 = [25, 25, 75, 75]  # Small box inside, area: 2500
        # Intersection: 2500 (small box area)
        # Union: 10000 (large box area)
        # IoU: 2500/10000 = 0.25
        iou = compute_iou(box1, box2)
        assert abs(iou - 0.25) < 1e-6
    
    def test_edge_case_zero_area(self):
        """Test IoU with zero area boxes."""
        box1 = [0, 0, 0, 0]  # Zero area
        box2 = [0, 0, 10, 10]
        # This should handle division by zero gracefully
        iou = compute_iou(box1, box2)
        assert iou == 0.0


class TestColorById:
    """Test deterministic color generation by track ID."""
    
    def test_deterministic_colors(self):
        """Test that same ID always generates same color."""
        track_id = 42
        color1 = color_by_id(track_id)
        color2 = color_by_id(track_id)
        assert color1 == color2
    
    def test_different_ids_different_colors(self):
        """Test that different IDs generate different colors."""
        color1 = color_by_id(1)
        color2 = color_by_id(2)
        color3 = color_by_id(3)
        
        # Colors should be different
        assert color1 != color2
        assert color2 != color3
        assert color1 != color3
    
    def test_color_range(self):
        """Test that colors are in valid RGB range."""
        for track_id in range(10):
            r, g, b = color_by_id(track_id)
            assert 0 <= r <= 255
            assert 0 <= g <= 255
            assert 0 <= b <= 255
    
    def test_minimum_brightness(self):
        """Test that colors are bright enough (minimum 100)."""
        for track_id in range(10):
            r, g, b = color_by_id(track_id)
            assert r >= 100
            assert g >= 100
            assert b >= 100


class TestSanitizeFilename:
    """Test filename sanitization."""
    
    def test_valid_filename(self):
        """Test that valid filename passes through unchanged."""
        filename = "video_001.mp4"
        result = sanitize_filename(filename)
        assert result == filename
    
    def test_invalid_characters(self):
        """Test that invalid characters are replaced."""
        filename = "video<>:\"/\\|?*name.mp4"
        result = sanitize_filename(filename)
        assert "<" not in result
        assert ">" not in result
        assert ":" not in result
        assert "\"" not in result
        assert "/" not in result
        assert "\\" not in result
        assert "|" not in result
        assert "?" not in result
        assert "*" not in result
    
    def test_empty_filename(self):
        """Test that empty filename gets default name."""
        result = sanitize_filename("")
        assert result == "unnamed"
    
    def test_only_invalid_characters(self):
        """Test filename with only invalid characters."""
        result = sanitize_filename("<>:\"/\\|?*")
        assert result == "unnamed"


class TestCentroid:
    """Test centroid calculation."""
    
    def test_square_centroid(self):
        """Test centroid of a square."""
        bbox = [0, 0, 10, 10]
        center_x, center_y = centroid(bbox)
        assert center_x == 5.0
        assert center_y == 5.0
    
    def test_rectangle_centroid(self):
        """Test centroid of a rectangle."""
        bbox = [10, 20, 50, 80]
        center_x, center_y = centroid(bbox)
        assert center_x == 30.0  # (10 + 50) / 2
        assert center_y == 50.0  # (20 + 80) / 2
    
    def test_negative_coordinates(self):
        """Test centroid with negative coordinates."""
        bbox = [-10, -20, 10, 20]
        center_x, center_y = centroid(bbox)
        assert center_x == 0.0
        assert center_y == 0.0


class TestEuclideanDistance:
    """Test Euclidean distance calculation."""
    
    def test_same_point(self):
        """Test distance between same point should be 0."""
        point = (5, 5)
        distance = euclidean_distance(point, point)
        assert distance == 0.0
    
    def test_horizontal_distance(self):
        """Test horizontal distance."""
        point1 = (0, 0)
        point2 = (3, 0)
        distance = euclidean_distance(point1, point2)
        assert distance == 3.0
    
    def test_vertical_distance(self):
        """Test vertical distance."""
        point1 = (0, 0)
        point2 = (0, 4)
        distance = euclidean_distance(point1, point2)
        assert distance == 4.0
    
    def test_diagonal_distance(self):
        """Test diagonal distance (3-4-5 triangle)."""
        point1 = (0, 0)
        point2 = (3, 4)
        distance = euclidean_distance(point1, point2)
        assert abs(distance - 5.0) < 1e-10
    
    def test_negative_coordinates(self):
        """Test distance with negative coordinates."""
        point1 = (-1, -1)
        point2 = (2, 3)
        # Distance = sqrt((2-(-1))^2 + (3-(-1))^2) = sqrt(9 + 16) = 5
        distance = euclidean_distance(point1, point2)
        assert abs(distance - 5.0) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__])