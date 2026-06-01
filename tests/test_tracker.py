"""
Unit tests for the SimpleTracker class.
"""
import pytest
from collections import deque
from backend.app.tracker import SimpleTracker


class TestSimpleTracker:
    """Test the SimpleTracker functionality."""
    
    def setup_method(self):
        """Set up a fresh tracker for each test."""
        self.tracker = SimpleTracker(max_lost=3, iou_threshold=0.3)
    
    def test_initialization(self):
        """Test tracker initialization."""
        assert self.tracker.max_lost == 3
        assert self.tracker.iou_threshold == 0.3
        assert self.tracker.next_id == 0
        assert len(self.tracker.tracks) == 0
    
    def test_first_detections_create_tracks(self):
        """Test that first detections create new tracks."""
        detections = [
            {"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3},
            {"xyxy": [100, 100, 140, 140], "conf": 0.9, "cls": 3}
        ]
        
        updated_detections = self.tracker.update(detections, frame_idx=0, timestamp=0.0)
        
        # Should have 2 tracks
        assert len(self.tracker.tracks) == 2
        assert len(updated_detections) == 2
        
        # Each detection should have a track_id
        track_ids = [det["track_id"] for det in updated_detections]
        assert 0 in track_ids
        assert 1 in track_ids
        
        # Track IDs should be unique
        assert len(set(track_ids)) == 2
    
    def test_tracking_across_frames(self):
        """Test that cars are tracked across multiple frames."""
        # Frame 0: Two cars
        detections_0 = [
            {"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3},
            {"xyxy": [100, 100, 140, 140], "conf": 0.9, "cls": 3}
        ]
        updated_0 = self.tracker.update(detections_0, frame_idx=0, timestamp=0.0)
        
        # Frame 1: Same cars moved slightly (should maintain track IDs)
        detections_1 = [
            {"xyxy": [15, 15, 55, 55], "conf": 0.8, "cls": 3},     # Moved from [10,10,50,50]
            {"xyxy": [105, 105, 145, 145], "conf": 0.9, "cls": 3}  # Moved from [100,100,140,140]
        ]
        updated_1 = self.tracker.update(detections_1, frame_idx=1, timestamp=1.0)
        
        # Should still have 2 tracks
        assert len(self.tracker.tracks) == 2
        assert len(updated_1) == 2
        
        # Track IDs should be the same as frame 0
        track_ids_0 = sorted([det["track_id"] for det in updated_0])
        track_ids_1 = sorted([det["track_id"] for det in updated_1])
        assert track_ids_0 == track_ids_1
    
    def test_new_detection_creates_new_track(self):
        """Test that a new detection creates a new track."""
        # Frame 0: One car
        detections_0 = [
            {"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}
        ]
        self.tracker.update(detections_0, frame_idx=0, timestamp=0.0)
        
        # Frame 1: Original car + new car
        detections_1 = [
            {"xyxy": [15, 15, 55, 55], "conf": 0.8, "cls": 3},     # Original car moved
            {"xyxy": [200, 200, 240, 240], "conf": 0.7, "cls": 3}  # New car far away
        ]
        updated_1 = self.tracker.update(detections_1, frame_idx=1, timestamp=1.0)
        
        # Should have 2 tracks now
        assert len(self.tracker.tracks) == 2
        assert len(updated_1) == 2
        
        # Should have track IDs 0 and 1
        track_ids = sorted([det["track_id"] for det in updated_1])
        assert track_ids == [0, 1]
    
    def test_lost_tracks_cleanup(self):
        """Test that lost tracks are cleaned up after max_lost frames."""
        # Create a track
        detections = [{"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}]
        self.tracker.update(detections, frame_idx=0, timestamp=0.0)
        assert len(self.tracker.tracks) == 1
        
        # Simulate max_lost + 1 frames with no detections
        for i in range(self.tracker.max_lost + 1):
            self.tracker.update([], frame_idx=i+1, timestamp=i+1.0)
        
        # Track should be cleaned up
        assert len(self.tracker.tracks) == 0
    
    def test_track_history_maintained(self):
        """Test that track history is properly maintained."""
        detections = [{"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}]
        
        # Update for several frames
        for i in range(5):
            self.tracker.update(detections, frame_idx=i, timestamp=float(i))
        
        # Check that history is maintained
        tracks = self.tracker.get_tracks()
        assert len(tracks) == 1
        
        track = list(tracks.values())[0]
        assert len(track["history"]) == 5
        
        # Check that history contains the right data
        for i, hist_entry in enumerate(track["history"]):
            assert hist_entry["frame_idx"] == i
            assert hist_entry["timestamp"] == float(i)
            assert hist_entry["bbox"] == [10, 10, 50, 50]
            assert hist_entry["conf"] == 0.8
    
    def test_track_history_max_length(self):
        """Test that track history respects maximum length."""
        detections = [{"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}]
        
        # Update for more than the max history length (30)
        for i in range(35):
            self.tracker.update(detections, frame_idx=i, timestamp=float(i))
        
        # Check that history is limited to 30 entries
        tracks = self.tracker.get_tracks()
        track = list(tracks.values())[0]
        assert len(track["history"]) == 30
        
        # Should contain the most recent 30 frames (5-34)
        assert track["history"][0]["frame_idx"] == 5
        assert track["history"][-1]["frame_idx"] == 34
    
    def test_empty_detections(self):
        """Test handling of frames with no detections."""
        # Create a track first
        detections = [{"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}]
        self.tracker.update(detections, frame_idx=0, timestamp=0.0)
        
        # Frame with no detections
        updated = self.tracker.update([], frame_idx=1, timestamp=1.0)
        
        # Should return empty list
        assert len(updated) == 0
        
        # Track should still exist but be marked as lost
        tracks = self.tracker.get_tracks()
        assert len(tracks) == 1
        track = list(tracks.values())[0]
        assert track["lost"] == 1
    
    def test_iou_threshold_filtering(self):
        """Test that IoU threshold properly filters matches."""
        # Create initial track
        detections_0 = [{"xyxy": [10, 10, 50, 50], "conf": 0.8, "cls": 3}]
        self.tracker.update(detections_0, frame_idx=0, timestamp=0.0)
        
        # Detection far away (low IoU, below threshold)
        detections_1 = [{"xyxy": [200, 200, 240, 240], "conf": 0.8, "cls": 3}]
        updated_1 = self.tracker.update(detections_1, frame_idx=1, timestamp=1.0)
        
        # Should create a new track instead of updating the old one
        assert len(self.tracker.tracks) == 2
        track_ids = [det["track_id"] for det in updated_1]
        assert 1 in track_ids  # New track ID
        
        # Original track should be marked as lost
        tracks = self.tracker.get_tracks()
        track_0 = tracks[0]
        assert track_0["lost"] == 1


if __name__ == "__main__":
    pytest.main([__file__])