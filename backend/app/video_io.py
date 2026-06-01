"""
Video I/O operations for reading frames, writing annotated videos, and creating snapshots.
Handles streaming to avoid memory issues with large videos.
"""
import cv2
import numpy as np
from typing import Generator, Tuple, List
import logging
import os
from PIL import Image

logger = logging.getLogger(__name__)


def read_frames(path: str, every_n: int = 1) -> Generator[Tuple[int, float, np.ndarray], None, None]:
    """
    Read frames from video file as a generator to stream frames without loading entire video.
    
    Args:
        path: Path to video file
        every_n: Process every Nth frame (1 = every frame, 2 = every other frame, etc.)
        
    Yields:
        Tuple of (frame_index, timestamp, frame_array)
    """
    logger.info(f"Reading video: {path}")
    
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Handle case where FPS is 0 or invalid
    if fps <= 0:
        logger.warning("Invalid FPS detected, using default FPS=25")
        fps = 25.0
    
    logger.info(f"Video properties: {total_frames} frames, {fps} FPS")
    
    frame_idx = 0
    processed_frame_idx = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every Nth frame
            if frame_idx % every_n == 0:
                timestamp = frame_idx / fps
                yield (processed_frame_idx, timestamp, frame)
                processed_frame_idx += 1
            
            frame_idx += 1
    
    finally:
        cap.release()
        logger.info(f"Finished reading video. Processed {processed_frame_idx} frames")


def get_video_info(path: str) -> dict:
    """
    Get video metadata without reading all frames.
    
    Args:
        path: Path to video file
        
    Returns:
        Dictionary with video information
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")
    
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        # Handle invalid FPS
        if fps <= 0:
            fps = 25.0
            duration = total_frames / fps
        
        info = {
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_seconds": duration,
            "codec": cap.get(cv2.CAP_PROP_FOURCC)
        }
        
        return info
    
    finally:
        cap.release()


def write_video(frames_iterable, out_path: str, fps: int, size: Tuple[int, int]) -> bool:
    """
    Write frames to video file using MP4 codec.
    
    Args:
        frames_iterable: Iterable yielding frame arrays
        out_path: Output video path
        fps: Frames per second
        size: (width, height) tuple
        
    Returns:
        Success status
    """
    logger.info(f"Writing video to: {out_path}")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, size)
    
    if not writer.isOpened():
        logger.error(f"Could not open video writer for: {out_path}")
        return False
    
    frame_count = 0
    try:
        for frame in frames_iterable:
            if frame is None:
                continue
            
            # Ensure frame is the correct size
            if frame.shape[:2][::-1] != size:
                frame = cv2.resize(frame, size)
            
            writer.write(frame)
            frame_count += 1
    
    except Exception as e:
        logger.error(f"Error writing video: {e}")
        return False
    
    finally:
        writer.release()
    
    logger.info(f"Video written successfully: {frame_count} frames")
    return True


def save_snapshot(frame: np.ndarray, path: str) -> bool:
    """
    Save a frame as JPEG image.
    
    Args:
        frame: Frame array in BGR format
        path: Output image path
        
    Returns:
        Success status
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save image
        success = cv2.imwrite(path, frame)
        
        if success:
            logger.debug(f"Snapshot saved: {path}")
        else:
            logger.error(f"Failed to save snapshot: {path}")
        
        return success
    
    except Exception as e:
        logger.error(f"Error saving snapshot: {e}")
        return False


def save_gif(frames: List[np.ndarray], out_path: str, fps: int = 10, duration_sec: float = 3.0) -> bool:
    """
    Save frames as animated GIF.
    
    Args:
        frames: List of frame arrays in BGR format
        out_path: Output GIF path
        fps: Frames per second for GIF
        duration_sec: Maximum duration of GIF in seconds
        
    Returns:
        Success status
    """
    try:
        if not frames:
            logger.warning("No frames provided for GIF creation")
            return False
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        # Limit number of frames based on duration
        max_frames = int(fps * duration_sec)
        if len(frames) > max_frames:
            # Sample frames evenly
            step = len(frames) // max_frames
            frames = frames[::step][:max_frames]
        
        # Convert BGR to RGB and create PIL images
        pil_images = []
        for frame in frames:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize for smaller GIF
            height, width = frame_rgb.shape[:2]
            new_width = min(width, 400)
            new_height = int(height * new_width / width)
            frame_resized = cv2.resize(frame_rgb, (new_width, new_height))
            pil_images.append(Image.fromarray(frame_resized))
        
        # Save as GIF
        if pil_images:
            duration_ms = int(1000 / fps)
            pil_images[0].save(
                out_path,
                save_all=True,
                append_images=pil_images[1:],
                duration=duration_ms,
                loop=0
            )
            logger.info(f"GIF saved: {out_path} ({len(pil_images)} frames)")
            return True
        
        return False
    
    except Exception as e:
        logger.error(f"Error saving GIF: {e}")
        return False


class FrameBuffer:
    """
    Buffer to collect frames for writing while processing video.
    Helps manage memory usage during video processing.
    """
    
    def __init__(self, max_size: int = 100):
        """
        Initialize frame buffer.
        
        Args:
            max_size: Maximum number of frames to buffer
        """
        self.frames = []
        self.max_size = max_size
    
    def add_frame(self, frame: np.ndarray):
        """Add frame to buffer."""
        self.frames.append(frame.copy())
        
        # Prevent buffer from growing too large
        if len(self.frames) > self.max_size:
            logger.warning(f"Frame buffer exceeded max size ({self.max_size}), clearing buffer")
            self.frames = self.frames[-self.max_size//2:]  # Keep last half
    
    def get_frames(self) -> List[np.ndarray]:
        """Get all buffered frames."""
        return self.frames.copy()
    
    def clear(self):
        """Clear the buffer."""
        self.frames.clear()
    
    def __len__(self):
        return len(self.frames)