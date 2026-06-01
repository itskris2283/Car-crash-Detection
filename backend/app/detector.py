"""
Car detection module using Faster R-CNN pretrained on COCO dataset.
Filters detections to only include cars (COCO class ID 3).
Now includes ultra-fast detection modes for speed optimization.
"""
import torch
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, fasterrcnn_mobilenet_v3_large_320_fpn
import torchvision.models as models
import numpy as np
import cv2
from typing import List, Dict, Union
import logging

logger = logging.getLogger(__name__)

# COCO class ID for 'car'
COCO_CAR_CLASS_ID = 3

# Cache a reusable transform to avoid recreating it per-frame
_IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
])

# Keep track of device the model was loaded onto
_MODEL_DEVICE = None


def load_model(device: str = "auto", model_type: str = "standard") -> torch.nn.Module:
    """
    Load pretrained model for car detection with speed optimization options.
    
    Args:
        device: Device to load model on ("auto", "cuda", "cpu")
        model_type: Model type ("standard", "fast", "ultra_fast")
        
    Returns:
        Loaded PyTorch model
    """
    logger.info(f"Loading {model_type} model...")
    
    # Auto-detect device if needed
    global _MODEL_DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Using device: {device}")

    # Load model based on type
    if model_type == "ultra_fast":
        # Use smallest, fastest model
        model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)
        logger.info("Loaded ultra-fast MobileNet-based Faster R-CNN")
    elif model_type == "fast":
        # Use medium-speed model
        model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)
        logger.info("Loaded fast MobileNet-based Faster R-CNN")
    else:
        # Standard model
        model = fasterrcnn_resnet50_fpn(pretrained=True)
        logger.info("Loaded standard Faster R-CNN")
    
    model.to(device)
    model.eval()

    # Optimize model for inference if on GPU
    if device == "cuda" and model_type in ["fast", "ultra_fast"]:
        try:
            model = torch.jit.script(model)
            logger.info("Applied TorchScript optimization")
        except Exception as e:
            logger.warning(f"Could not apply TorchScript optimization: {e}")

    _MODEL_DEVICE = device
    logger.info("Model loaded successfully")
    return model


def detect_frame(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    conf_thres: float = 0.5,
    device: str = "auto"
) -> List[Dict]:
    """
    Detect cars in a single frame using Faster R-CNN.
    
    Args:
        model: Loaded Faster R-CNN model
        frame_bgr: Input frame in BGR format (OpenCV default)
        conf_thres: Confidence threshold for filtering detections
        device: Device for inference
        
    Returns:
        List of detection dictionaries with format:
        {"xyxy": [x1, y1, x2, y2], "conf": float, "cls": 3}
    """
    # Auto-detect device if needed
    global _MODEL_DEVICE
    if device == "auto":
        device = _MODEL_DEVICE if _MODEL_DEVICE is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Convert to tensor and normalize using cached transform
    image_tensor = _IMAGE_TRANSFORM(frame_rgb).unsqueeze(0).to(device)

    # Run inference with no grad
    with torch.no_grad():
        predictions = model(image_tensor)
    
    # Parse predictions
    detections = []
    pred = predictions[0]
    
    boxes = pred['boxes'].cpu().numpy()
    scores = pred['scores'].cpu().numpy()
    labels = pred['labels'].cpu().numpy()
    
    # Filter for cars only (COCO class 3) and confidence threshold
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        if label == COCO_CAR_CLASS_ID and score >= conf_thres:
            detection = {
                "xyxy": box.tolist(),  # [x1, y1, x2, y2]
                "conf": float(score),
                "cls": int(label)
            }
            detections.append(detection)
    
    logger.debug(f"Detected {len(detections)} cars with confidence >= {conf_thres}")
    return detections


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict],
    show_conf: bool = True,
    color: tuple = (0, 255, 0)
) -> np.ndarray:
    """
    Draw detection bounding boxes on frame.
    
    Args:
        frame: Input frame
        detections: List of detection dictionaries
        show_conf: Whether to show confidence scores
        color: RGB color for bounding boxes
        
    Returns:
        Frame with drawn detections
    """
    frame_copy = frame.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        conf = det["conf"]
        
        # Draw bounding box
        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
        
        # Draw confidence if requested
        if show_conf:
            label = f"Car {conf:.2f}"
            if "track_id" in det:
                label = f"Car-{det['track_id']} {conf:.2f}"
            
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(
                frame_copy,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                frame_copy,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
    
    return frame_copy


def detect_frame_ultra_fast(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    conf_thres: float = 0.25,
    device: str = "auto",
    max_size: int = 320
) -> List[Dict]:
    """
    Ultra-fast car detection with aggressive optimizations.
    
    Args:
        model: Loaded model (preferably ultra_fast type)
        frame_bgr: Input frame in BGR format
        conf_thres: Confidence threshold (lowered for speed)
        device: Device for inference
        max_size: Maximum dimension for resizing (smaller = faster)
        
    Returns:
        List of detection dictionaries
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    
    try:
        # Auto-detect device if needed
        global _MODEL_DEVICE
        if device == "auto":
            device = _MODEL_DEVICE if _MODEL_DEVICE is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # EXTREME RESIZE for speed
        h, w = frame_bgr.shape[:2]
        scale = max_size / max(h, w)
        
        if scale < 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            # Use faster interpolation
            small_frame = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            small_frame = frame_bgr
            scale = 1.0
        
        # Fast color conversion
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Skip expensive transforms - direct tensor conversion
        tensor = torch.from_numpy(rgb_frame).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)
        
        # Ultra-fast inference
        with torch.no_grad():
            outputs = model(tensor)
        
        detections = []
        output = outputs[0]
        
        if len(output['boxes']) > 0:
            # Fast numpy operations
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            boxes = output['boxes'].cpu().numpy()
            
            # Quick filtering - accept multiple vehicle classes for speed
            vehicle_classes = {2, 3, 5, 7}  # bicycle, car, bus, truck
            valid_mask = (scores >= conf_thres) & np.isin(labels, list(vehicle_classes))
            
            if valid_mask.sum() > 0:
                valid_boxes = boxes[valid_mask]
                valid_scores = scores[valid_mask]
                valid_labels = labels[valid_mask]
                
                # Scale boxes back to original size
                if scale < 1.0:
                    scale_factor = 1.0 / scale
                    valid_boxes[:, [0, 2]] *= scale_factor  # x coordinates
                    valid_boxes[:, [1, 3]] *= scale_factor  # y coordinates
                
                for box, score, label in zip(valid_boxes, valid_scores, valid_labels):
                    detections.append({
                        'xyxy': box.tolist(),
                        'conf': float(score),
                        'cls': int(label)
                    })
        
        return detections
        
    except Exception as e:
        logger.error(f"Ultra-fast detection error: {e}")
        return []


def detect_batch_fast(
    model: torch.nn.Module,
    frames: List[np.ndarray],
    conf_thres: float = 0.4,
    device: str = "auto",
    max_size: int = 640
) -> List[List[Dict]]:
    """
    Fast batch detection for multiple frames.
    
    Args:
        model: Loaded model
        frames: List of BGR frames
        conf_thres: Confidence threshold
        device: Device for inference
        max_size: Maximum dimension for resizing
        
    Returns:
        List of detection lists (one per frame)
    """
    if not frames:
        return []
    
    try:
        # Auto-detect device
        global _MODEL_DEVICE
        if device == "auto":
            device = _MODEL_DEVICE if _MODEL_DEVICE is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Process frames for batching
        valid_tensors = []
        valid_indices = []
        scale_factors = []
        
        for i, frame in enumerate(frames):
            if frame is None or frame.size == 0:
                continue
                
            # Resize for speed
            h, w = frame.shape[:2]
            scale = max_size / max(h, w)
            
            if scale < 1.0:
                new_w, new_h = int(w * scale), int(h * scale)
                resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                resized = frame
                scale = 1.0
            
            # Convert to tensor
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            
            valid_tensors.append(tensor)
            valid_indices.append(i)
            scale_factors.append(1.0 / scale if scale < 1.0 else 1.0)
        
        if not valid_tensors:
            return [[] for _ in frames]
        
        # Batch process
        batch_tensor = torch.stack(valid_tensors).to(device)
        
        with torch.no_grad():
            batch_outputs = model(batch_tensor)
        
        # Initialize results
        all_results = [[] for _ in frames]
        
        # Process batch results
        for batch_idx, (output, original_idx, scale_factor) in enumerate(
            zip(batch_outputs, valid_indices, scale_factors)
        ):
            detections = []
            
            if len(output['boxes']) > 0:
                scores = output['scores'].cpu().numpy()
                labels = output['labels'].cpu().numpy()
                boxes = output['boxes'].cpu().numpy()
                
                # Filter for vehicles
                vehicle_classes = {2, 3, 5, 7}
                valid_mask = (scores >= conf_thres) & np.isin(labels, list(vehicle_classes))
                
                if valid_mask.sum() > 0:
                    valid_boxes = boxes[valid_mask]
                    valid_scores = scores[valid_mask]
                    valid_labels = labels[valid_mask]
                    
                    # Scale back if needed
                    if scale_factor != 1.0:
                        valid_boxes *= scale_factor
                    
                    for box, score, label in zip(valid_boxes, valid_scores, valid_labels):
                        detections.append({
                            'xyxy': box.tolist(),
                            'conf': float(score),
                            'cls': int(label)
                        })
            
            all_results[original_idx] = detections
        
        return all_results
        
    except Exception as e:
        logger.error(f"Batch detection error: {e}")
        # Fallback to individual detection
        return [detect_frame_ultra_fast(model, frame, conf_thres, device) for frame in frames]


def draw_minimal_boxes(frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """
    Draw minimal annotations for maximum speed.
    
    Args:
        frame: Input frame
        detections: List of detection dictionaries
        
    Returns:
        Frame with minimal annotations
    """
    if not detections:
        return frame
        
    annotated = frame.copy()
    
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection['xyxy'])
        
        # Just green boxes, no text for speed
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
        
        # Optional: Add track ID if available
        if 'track_id' in detection:
            cv2.putText(annotated, str(detection['track_id']), 
                       (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    return annotated