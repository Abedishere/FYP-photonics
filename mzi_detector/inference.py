"""
Inference script for MZI component detection.
Use this for detecting and localizing components on new MZI images.
"""

import os
import yaml
import torch
import numpy as np
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import argparse
from pathlib import Path

from torchvision.ops import batched_nms

from model import load_model, CLASS_NAMES


def get_tile_transform():
    """Get per-tile transform: just scale to [0..1], no resize."""
    return A.Compose([
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2()
    ])


def get_inference_transform(image_size=(640, 640)):
    """Get whole-image inference transforms (scale to [0..1], no ImageNet mean/std)."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2()
    ])


def predict_tiled(model, image_path, device, confidence_threshold=0.5,
                  tile_size=640, overlap=0.2, nms_threshold=0.3):
    """
    Run tiled inference on a single image.

    Slides overlapping windows across the full-resolution image, runs the
    detector on each tile, maps boxes back to global coordinates, and
    merges duplicates with batched NMS.

    Args:
        model: Trained detection model
        image_path: Path to input image
        device: Device to run on
        confidence_threshold: Minimum confidence for detections
        tile_size: Size of each square tile (pixels)
        overlap: Fractional overlap between adjacent tiles (0..1)
        nms_threshold: IoU threshold for cross-tile NMS

    Returns:
        Dictionary with boxes, labels, scores, and class names
    """
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (width, height)
    image_np = np.array(image)
    img_h, img_w = image_np.shape[:2]

    stride = int(tile_size * (1 - overlap))
    tile_transform = get_tile_transform()

    all_boxes = []
    all_labels = []
    all_scores = []

    model.eval()

    # Slide tiles across the image
    for y0 in range(0, img_h, stride):
        for x0 in range(0, img_w, stride):
            x1 = min(x0 + tile_size, img_w)
            y1 = min(y0 + tile_size, img_h)
            # Adjust origin so the tile is always tile_size when possible
            x0_adj = max(0, x1 - tile_size)
            y0_adj = max(0, y1 - tile_size)

            tile = image_np[y0_adj:y1, x0_adj:x1]

            # Resize tile to tile_size x tile_size for the model
            tile_resized = cv2.resize(tile, (tile_size, tile_size))
            transformed = tile_transform(image=tile_resized)
            input_tensor = transformed['image'].unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)

            output = outputs[0]
            boxes = output['boxes'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            scores = output['scores'].cpu().numpy()

            # Filter by confidence
            mask = scores >= confidence_threshold
            boxes = boxes[mask]
            labels = labels[mask]
            scores = scores[mask]

            if len(boxes) == 0:
                continue

            # Scale boxes from tile_size coords back to actual tile pixel size
            actual_tw = x1 - x0_adj
            actual_th = y1 - y0_adj
            boxes[:, [0, 2]] *= actual_tw / tile_size
            boxes[:, [1, 3]] *= actual_th / tile_size

            # Shift to global coordinates
            boxes[:, [0, 2]] += x0_adj
            boxes[:, [1, 3]] += y0_adj

            all_boxes.append(boxes)
            all_labels.append(labels)
            all_scores.append(scores)

    if len(all_boxes) == 0:
        return {
            'boxes': np.zeros((0, 4)),
            'labels': np.array([], dtype=np.int64),
            'scores': np.array([]),
            'class_names': [],
            'original_size': original_size,
        }

    all_boxes = np.concatenate(all_boxes)
    all_labels = np.concatenate(all_labels)
    all_scores = np.concatenate(all_scores)

    # Merge overlapping detections with batched NMS (per class)
    keep = batched_nms(
        torch.as_tensor(all_boxes, dtype=torch.float32),
        torch.as_tensor(all_scores, dtype=torch.float32),
        torch.as_tensor(all_labels, dtype=torch.int64),
        iou_threshold=nms_threshold,
    ).numpy()

    all_boxes = all_boxes[keep]
    all_labels = all_labels[keep]
    all_scores = all_scores[keep]

    class_names = [CLASS_NAMES.get(label, 'unknown') for label in all_labels]

    return {
        'boxes': all_boxes,
        'labels': all_labels,
        'scores': all_scores,
        'class_names': class_names,
        'original_size': original_size,
    }


def predict(model, image_path, transform, device, confidence_threshold=0.5):
    """
    Run inference on a single image (whole-image resize, no tiling).

    Args:
        model: Trained detection model
        image_path: Path to input image
        transform: Image transforms
        device: Device to run on
        confidence_threshold: Minimum confidence for detections

    Returns:
        Dictionary with boxes, labels, scores, and class names
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (width, height)
    image_np = np.array(image)

    # Apply transforms
    transformed = transform(image=image_np)
    input_tensor = transformed['image'].unsqueeze(0).to(device)

    # Run inference
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)

    # Process outputs
    output = outputs[0]
    boxes = output['boxes'].cpu().numpy()
    labels = output['labels'].cpu().numpy()
    scores = output['scores'].cpu().numpy()

    # Filter by confidence
    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    # Scale boxes back to original image size
    transform_size = (640, 640)  # Match config
    scale_x = original_size[0] / transform_size[0]
    scale_y = original_size[1] / transform_size[1]

    if len(boxes) > 0:
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

    # Get class names
    class_names = [CLASS_NAMES.get(label, 'unknown') for label in labels]

    return {
        'boxes': boxes,
        'labels': labels,
        'scores': scores,
        'class_names': class_names,
        'original_size': original_size
    }


def _merge_overlapping_boxes(predictions, iou_merge_threshold=0.5):
    """
    Merge overlapping same-class detections into single bounding boxes.

    When tiled inference detects the same large object (e.g. a bond pad array)
    across multiple tiles, NMS may leave several partially-overlapping boxes.
    This step unions them into one box per connected cluster.

    Args:
        predictions: Predictions dictionary
        iou_merge_threshold: Minimum IoU to consider two same-class boxes as
                             belonging to the same object

    Returns:
        Predictions with merged boxes
    """
    if len(predictions['boxes']) == 0:
        return predictions

    boxes = predictions['boxes']
    labels = predictions['labels']
    scores = predictions['scores']
    class_names = predictions['class_names']

    # Group detections by label
    unique_labels = set(labels)
    merged_boxes = []
    merged_labels = []
    merged_scores = []
    merged_names = []

    for label_val in unique_labels:
        mask = labels == label_val
        cls_boxes = boxes[mask]
        cls_scores = scores[mask]
        cls_indices = np.where(mask)[0]

        # Find connected clusters using IoU
        n = len(cls_boxes)
        visited = [False] * n
        clusters = []

        for i in range(n):
            if visited[i]:
                continue
            # BFS to find all connected boxes
            cluster = [i]
            visited[i] = True
            queue = [i]
            while queue:
                curr = queue.pop(0)
                for j in range(n):
                    if visited[j]:
                        continue
                    # Check if boxes overlap (IoU or simple intersection)
                    b1 = cls_boxes[curr]
                    b2 = cls_boxes[j]
                    ix1 = max(b1[0], b2[0])
                    iy1 = max(b1[1], b2[1])
                    ix2 = min(b1[2], b2[2])
                    iy2 = min(b1[3], b2[3])
                    iw = max(0, ix2 - ix1)
                    ih = max(0, iy2 - iy1)
                    inter = iw * ih
                    area1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
                    area2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
                    union = area1 + area2 - inter
                    iou = inter / union if union > 0 else 0
                    # Also check if one box is mostly inside the other
                    min_area = min(area1, area2)
                    containment = inter / min_area if min_area > 0 else 0
                    if iou >= iou_merge_threshold or containment > 0.8:
                        cluster.append(j)
                        visited[j] = True
                        queue.append(j)
            clusters.append(cluster)

        # Merge each cluster into a single bounding box
        for cluster in clusters:
            cluster_boxes = cls_boxes[cluster]
            cluster_scores = cls_scores[cluster]
            # Union bounding box
            x1 = cluster_boxes[:, 0].min()
            y1 = cluster_boxes[:, 1].min()
            x2 = cluster_boxes[:, 2].max()
            y2 = cluster_boxes[:, 3].max()
            # Best score in cluster
            best_score = cluster_scores.max()
            best_idx = cls_indices[cluster[np.argmax(cluster_scores)]]

            merged_boxes.append([x1, y1, x2, y2])
            merged_labels.append(label_val)
            merged_scores.append(best_score)
            merged_names.append(class_names[best_idx])

    if len(merged_boxes) == 0:
        return {
            'boxes': np.zeros((0, 4)),
            'labels': np.array([], dtype=np.int64),
            'scores': np.array([]),
            'class_names': [],
            'original_size': predictions['original_size'],
        }

    # Sort by score descending
    order = np.argsort(merged_scores)[::-1]
    return {
        'boxes': np.array(merged_boxes)[order],
        'labels': np.array(merged_labels)[order],
        'scores': np.array(merged_scores)[order],
        'class_names': [merged_names[i] for i in order],
        'original_size': predictions['original_size'],
    }


def filter_predictions(predictions, min_box_area=400, max_box_area=None,
                       min_score=None, max_aspect_ratio=30.0,
                       merge_overlapping=True):
    """
    Post-processing filter to remove spurious detections and merge overlapping
    same-class boxes.

    Args:
        predictions: Output from predict() or predict_tiled()
        min_box_area: Minimum bounding box area in pixels to keep
        max_box_area: Maximum bounding box area (None = no limit)
        min_score: Additional confidence filter (None = no extra filter)
        max_aspect_ratio: Maximum width/height or height/width ratio to keep.
                          Rejects absurdly elongated merged boxes.
        merge_overlapping: If True, merge overlapping same-class boxes

    Returns:
        Filtered predictions dictionary
    """
    if len(predictions['boxes']) == 0:
        return predictions

    boxes = predictions['boxes']
    labels = predictions['labels']
    scores = predictions['scores']
    class_names = predictions['class_names']

    keep = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        area = w * h

        if area < min_box_area:
            continue
        if max_box_area is not None and area > max_box_area:
            continue
        if min_score is not None and scores[i] < min_score:
            continue
        # Reject absurdly elongated boxes (likely merge artifacts)
        if max_aspect_ratio is not None and min(w, h) > 0:
            aspect = max(w, h) / min(w, h)
            if aspect > max_aspect_ratio:
                continue

        keep.append(i)

    if len(keep) == 0:
        return {
            'boxes': np.zeros((0, 4)),
            'labels': np.array([], dtype=np.int64),
            'scores': np.array([]),
            'class_names': [],
            'original_size': predictions['original_size'],
        }

    keep = np.array(keep)
    filtered = {
        'boxes': boxes[keep],
        'labels': labels[keep],
        'scores': scores[keep],
        'class_names': [class_names[i] for i in keep],
        'original_size': predictions['original_size'],
    }

    if merge_overlapping:
        filtered = _merge_overlapping_boxes(filtered)

    return filtered


def draw_predictions(image_path, predictions, output_path=None,
                     show_labels=True):
    """
    Draw bounding boxes on image.

    Args:
        image_path: Path to input image
        predictions: Output from predict()
        output_path: Path to save annotated image (optional)
        show_labels: If True (default), draw class labels and confidence scores.
                     If False, draw clean bounding boxes only.

    Returns:
        Annotated image (numpy array)
    """
    # Define colors for each class (RGB format)
    COLORS = {
        'heating_pad': (0, 255, 0),              # Green
        'input_grating_coupler': (255, 0, 0),    # Red
        'output_grating_coupler': (0, 0, 255),   # Blue
        'grating_coupler': (255, 0, 255),        # Magenta
    }

    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Scale line thickness based on image size
    img_h, img_w = image.shape[:2]
    thickness = max(2, int(min(img_h, img_w) / 400))

    # Draw each detection
    for box, label, score, class_name in zip(
        predictions['boxes'],
        predictions['labels'],
        predictions['scores'],
        predictions['class_names']
    ):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS.get(class_name, (255, 0, 0))

        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # Optionally draw label with background
        if show_labels:
            label_text = f"{class_name}: {score:.2f}"
            font_scale = max(0.4, min(img_h, img_w) / 1500)
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )

            cv2.rectangle(
                image,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1
            )
            cv2.putText(
                image, label_text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), 1
            )

    # Save if output path provided
    if output_path:
        output_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), output_image)
        print(f"Saved annotated image to: {output_path}")

    return image


def get_component_centers(predictions):
    """
    Get center coordinates of detected components.
    Useful for alignment applications.

    Args:
        predictions: Output from predict()

    Returns:
        Dictionary mapping component names to their center coordinates
    """
    centers = {}

    for box, class_name, score in zip(
        predictions['boxes'],
        predictions['class_names'],
        predictions['scores']
    ):
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        if class_name not in centers or score > centers[class_name]['score']:
            centers[class_name] = {
                'center': (center_x, center_y),
                'bbox': (x1, y1, x2, y2),
                'score': score
            }

    return centers


def main():
    parser = argparse.ArgumentParser(description='MZI Component Detector Inference')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or directory of images')
    parser.add_argument('--model', type=str, default='outputs/checkpoints/best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='outputs/predictions',
                        help='Output directory for annotated images')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--no-tile', action='store_true',
                        help='Disable tiled inference (use whole-image resize instead)')
    parser.add_argument('--tile-size', type=int, default=640,
                        help='Tile size in pixels for tiled inference')
    parser.add_argument('--tile-overlap', type=float, default=0.2,
                        help='Overlap fraction between tiles (0..1)')
    parser.add_argument('--no-labels', action='store_true',
                        help='Hide class labels and confidence on output')
    parser.add_argument('--min-box-area', type=int, default=400,
                        help='Minimum bounding box area (px²) to keep')
    args = parser.parse_args()

    # Load config
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, args.config)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model_path = os.path.join(base_dir, args.model)
    num_classes = len(config['classes']) + 1

    print(f"Loading model from: {model_path}")
    model = load_model(
        model_path,
        model_name=config['model']['detection_model'],
        backbone=config['model']['backbone'],
        num_classes=num_classes,
        device=device
    )

    # Setup transforms (only used for non-tiled mode)
    image_size = tuple(config['data']['image_size'])
    transform = get_inference_transform(image_size)

    nms_threshold = config.get('inference', {}).get('nms_threshold', 0.4)

    # Process images
    image_path = Path(args.image)
    output_dir = Path(os.path.join(base_dir, args.output))
    output_dir.mkdir(parents=True, exist_ok=True)

    if image_path.is_dir():
        image_files = list(image_path.glob('*.png')) + list(image_path.glob('*.jpg'))
    else:
        image_files = [image_path]

    mode = "whole-image" if args.no_tile else f"tiled ({args.tile_size}px, {args.tile_overlap:.0%} overlap)"
    print(f"\nProcessing {len(image_files)} image(s) [{mode}]...")

    for img_file in image_files:
        print(f"\nProcessing: {img_file}")

        # Run prediction
        if args.no_tile:
            predictions = predict(model, img_file, transform, device, args.threshold)
        else:
            predictions = predict_tiled(
                model, img_file, device,
                confidence_threshold=args.threshold,
                tile_size=args.tile_size,
                overlap=args.tile_overlap,
                nms_threshold=nms_threshold,
            )

        # Post-processing: filter out small / spurious detections
        predictions = filter_predictions(
            predictions,
            min_box_area=args.min_box_area,
        )

        # Print results
        print(f"  Found {len(predictions['boxes'])} components:")
        for class_name, score in zip(predictions['class_names'], predictions['scores']):
            print(f"    - {class_name}: {score:.3f}")

        # Get component centers (useful for alignment)
        centers = get_component_centers(predictions)
        print("\n  Component centers (for alignment):")
        for component, info in centers.items():
            cx, cy = info['center']
            print(f"    - {component}: ({cx:.1f}, {cy:.1f})")

        # Save annotated image
        output_path = output_dir / f"{img_file.stem}_detected{img_file.suffix}"
        draw_predictions(img_file, predictions, output_path,
                         show_labels=not args.no_labels)


if __name__ == '__main__':
    main()
