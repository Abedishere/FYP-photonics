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

from model import load_model, CLASS_NAMES


def get_inference_transform(image_size=(640, 640)):
    """Get inference transforms."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def predict(model, image_path, transform, device, confidence_threshold=0.5):
    """
    Run inference on a single image.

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


def draw_predictions(image_path, predictions, output_path=None):
    """
    Draw bounding boxes on image.

    Args:
        image_path: Path to input image
        predictions: Output from predict()
        output_path: Path to save annotated image (optional)

    Returns:
        Annotated image (numpy array)
    """
    # Define colors for each class (BGR format)
    COLORS = {
        'heating_pad': (0, 255, 0),           # Green
        'input_grating_coupler': (255, 0, 0),  # Blue
        'output_grating_coupler': (0, 0, 255)  # Red
    }

    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Draw each detection
    for box, label, score, class_name in zip(
        predictions['boxes'],
        predictions['labels'],
        predictions['scores'],
        predictions['class_names']
    ):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS.get(class_name, (128, 128, 128))

        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # Draw label with background
        label_text = f"{class_name}: {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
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
            0.5, (255, 255, 255), 1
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

    # Setup transforms
    image_size = tuple(config['data']['image_size'])
    transform = get_inference_transform(image_size)

    # Process images
    image_path = Path(args.image)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if image_path.is_dir():
        image_files = list(image_path.glob('*.png')) + list(image_path.glob('*.jpg'))
    else:
        image_files = [image_path]

    print(f"\nProcessing {len(image_files)} image(s)...")

    for img_file in image_files:
        print(f"\nProcessing: {img_file}")

        # Run prediction
        predictions = predict(model, img_file, transform, device, args.threshold)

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
        draw_predictions(img_file, predictions, output_path)


if __name__ == '__main__':
    main()
