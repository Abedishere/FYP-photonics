"""
Simple labeling tool for annotating MZI images.
Creates annotations in COCO format for training the detector.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
import argparse


class LabelingTool:
    """Interactive tool for labeling MZI components."""

    CLASSES = ['heating_pad', 'input_grating_coupler', 'output_grating_coupler']
    COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]  # BGR

    def __init__(self, images_dir, annotations_dir):
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)

        self.image_files = sorted([
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        ])

        self.current_idx = 0
        self.current_class = 0
        self.drawing = False
        self.start_point = None
        self.current_box = None
        self.annotations = []

    def load_annotations(self, image_path):
        """Load existing annotations for an image."""
        ann_path = self.annotations_dir / f"{image_path.stem}.json"
        if ann_path.exists():
            with open(ann_path, 'r') as f:
                data = json.load(f)
                return data.get('annotations', [])
        return []

    def save_annotations(self, image_path):
        """Save annotations in COCO format."""
        ann_path = self.annotations_dir / f"{image_path.stem}.json"

        data = {
            'image': image_path.name,
            'annotations': self.annotations
        }

        with open(ann_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved annotations to: {ann_path}")

    def draw_annotations(self, image):
        """Draw all annotations on the image."""
        display = image.copy()

        # Draw existing annotations
        for ann in self.annotations:
            bbox = ann['bbox']
            class_id = ann['category_id'] - 1
            x, y, w, h = map(int, bbox)

            color = self.COLORS[class_id]
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)

            label = self.CLASSES[class_id]
            cv2.putText(display, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw current box being drawn
        if self.current_box:
            x1, y1, x2, y2 = self.current_box
            color = self.COLORS[self.current_class]
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        return display

    def draw_ui(self, display):
        """Draw UI elements."""
        h, w = display.shape[:2]

        # Draw class selector
        y_offset = 30
        cv2.putText(display, "Classes (1-3 to select):", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        for i, class_name in enumerate(self.CLASSES):
            y_offset += 25
            prefix = ">" if i == self.current_class else " "
            cv2.putText(display, f"{prefix} {i+1}: {class_name}", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS[i], 1)

        # Draw instructions
        instructions = [
            "Left-click + drag: Draw box",
            "Right-click: Delete last box",
            "1-3: Select class",
            "N: Next image",
            "P: Previous image",
            "S: Save annotations",
            "Q: Quit"
        ]

        y_offset = h - 20 * len(instructions) - 10
        for instr in instructions:
            cv2.putText(display, instr, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += 20

        # Draw image counter
        counter = f"Image {self.current_idx + 1}/{len(self.image_files)}"
        cv2.putText(display, counter, (w - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return display

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.current_box = None

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current_box = (*self.start_point, x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing and self.start_point:
                x1, y1 = self.start_point
                x2, y2 = x, y

                # Normalize coordinates
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)

                # Only add if box has some size
                if (x_max - x_min) > 10 and (y_max - y_min) > 10:
                    annotation = {
                        'category_id': self.current_class + 1,
                        'bbox': [x_min, y_min, x_max - x_min, y_max - y_min]
                    }
                    self.annotations.append(annotation)

            self.drawing = False
            self.start_point = None
            self.current_box = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Delete last annotation
            if self.annotations:
                self.annotations.pop()

    def run(self):
        """Run the labeling tool."""
        if not self.image_files:
            print("No images found in the specified directory!")
            return

        cv2.namedWindow('MZI Labeling Tool')
        cv2.setMouseCallback('MZI Labeling Tool', self.mouse_callback)

        while True:
            # Load current image
            image_path = self.image_files[self.current_idx]
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not load: {image_path}")
                self.current_idx = (self.current_idx + 1) % len(self.image_files)
                continue

            # Load existing annotations
            self.annotations = self.load_annotations(image_path)

            print(f"\nEditing: {image_path.name}")
            print(f"Current annotations: {len(self.annotations)}")

            while True:
                # Draw everything
                display = self.draw_annotations(image)
                display = self.draw_ui(display)

                cv2.imshow('MZI Labeling Tool', display)

                key = cv2.waitKey(30) & 0xFF

                if key == ord('q'):
                    cv2.destroyAllWindows()
                    return

                elif key == ord('s'):
                    self.save_annotations(image_path)

                elif key == ord('n'):
                    self.save_annotations(image_path)
                    self.current_idx = (self.current_idx + 1) % len(self.image_files)
                    break

                elif key == ord('p'):
                    self.save_annotations(image_path)
                    self.current_idx = (self.current_idx - 1) % len(self.image_files)
                    break

                elif key == ord('1'):
                    self.current_class = 0
                elif key == ord('2'):
                    self.current_class = 1
                elif key == ord('3'):
                    self.current_class = 2


def main():
    parser = argparse.ArgumentParser(description='MZI Labeling Tool')
    parser.add_argument('--images', type=str, required=True,
                        help='Path to images directory')
    parser.add_argument('--annotations', type=str, required=True,
                        help='Path to save annotations')
    args = parser.parse_args()

    tool = LabelingTool(args.images, args.annotations)
    tool.run()


if __name__ == '__main__':
    main()
