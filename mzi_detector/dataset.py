"""
Dataset class for MZI component detection.
Supports COCO and YOLO annotation formats.
"""

import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


class MZIDataset(Dataset):
    """Dataset for MZI component detection (heating pad, input/output grating couplers)."""

    CLASS_NAMES = ['heating_pad', 'input_grating_coupler', 'output_grating_coupler']

    def __init__(self, images_dir, annotations_dir, transforms=None, annotation_format='coco'):
        """
        Args:
            images_dir: Path to images directory
            annotations_dir: Path to annotations directory
            transforms: Albumentations transforms
            annotation_format: 'coco' or 'yolo'
        """
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.transforms = transforms
        self.annotation_format = annotation_format

        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)

        # Load annotations
        if self.annotation_format == 'coco':
            boxes, labels = self._load_coco_annotations(img_name)
        else:
            boxes, labels = self._load_yolo_annotations(img_name, image.shape[:2])

        # Apply transforms
        if self.transforms:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                labels=labels
            )
            image = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['labels']

        # Convert to tensors
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx])
        }

        return image, target

    def _load_coco_annotations(self, img_name):
        """Load annotations in COCO format (JSON with bboxes as [x, y, width, height])."""
        ann_name = os.path.splitext(img_name)[0] + '.json'
        ann_path = os.path.join(self.annotations_dir, ann_name)

        boxes = []
        labels = []

        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                data = json.load(f)

            for ann in data.get('annotations', []):
                bbox = ann['bbox']  # [x, y, width, height]
                # Convert to [x_min, y_min, x_max, y_max]
                x_min, y_min, w, h = bbox
                boxes.append([x_min, y_min, x_min + w, y_min + h])
                labels.append(ann['category_id'])

        return boxes, labels

    def _load_yolo_annotations(self, img_name, img_shape):
        """Load annotations in YOLO format (txt with class x_center y_center width height)."""
        ann_name = os.path.splitext(img_name)[0] + '.txt'
        ann_path = os.path.join(self.annotations_dir, ann_name)

        boxes = []
        labels = []
        img_h, img_w = img_shape

        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center, y_center, w, h = map(float, parts[1:5])

                        # Convert normalized YOLO coords to pixel coords
                        x_min = (x_center - w/2) * img_w
                        y_min = (y_center - h/2) * img_h
                        x_max = (x_center + w/2) * img_w
                        y_max = (y_center + h/2) * img_h

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(class_id + 1)  # +1 because 0 is background

        return boxes, labels


def get_train_transforms(image_size=(640, 640)):
    """Get training augmentation transforms."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def get_val_transforms(image_size=(640, 640)):
    """Get validation/test transforms (no augmentation)."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def collate_fn(batch):
    """Custom collate function for object detection."""
    return tuple(zip(*batch))
