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
    """Dataset for MZI component detection (heating pad, grating couplers)."""

    CLASS_NAMES = ['heating_pad', 'grating_coupler']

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


class TiledMZIDataset(Dataset):
    """
    Tile-based dataset for MZI component detection.

    Extracts overlapping tiles from full-resolution images so small components
    (grating couplers) are not shrunk below detectable size.  Tiles containing
    grating couplers are oversampled so the model sees them as often as
    heating-pad tiles.
    """

    COUPLER_CATEGORY = 2   # grating_coupler
    HEATER_CATEGORY = 1    # heating_pad

    def __init__(self, images_dir, annotations_dir, tile_size=640,
                 tile_overlap=0.3, transforms=None, min_box_area=64):
        """
        Args:
            images_dir:       Path to images directory
            annotations_dir:  Path to annotations directory (COCO-style JSONs)
            tile_size:        Square tile edge length in pixels
            tile_overlap:     Fractional overlap between adjacent tiles (0..1)
            transforms:       Albumentations transforms (applied per tile)
            min_box_area:     Minimum clipped box area (px²) to keep a GT box
        """
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.transforms = transforms
        self.min_box_area = min_box_area

        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))
        ])

        # Pre-compute all tile positions and their GT content
        self.tiles = []          # list of (img_idx, x0, y0)
        self.tile_targets = []   # list of (boxes_list, labels_list)
        self.tile_classes = []   # 'coupler' | 'heater' | 'background'

        self._precompute_tiles()
        self._build_sampling_weights()

    # ------------------------------------------------------------------ #
    #  Pre-computation
    # ------------------------------------------------------------------ #
    def _load_annotations(self, img_name):
        ann_name = os.path.splitext(img_name)[0] + '.json'
        ann_path = os.path.join(self.annotations_dir, ann_name)
        boxes, labels = [], []
        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                data = json.load(f)
            for ann in data.get('annotations', []):
                x, y, w, h = ann['bbox']
                boxes.append([x, y, x + w, y + h])
                labels.append(ann['category_id'])
        return boxes, labels

    def _precompute_tiles(self):
        stride = int(self.tile_size * (1 - self.tile_overlap))

        for img_idx, img_name in enumerate(self.image_files):
            img_path = os.path.join(self.images_dir, img_name)
            with Image.open(img_path) as im:
                img_w, img_h = im.size

            boxes, labels = self._load_annotations(img_name)

            for y0 in range(0, img_h, stride):
                for x0 in range(0, img_w, stride):
                    # Adjust so tile stays within image
                    x0_adj = min(x0, max(0, img_w - self.tile_size))
                    y0_adj = min(y0, max(0, img_h - self.tile_size))
                    tx1 = x0_adj + self.tile_size
                    ty1 = y0_adj + self.tile_size

                    tile_boxes, tile_labels = [], []
                    has_coupler = False
                    has_heater = False

                    for box, lab in zip(boxes, labels):
                        # Clip box to tile
                        cx1 = max(box[0], x0_adj)
                        cy1 = max(box[1], y0_adj)
                        cx2 = min(box[2], tx1)
                        cy2 = min(box[3], ty1)
                        cw = cx2 - cx1
                        ch = cy2 - cy1
                        if cw <= 0 or ch <= 0:
                            continue
                        if cw * ch < self.min_box_area:
                            continue
                        # Shift to tile-local coordinates
                        tile_boxes.append([cx1 - x0_adj, cy1 - y0_adj,
                                           cx2 - x0_adj, cy2 - y0_adj])
                        tile_labels.append(lab)

                        if lab == self.COUPLER_CATEGORY:
                            has_coupler = True
                        elif lab == self.HEATER_CATEGORY:
                            has_heater = True

                    if has_coupler:
                        cls = 'coupler'
                    elif has_heater:
                        cls = 'heater'
                    else:
                        cls = 'background'

                    self.tiles.append((img_idx, x0_adj, y0_adj))
                    self.tile_targets.append((tile_boxes, tile_labels))
                    self.tile_classes.append(cls)

    def _build_sampling_weights(self):
        """Assign per-tile sampling weights so coupler tiles appear ~equally
        often as heater tiles during training."""
        counts = {'coupler': 0, 'heater': 0, 'background': 0}
        for c in self.tile_classes:
            counts[c] += 1

        n_coupler = max(counts['coupler'], 1)
        n_heater = max(counts['heater'], 1)
        n_bg = max(counts['background'], 1)

        # Target: coupler weight  = heater weight  >> background weight
        # So coupler tiles get upsampled to match the number of heater tiles.
        weight_map = {
            'coupler': n_heater / n_coupler,   # upsample couplers
            'heater': 1.0,
            'background': 0.2 * n_heater / n_bg,  # light background sampling
        }

        self.weights = [weight_map[c] for c in self.tile_classes]
        print(f"[TiledMZIDataset] {len(self.tiles)} tiles  "
              f"(coupler={counts['coupler']}, heater={counts['heater']}, "
              f"bg={counts['background']})")

    # ------------------------------------------------------------------ #
    #  Dataset interface
    # ------------------------------------------------------------------ #
    def __len__(self):
        # Effective epoch length: sum of heater+coupler tiles × 2
        # (so each epoch sees every heater tile once plus an equal number of
        # coupler tiles)
        counts = {'coupler': 0, 'heater': 0, 'background': 0}
        for c in self.tile_classes:
            counts[c] += 1
        return max(counts['heater'] + counts['coupler'], len(self.tiles))

    def __getitem__(self, idx):
        # Weighted random sampling (idx is ignored; WeightedRandomSampler
        # is used externally, but as a fallback we also support direct index)
        if idx < len(self.tiles):
            tile_idx = idx
        else:
            tile_idx = idx % len(self.tiles)

        img_idx, x0, y0 = self.tiles[tile_idx]
        tile_boxes, tile_labels = self.tile_targets[tile_idx]

        # Load image and crop tile
        img_name = self.image_files[img_idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        image_np = np.array(image)

        x1 = x0 + self.tile_size
        y1 = y0 + self.tile_size
        tile = image_np[y0:y1, x0:x1]

        # Pad if tile is smaller than tile_size (image edge)
        th, tw = tile.shape[:2]
        if th < self.tile_size or tw < self.tile_size:
            padded = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
            padded[:th, :tw] = tile
            tile = padded

        boxes = list(tile_boxes)
        labels = list(tile_labels)

        if self.transforms:
            transformed = self.transforms(
                image=tile,
                bboxes=boxes,
                labels=labels,
            )
            tile = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['labels']

        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([tile_idx]),
        }
        return tile, target


def get_train_transforms(image_size=(640, 640)):
    """Get training augmentation transforms.

    NOTE: We only scale pixels to [0..1] here (no ImageNet mean/std).
    Torchvision detection models apply their own internal normalization
    when using pretrained weights, so double-normalizing would shift the
    distribution away from what the backbone expects.
    """
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),  # scale to [0..1] only
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def get_tile_train_transforms():
    """Get training transforms for tiles (no resize — tiles are already tile_size)."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(p=0.3),
        A.RandomScale(scale_limit=(-0.2, 0.2), p=0.3),
        A.PadIfNeeded(min_height=640, min_width=640, border_mode=0, value=0, p=1.0),
        A.CenterCrop(height=640, width=640, p=1.0),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'],
                                min_area=16, min_visibility=0.3))


def get_val_transforms(image_size=(640, 640)):
    """Get validation/test transforms (no augmentation)."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),  # scale to [0..1] only
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def collate_fn(batch):
    """Custom collate function for object detection."""
    return tuple(zip(*batch))
