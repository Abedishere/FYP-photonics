"""
Crop composite multi-panel figures into individual panels.
This generates focused training images from composite figure images,
which dramatically improves model performance since the model won't
be confused by panels at different scales/magnifications.

Also generates matching COCO-format annotation files for each crop.
"""

import os
import json
import numpy as np
from PIL import Image
from pathlib import Path
import argparse


# Define crop regions for known images.
# Format: {image_stem: [(panel_name, x, y, w, h), ...]}
# Coordinates are (left, top, width, height) in pixels.
CROP_DEFINITIONS = {
    "nature_srep39058_fig2_full_res": [
        # Panel (b) - the main optical microscope view of the MZI chip
        ("nature_panel_b", 0, 468, 1575, 620),
    ],
    "img": [
        # Panel (a) - the chip top-down view
        ("img_panel_a", 0, 0, 500, 180),
    ],
}


def crop_and_adjust_annotations(image_path, annotations_path, output_images_dir,
                                 output_annotations_dir, crop_defs):
    """
    Crop an image into panels and adjust annotations to match.

    Args:
        image_path: Path to the source image
        annotations_path: Path to the COCO-format annotation JSON
        output_images_dir: Directory to save cropped images
        output_annotations_dir: Directory to save adjusted annotations
        crop_defs: List of (panel_name, x, y, w, h) tuples
    """
    img = Image.open(image_path)
    img_np = np.array(img)
    img_w, img_h = img.size

    # Load annotations
    with open(annotations_path, 'r') as f:
        data = json.load(f)

    annotations = data.get('annotations', [])

    for panel_name, cx, cy, cw, ch in crop_defs:
        # Crop the image
        cropped = img.crop((cx, cy, cx + cw, cy + ch))

        # Determine output format
        ext = image_path.suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            out_ext = '.jpg'
        else:
            out_ext = '.png'

        out_img_path = Path(output_images_dir) / f"{panel_name}{out_ext}"
        cropped.save(str(out_img_path))
        print(f"  Saved cropped image: {out_img_path} ({cw}x{ch})")

        # Adjust annotations - only keep boxes that overlap with this crop
        adjusted_annotations = []
        for ann in annotations:
            bbox = ann['bbox']  # [x, y, width, height] in COCO format
            bx, by, bw, bh = bbox

            # Box corners in original image coords
            bx1, by1 = bx, by
            bx2, by2 = bx + bw, by + bh

            # Crop region corners
            cx1, cy1 = cx, cy
            cx2, cy2 = cx + cw, cy + ch

            # Check overlap
            overlap_x1 = max(bx1, cx1)
            overlap_y1 = max(by1, cy1)
            overlap_x2 = min(bx2, cx2)
            overlap_y2 = min(by2, cy2)

            if overlap_x1 < overlap_x2 and overlap_y1 < overlap_y2:
                # Compute overlap area vs original box area
                overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                box_area = bw * bh
                overlap_ratio = overlap_area / box_area if box_area > 0 else 0

                # Only keep if at least 50% of the box is within the crop
                if overlap_ratio >= 0.5:
                    # Adjust coordinates to crop-relative
                    new_x = overlap_x1 - cx
                    new_y = overlap_y1 - cy
                    new_w = overlap_x2 - overlap_x1
                    new_h = overlap_y2 - overlap_y1

                    adjusted_annotations.append({
                        'category_id': ann['category_id'],
                        'bbox': [int(new_x), int(new_y), int(new_w), int(new_h)]
                    })

        # Save adjusted annotations
        out_ann_path = Path(output_annotations_dir) / f"{panel_name}.json"
        out_data = {
            'image': f"{panel_name}{out_ext}",
            'annotations': adjusted_annotations
        }

        with open(str(out_ann_path), 'w') as f:
            json.dump(out_data, f, indent=2)

        print(f"  Saved annotations: {out_ann_path} ({len(adjusted_annotations)} annotations)")


def main():
    parser = argparse.ArgumentParser(description='Crop composite figures into panels')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Path to data directory (default: mzi_detector/data)')
    args = parser.parse_args()

    base_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent
    data_dir = Path(args.data_dir) if args.data_dir else base_dir / 'data'

    for split in ['train', 'val']:
        images_dir = data_dir / 'images' / split
        annotations_dir = data_dir / 'annotations' / split

        if not images_dir.exists():
            print(f"Skipping {split}: {images_dir} not found")
            continue

        print(f"\nProcessing {split} split...")

        for img_file in sorted(images_dir.iterdir()):
            if img_file.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                continue

            stem = img_file.stem
            if stem not in CROP_DEFINITIONS:
                print(f"  No crop definitions for {img_file.name}, skipping")
                continue

            ann_path = annotations_dir / f"{stem}.json"
            if not ann_path.exists():
                print(f"  No annotations for {img_file.name}, skipping")
                continue

            print(f"\n  Processing: {img_file.name}")
            crop_and_adjust_annotations(
                img_file, ann_path,
                images_dir, annotations_dir,
                CROP_DEFINITIONS[stem]
            )

    print("\nDone! New cropped images and annotations have been added to the dataset.")
    print("You can now retrain the model with the additional focused images.")


if __name__ == '__main__':
    main()
