"""
Training script for MZI component detector.
"""

import os
import yaml
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from tqdm import tqdm
import argparse
from datetime import datetime

from dataset import (MZIDataset, TiledMZIDataset, get_train_transforms,
                     get_tile_train_transforms, get_val_transforms, collate_fn)
from model import get_model


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0

    progress_bar = tqdm(data_loader, desc=f'Epoch {epoch}')
    for images, targets in progress_bar:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        progress_bar.set_postfix({'loss': losses.item()})

    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    """Evaluate the model."""
    model.train()  # Keep in train mode to get losses
    total_loss = 0

    for images, targets in tqdm(data_loader, desc='Evaluating'):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()

    return total_loss / len(data_loader)


def train(config_path):
    """Main training function."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, config['paths']['data_dir'])

    # Create datasets
    image_size = tuple(config['data']['image_size'])
    tile_size = config['training'].get('tile_size', 640)
    tile_overlap = config['training'].get('tile_overlap', 0.3)

    train_dataset = TiledMZIDataset(
        images_dir=os.path.join(data_dir, 'images/train'),
        annotations_dir=os.path.join(data_dir, 'annotations/train'),
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        transforms=get_tile_train_transforms(),
    )

    val_dataset = MZIDataset(
        images_dir=os.path.join(data_dir, 'images/val'),
        annotations_dir=os.path.join(data_dir, 'annotations/val'),
        transforms=get_val_transforms(image_size)
    )

    print(f"Training tiles: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create data loaders
    num_workers = config['training'].get('num_workers', 0)

    # Weighted sampler so coupler tiles appear as often as heater tiles
    sampler = WeightedRandomSampler(
        weights=train_dataset.weights,
        num_samples=len(train_dataset),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False
    )

    # Create model (num_classes + 1 for background)
    num_classes = len(config['classes']) + 1
    model = get_model(
        model_name=config['model']['detection_model'],
        backbone=config['model']['backbone'],
        num_classes=num_classes,
        pretrained=config['model']['pretrained']
    )
    model.to(device)

    # Setup optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        params,
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # Setup scheduler
    if config['training']['lr_scheduler'] == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=config['training']['lr_step_size'],
            gamma=config['training']['lr_gamma']
        )
    else:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs']
        )

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    checkpoint_dir = os.path.join(base_dir, config['paths']['checkpoint_dir'])
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, config['training']['num_epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{config['training']['num_epochs']}")

        # Train
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        print(f"Training Loss: {train_loss:.4f}")

        # Validate
        if len(val_dataset) > 0:
            val_loss = evaluate(model, val_loader, device)
            print(f"Validation Loss: {val_loss:.4f}")
        else:
            val_loss = train_loss

        # Step scheduler
        scheduler.step()

        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': config
        }

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            print("Saved best model!")
        else:
            patience_counter += 1

        # Save latest model
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest_model.pth'))

        # Early stopping
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MZI component detector')
    default_config = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'config.yaml')
    parser.add_argument('--config', type=str, default=default_config,
                        help='Path to config file')
    args = parser.parse_args()

    train(args.config)
