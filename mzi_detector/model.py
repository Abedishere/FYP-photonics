"""
Transfer learning model for MZI component detection.
Uses pretrained backbones with Faster R-CNN for object detection.
"""

import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import fasterrcnn_resnet50_fpn, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


# Class labels mapping
CLASS_NAMES = {
    0: 'background',
    1: 'heating_pad',
    2: 'input_grating_coupler',
    3: 'output_grating_coupler',
    4: 'grating_coupler'
}


def get_fasterrcnn_resnet50(num_classes=3, pretrained=True):
    """
    Get Faster R-CNN with ResNet50-FPN backbone.

    Anchor sizes tuned for small photonic components (grating couplers,
    heater pads) which are often tiny and/or elongated.

    Args:
        num_classes: Number of classes (including background)
        pretrained: Whether to use pretrained weights

    Returns:
        Faster R-CNN model
    """
    # Load pretrained Faster R-CNN
    weights = "DEFAULT" if pretrained else None

    model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    # Replace anchor generator with sizes covering small heating pads (~40px)
    # up to large bond pad arrays (~1000px+).  FPN has 5 feature levels.
    # Aspect ratios include very elongated (0.1, 0.25) for wide/thin
    # grating coupler arrays and bond pad rows.
    anchor_sizes = ((16,), (32,), (64,), (128,), (256,))
    anchor_aspect_ratios = ((0.1, 0.25, 0.5, 1.0, 2.0, 4.0),) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(
        sizes=anchor_sizes,
        aspect_ratios=anchor_aspect_ratios,
    )
    model.rpn.anchor_generator = anchor_generator

    # Rebuild the RPN head to match the new number of anchors per location
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    in_channels = model.backbone.out_channels
    model.rpn.head = RPNHead(in_channels, num_anchors)

    # Replace the classifier head for our number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def get_fasterrcnn_custom_backbone(backbone_name='resnet50', num_classes=3, pretrained=True):
    """
    Create Faster R-CNN with a custom backbone.

    Args:
        backbone_name: Name of the backbone ('resnet50', 'efficientnet_b0')
        num_classes: Number of classes (including background)
        pretrained: Whether to use pretrained backbone

    Returns:
        Faster R-CNN model with custom backbone
    """
    if backbone_name == 'resnet50':
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        # Remove the fully connected layers
        backbone = torch.nn.Sequential(*list(backbone.children())[:-2])
        backbone.out_channels = 2048
    elif backbone_name == 'efficientnet_b0':
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights).features
        backbone.out_channels = 1280
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    # Create anchor generator
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    # Create ROI pooler
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    # Create model
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler
    )

    return model


def get_retinanet(num_classes=3, pretrained=True):
    """
    Get RetinaNet with ResNet50-FPN backbone.

    Args:
        num_classes: Number of classes (including background)
        pretrained: Whether to use pretrained weights

    Returns:
        RetinaNet model
    """
    weights = "DEFAULT" if pretrained else None
    model = retinanet_resnet50_fpn_v2(weights=weights, num_classes=num_classes)
    return model


def get_model(model_name='fasterrcnn', backbone='resnet50', num_classes=3, pretrained=True):
    """
    Factory function to get detection model.

    Args:
        model_name: 'fasterrcnn' or 'retinanet'
        backbone: Backbone architecture name
        num_classes: Number of classes (including background)
        pretrained: Whether to use pretrained weights

    Returns:
        Detection model
    """
    if model_name == 'fasterrcnn':
        if backbone == 'resnet50':
            return get_fasterrcnn_resnet50(num_classes, pretrained)
        else:
            return get_fasterrcnn_custom_backbone(backbone, num_classes, pretrained)
    elif model_name == 'retinanet':
        return get_retinanet(num_classes, pretrained)
    else:
        raise ValueError(f"Unsupported model: {model_name}")


def load_model(checkpoint_path, model_name='fasterrcnn', backbone='resnet50', num_classes=3, device='cuda'):
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file
        model_name: Model architecture name
        backbone: Backbone architecture name
        num_classes: Number of classes
        device: Device to load model on

    Returns:
        Loaded model in eval mode
    """
    model = get_model(model_name, backbone, num_classes, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model
