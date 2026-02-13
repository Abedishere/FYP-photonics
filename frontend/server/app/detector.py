import sys
import yaml
import torch
from pathlib import Path

from . import config

# Add mzi_detector to sys.path so its modules can be imported directly
_mzi_path = str(Path(config.MZI_DETECTOR_PATH).resolve())
if _mzi_path not in sys.path:
    sys.path.insert(0, _mzi_path)

from model import load_model, CLASS_NAMES  # noqa: E402
from inference import predict_tiled, draw_predictions  # noqa: E402

# Module-level state
_model = None
_device = None
_tile_size = 640
_tile_overlap = 0.5
_nms_threshold = 0.4


def init_model():
    """Load model once at startup."""
    global _model, _device, _tile_size, _tile_overlap, _nms_threshold

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read config.yaml for model architecture info
    with open(config.CONFIG_YAML_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    num_classes = len(cfg["classes"]) + 1  # +1 for background

    _model = load_model(
        config.MODEL_PATH,
        model_name=cfg["model"]["detection_model"],
        backbone=cfg["model"]["backbone"],
        num_classes=num_classes,
        device=str(_device),
    )

    _tile_size = cfg.get("training", {}).get("tile_size", 640)
    _tile_overlap = cfg.get("training", {}).get("tile_overlap", 0.5)
    _nms_threshold = cfg.get("inference", {}).get("nms_threshold", 0.4)

    print(f"Model loaded on {_device} (tiled: {_tile_size}px, {_tile_overlap:.0%} overlap)")


def detect(image_path: str, output_path: str, confidence: float | None = None):
    """
    Run tiled detection on an image and save the annotated result.

    Returns the predictions dict.
    """
    if _model is None:
        raise RuntimeError("Model not initialized. Call init_model() first.")

    threshold = confidence if confidence is not None else config.CONFIDENCE_THRESHOLD

    predictions = predict_tiled(
        _model, image_path, _device,
        confidence_threshold=threshold,
        tile_size=_tile_size,
        overlap=_tile_overlap,
        nms_threshold=_nms_threshold,
    )
    draw_predictions(image_path, predictions, output_path)

    return predictions
