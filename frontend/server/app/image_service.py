import uuid
from pathlib import Path

from . import config
from .detector import detect


def process_upload(file_bytes: bytes, original_filename: str) -> dict:
    """
    Save uploaded image, run detection, return metadata and result path.
    """
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(original_filename).suffix or ".png"
    unique_id = uuid.uuid4().hex[:12]
    upload_name = f"{unique_id}{suffix}"
    result_name = f"{unique_id}_detected{suffix}"

    upload_path = config.UPLOAD_DIR / upload_name
    result_path = config.RESULT_DIR / result_name

    upload_path.write_bytes(file_bytes)

    predictions = detect(str(upload_path), str(result_path))

    detections = []
    for class_name, score in zip(predictions["class_names"], predictions["scores"]):
        detections.append({"class": class_name, "confidence": float(score)})

    return {
        "result_filename": result_name,
        "result_url": f"/result/{result_name}",
        "detections": detections,
        "count": len(detections),
    }
