import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from frontend root
_frontend_dir = Path(__file__).resolve().parent.parent.parent
load_dotenv(_frontend_dir / ".env")

# Base directories
SERVER_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = SERVER_DIR.parent

# Model and detector paths (relative from server/)
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    str(SERVER_DIR / ".." / ".." / "mzi_detector" / "outputs" / "checkpoints" / "best_model.pth"),
)
MZI_DETECTOR_PATH = os.getenv(
    "MZI_DETECTOR_PATH",
    str(SERVER_DIR / ".." / ".." / "mzi_detector"),
)
CONFIG_YAML_PATH = os.getenv(
    "CONFIG_YAML_PATH",
    str(Path(MZI_DETECTOR_PATH) / "configs" / "config.yaml"),
)

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.1"))

# Upload / result dirs
UPLOAD_DIR = SERVER_DIR / "uploads"
RESULT_DIR = SERVER_DIR / "results"

# Server settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
