# MZI Component Detector — Frontend

Upload a photonic chip image and get back the image with detected components (heating pads, input/output grating couplers) highlighted with bounding boxes.

## Quick start

### Windows (PowerShell)
```
.\start.ps1
```

### Windows (Command Prompt)
```
start.bat
```

The scripts will:
1. Install Python dependencies (first run)
2. Install Node dependencies (first run)
3. Start the backend on `http://localhost:8000`
4. Start the frontend on `http://localhost:5173`

Open `http://localhost:5173` in your browser.

## Manual start

**Backend:**
```
cd server
pip install -r requirements.txt
python main.py
```

**Frontend:**
```
cd client
npm install
npm run dev
```

## Configuration

Copy `.env.example` to `.env` in the `frontend/` folder and edit as needed. Defaults point to the existing `mzi_detector/` checkpoint.
