"""
FastAPI backend for helmet detection service
Integrates with YOLOv8 helmet detector
"""

import os
import io
import base64
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import sys

# Add parent directory to path to import helmet detector
sys.path.append(str(Path(__file__).parent.parent))
from helmet_detector import HelmetDetector

# Global detector instance
detector = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the helmet detector on startup"""
    global detector
    try:
        model_path = Path(__file__).parent.parent / "yolov8n.pt"
        detector = HelmetDetector(str(model_path), conf=0.4)
        print("✅ Helmet detector initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        detector = None
    yield

app = FastAPI(title="Helmet Detection API", version="1.0.0", lifespan=lifespan)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class DetectionResult(BaseModel):
    label: str
    confidence: float
    box: List[int]  # [x1, y1, x2, y2]

class DetectionResponse(BaseModel):
    success: bool
    detections: List[DetectionResult]
    helmet_count: int
    no_helmet_count: int
    image_width: int
    image_height: int
    message: str

@app.get("/")
async def root():
    """Health check endpoint"""
    print("[DEBUG] Root endpoint accessed")
    return {"status": "healthy", "detector_loaded": detector is not None}

@app.get("/health")
async def health_check():
    """Detailed health check"""
    print("[DEBUG] Health endpoint accessed")
    return {
        "status": "healthy" if detector else "unhealthy",
        "detector_loaded": detector is not None,
        "model_classes": list(detector.class_names.values()) if detector else []
    }

def decode_image(image_data: bytes) -> np.ndarray:
    """Decode image bytes to OpenCV format"""
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img

def encode_image_to_base64(image: np.ndarray) -> str:
    """Encode OpenCV image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

@app.post("/detect", response_model=DetectionResponse)
async def detect_helmets(file: UploadFile = File(...)):
    """
    Detect helmets in uploaded image
    Returns detection results and annotated image
    """
    print(f"[DEBUG] Received detection request for file: {file.filename}")
    print(f"[DEBUG] Content type: {file.content_type}")
    print(f"[DEBUG] File size: {file.size if hasattr(file, 'size') else 'Unknown'}")
    
    if not detector:
        print("[DEBUG] Detector not initialized")
        raise HTTPException(status_code=503, detail="Helmet detector not initialized")
    
    if not file.content_type.startswith('image/'):
        print(f"[DEBUG] Invalid content type: {file.content_type}")
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and decode image
        image_data = await file.read()
        print(f"[DEBUG] Read {len(image_data)} bytes of image data")
        
        img = decode_image(image_data)
        print(f"[DEBUG] Decoded image shape: {img.shape}")
        
        # Run detection
        detections = detector.detect(img)
        print(f"[DEBUG] Found {len(detections)} detections")
        
        # Process results
        helmet_count = sum(1 for d in detections if d["label"] == "helmet")
        no_helmet_count = sum(1 for d in detections if d["label"] == "no_helmet")
        
        # Convert to response format
        detection_results = []
        for det in detections:
            detection_results.append(DetectionResult(
                label=det["label"],
                confidence=det["conf"],
                box=list(det["box"])
            ))
        
        # Annotate image
        annotated_img = detector.draw(img, detections)
        annotated_base64 = encode_image_to_base64(annotated_img)
        
        # Determine status message
        if no_helmet_count == 0 and helmet_count > 0:
            message = "✅ All workers wearing helmets"
        elif no_helmet_count > 0:
            message = f"⚠️ {no_helmet_count} worker(s) without helmets"
        else:
            message = "🔍 No workers detected"
        
        print(f"[DEBUG] Detection complete: {helmet_count} helmets, {no_helmet_count} no_helmets")
        print(f"[DEBUG] Sending response with {len(detection_results)} detections")
        
        return DetectionResponse(
            success=True,
            detections=detection_results,
            helmet_count=helmet_count,
            no_helmet_count=no_helmet_count,
            image_width=img.shape[1],
            image_height=img.shape[0],
            message=message
        )
        
    except Exception as e:
        print(f"[DEBUG] Detection error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@app.post("/detect-visual")
async def detect_helmets_visual(file: UploadFile = File(...)):
    """
    Detect helmets and return annotated image as base64
    """
    if not detector:
        raise HTTPException(status_code=503, detail="Helmet detector not initialized")
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        img = decode_image(image_data)
        detections = detector.detect(img)
        annotated_img = detector.draw(img, detections)
        annotated_base64 = encode_image_to_base64(annotated_img)
        
        return {
            "success": True,
            "annotated_image": f"data:image/jpeg;base64,{annotated_base64}",
            "detections_count": len(detections)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
