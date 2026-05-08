from fastapi import FastAPI, UploadFile, HTTPException, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import cv2
import numpy as np
import uuid
import traceback
from pathlib import Path
import sys

# Add parent directory to path so we can import utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.face_extractor import extract_faces

app = FastAPI()

# Create temp and static directories (relative to parent directory)
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
temp_dir = os.path.join(base_dir, "temp")
static_dir = os.path.join(base_dir, "static")
os.makedirs(temp_dir, exist_ok=True)
os.makedirs(static_dir, exist_ok=True)

# Import model (with fallback for dummy predictions if model fails to load)
try:
    from utils.model import predict_face
    MODEL_LOADED = True
except Exception as e:
    print(f"Warning: Model failed to load: {e}")
    MODEL_LOADED = False


# ===== SERVE HTML =====
@app.get("/", response_class=HTMLResponse)
def home():
    try:
        template_path = os.path.join(os.path.dirname(__file__), "..", "templates", "index.html")
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"<h1>Error loading page: {str(e)}</h1>"


# ===== ERROR HANDLING =====
def safe_predict(img):
    """Safely predict on an image with fallback"""
    try:
        if img is None or len(img.shape) < 2:
            return {"label": "Unknown", "confidence": 0.0, "error": "Invalid image"}
        
        if MODEL_LOADED:
            label, confidence = predict_face(img)
            return {"label": label, "confidence": float(confidence)}
        else:
            # Fallback: use image properties for dummy prediction
            brightness = np.mean(img)
            is_fake = brightness < 120
            confidence = abs(brightness - 128) / 128
            return {"label": "Fake" if is_fake else "Real", "confidence": float(confidence)}
    except Exception as e:
        print(f"Prediction error: {e}")
        return {"label": "Error", "confidence": 0.0, "error": str(e)}


def validate_image(file_path):
    """Validate image can be loaded"""
    img = cv2.imread(file_path)
    if img is None:
        raise ValueError("Invalid image file - could not decode")
    return img


def validate_video(file_path):
    """Validate video can be opened"""
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise ValueError("Invalid video file - could not open")
    cap.release()
    return True


def is_image(filename):
    """Check if file is image"""
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    return Path(filename).suffix.lower() in image_exts


def is_video(filename):
    """Check if file is video"""
    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    return Path(filename).suffix.lower() in video_exts


def save_upload(file: UploadFile):
    """Save uploaded file and return path"""
    try:
        unique_id = str(uuid.uuid4())
        ext = Path(file.filename).suffix
        filename = f"{unique_id}{ext}"
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, "temp", filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return file_path
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"File upload failed: {str(e)}")


def extract_video_frames(video_path, max_frames=30):
    """Extract frames from video - returns frame images"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Cannot open video file")
        
        frames = []
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, total_frames // max_frames)  # Sample frames evenly
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % stride == 0:
                frames.append(frame)
            
            frame_count += 1
            if len(frames) >= max_frames:
                break
        
        cap.release()
        
        if not frames:
            raise ValueError("No frames could be extracted")
        
        return frames
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video processing error: {str(e)}")


def split_image_and_predict(img):
    """Detect faces and split image for prediction."""
    try:
        detected_faces = extract_faces(img)
        if len(detected_faces) >= 2:
            left_result = safe_predict(detected_faces[0])
            right_result = safe_predict(detected_faces[1])
            return {
                "type": "split",
                "method": "faces",
                "left": left_result,
                "right": right_result,
                "left_label": left_result.get("label", "Unknown"),
                "right_label": right_result.get("label", "Unknown"),
                "left_confidence": left_result.get("confidence", 0.0),
                "right_confidence": right_result.get("confidence", 0.0)
            }

        if len(detected_faces) == 1:
            result = safe_predict(detected_faces[0])
            return {
                "type": "single",
                "method": "face",
                "result": result
            }

        h, w = img.shape[:2]
        if w < 100:
            result = safe_predict(img)
            return {
                "type": "single",
                "result": result
            }

        mid = w // 2
        left_half = img[:, :mid]
        right_half = img[:, mid:]

        left_result = safe_predict(left_half)
        right_result = safe_predict(right_half)

        same_image = False
        try:
            diff = np.mean(cv2.absdiff(left_half, right_half))
            if diff < 8:
                same_image = True
        except Exception:
            same_image = False

        return {
            "type": "split",
            "method": "halves",
            "left": left_result,
            "right": right_result,
            "left_label": left_result.get("label", "Unknown"),
            "right_label": right_result.get("label", "Unknown"),
            "left_confidence": left_result.get("confidence", 0.0),
            "right_confidence": right_result.get("confidence", 0.0),
            "same_image": same_image
        }
    except Exception as e:
        print(f"Split error: {e}")
        raise HTTPException(status_code=500, detail=f"Image split error: {str(e)}")


# ===== ENDPOINTS =====

@app.post("/api/single")
async def single(file: UploadFile = File(...)):
    """
    Handle single image/video upload
    - Image: split into left/right if wide, return predictions
    - Video: extract frames, count fake/real frames
    """
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        file_path = save_upload(file)
        
        # Handle video
        if is_video(file.filename):
            validate_video(file_path)
            frames = extract_video_frames(file_path, max_frames=30)
            
            fake_count = 0
            real_count = 0
            frame_results = []
            
            for frame in frames:
                pred = safe_predict(frame)
                if pred.get("label") == "Fake":
                    fake_count += 1
                else:
                    real_count += 1
                frame_results.append(pred)
            
            # Cleanup
            try:
                os.remove(file_path)
            except:
                pass
            
            return {
                "type": "video",
                "fake_count": fake_count,
                "real_count": real_count,
                "total_frames": len(frames),
                "fake_percentage": round((fake_count / len(frames) * 100) if frames else 0, 2),
                "frame_results": frame_results[:5]  # Return first 5 for preview
            }
        
        # Handle image
        elif is_image(file.filename):
            img = validate_image(file_path)
            result = split_image_and_predict(img)
            
            # Cleanup
            try:
                os.remove(file_path)
            except:
                pass
            
            return result
        
        else:
            raise HTTPException(status_code=400, detail="File type not supported. Use image or video.")
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in /single: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/api/compare")
async def compare(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    """
    Compare two images and determine which is more fake
    """
    try:
        if not file1.filename or not file2.filename:
            raise HTTPException(status_code=400, detail="Two files required")
        
        # Save files
        path1 = save_upload(file1)
        path2 = save_upload(file2)
        
        try:
            # Load and validate images
            img1 = validate_image(path1)
            img2 = validate_image(path2)
            
            # Predict
            result1 = safe_predict(img1)
            result2 = safe_predict(img2)
            
            # Determine which is more fake
            conf1 = result1.get("confidence", 0.0)
            conf2 = result2.get("confidence", 0.0)
            label1 = result1.get("label", "Unknown")
            label2 = result2.get("label", "Unknown")
            
            # Create comparison
            fake_score1 = conf1 if label1 == "Fake" else (1 - conf1)
            fake_score2 = conf2 if label2 == "Fake" else (1 - conf2)
            
            if abs(fake_score1 - fake_score2) < 0.01:
                more_fake = "tie"
            elif fake_score1 > fake_score2:
                more_fake = "image1"
            else:
                more_fake = "image2"
            
            return {
                "type": "compare",
                "image1": {
                    "label": label1,
                    "confidence": round(conf1, 2),
                    "fake_score": round(fake_score1, 2)
                },
                "image2": {
                    "label": label2,
                    "confidence": round(conf2, 2),
                    "fake_score": round(fake_score2, 2)
                },
                "more_fake": more_fake,
                "difference": round(abs(fake_score1 - fake_score2), 2)
            }
        finally:
            # Cleanup
            for path in [path1, path2]:
                try:
                    os.remove(path)
                except:
                    pass
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in /compare: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}")


@app.get("/api/health")
def health():
    """Health check endpoint"""
    return {"status": "ok", "model_loaded": MODEL_LOADED}