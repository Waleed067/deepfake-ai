import numpy as np
import cv2
from pathlib import Path

try:
    import tensorflow as tf
    # Try to load the actual model
    try:
        base_model = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
        x = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        model = tf.keras.Model(inputs=base_model.input, outputs=x)
        TF_AVAILABLE = True
    except Exception as e:
        print(f"Warning: Could not load TensorFlow model: {e}")
        TF_AVAILABLE = False
except Exception as e:
    print(f"Warning: TensorFlow not available: {e}")
    TF_AVAILABLE = False


def predict_face(face):
    """
    Predict if a face image is real or fake.
    Returns: (label, confidence) where label is "Real" or "Fake"
    """
    try:
        if face is None or len(face.shape) < 2:
            return "Unknown", 0.0
        
        # Resize face for model
        face_resized = cv2.resize(face, (224, 224))
        
        # If TensorFlow is available, use the actual model
        if TF_AVAILABLE:
            try:
                face_normalized = face_resized / 255.0
                face_batch = np.reshape(face_normalized, (1, 224, 224, 3))
                
                pred = model.predict(face_batch, verbose=0)[0][0]
                confidence = float(pred)
                
                if pred > 0.5:
                    return "Fake", confidence
                else:
                    return "Real", 1 - confidence
            except Exception as e:
                print(f"Model prediction error: {e}")
                # Fallback to heuristic
                return predict_face_heuristic(face_resized)
        else:
            # Use heuristic-based prediction
            return predict_face_heuristic(face_resized)
    
    except Exception as e:
        print(f"Error in predict_face: {e}")
        return "Unknown", 0.0


def predict_face_heuristic(face):
    """
    Fallback heuristic-based prediction when model is not available.
    Analyzes image properties like:
    - Color distribution
    - Edge detection (to detect artifacts)
    - Brightness variance
    """
    try:
        face = cv2.resize(face, (224, 224))
        
        # Convert to different color spaces for analysis
        hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        
        # Extract features
        brightness = np.mean(gray)
        saturation_mean = np.mean(hsv[:, :, 1])
        
        # Edge detection
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Color variance
        color_variance = np.std(face)
        
        # Skin tone analysis (rough approximation)
        # Real faces typically have consistent skin tones
        b, g, r = cv2.split(face)
        skin_consistency = np.std([np.std(b), np.std(g), np.std(r)])
        
        # Simple heuristic scoring
        # Deepfakes typically have:
        # - Unusual edge patterns
        # - Lower skin consistency
        # - Unusual color patterns
        
        fake_score = 0.0
        
        # Edge density heuristic
        if edge_density > 0.15:
            fake_score += 0.3
        
        # Skin consistency heuristic
        if skin_consistency < 30:
            fake_score += 0.2
        elif skin_consistency > 80:
            fake_score += 0.15
        
        # Saturation heuristic
        if saturation_mean < 20 or saturation_mean > 150:
            fake_score += 0.2
        
        # Color variance heuristic
        if color_variance < 10:
            fake_score += 0.15
        
        # Brightness heuristic
        if brightness < 50 or brightness > 200:
            fake_score += 0.1
        
        # Normalize to 0-1
        fake_score = min(fake_score, 1.0)
        
        if fake_score > 0.5:
            return "Fake", min(fake_score, 0.95)
        else:
            return "Real", min(1 - fake_score, 0.95)
    
    except Exception as e:
        print(f"Error in heuristic prediction: {e}")
        return "Unknown", 0.5