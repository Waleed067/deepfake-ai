import cv2

try:
    from mtcnn import MTCNN
    mtcnn_detector = MTCNN()
    face_detector_method = "mtcnn"
except Exception as e:
    print(f"Warning: MTCNN not available: {e}")
    mtcnn_detector = None
    face_detector_method = None

haar_detector = None
if mtcnn_detector is None:
    try:
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        haar_detector = cv2.CascadeClassifier(haar_path)
        if haar_detector.empty():
            haar_detector = None
        else:
            face_detector_method = "haar"
    except Exception as e:
        print(f"Warning: Haar Cascade not available: {e}")
        haar_detector = None


def extract_faces(frame):
    """Detect and return face crops from the frame."""
    if frame is None:
        return []

    faces = []
    try:
        if mtcnn_detector is not None:
            results = mtcnn_detector.detect_faces(frame)
            for face_data in sorted(results, key=lambda r: r['box'][0]):
                x, y, w, h = face_data['box']
                x = max(0, x)
                y = max(0, y)
                w = max(1, w)
                h = max(1, h)
                face = frame[y:y+h, x:x+w]
                if face is None or face.size == 0:
                    continue
                face = cv2.resize(face, (224, 224))
                faces.append(face)
        elif haar_detector is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = haar_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            for x, y, w, h in sorted(detections, key=lambda box: box[0]):
                face = frame[y:y+h, x:x+w]
                if face is None or face.size == 0:
                    continue
                face = cv2.resize(face, (224, 224))
                faces.append(face)
        return faces
    except Exception as e:
        print(f"Face extraction error: {e}")
        return []
