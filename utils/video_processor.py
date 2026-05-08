import cv2

def process_video_fast(path):
    cap = cv2.VideoCapture(path)

    results = []
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or count > 10:
            break

        label, conf = predict_face(frame)
        results.append((label, conf))
        count += 1

    cap.release()

    fake = sum(1 for r in results if r[0] == "Fake")
    real = sum(1 for r in results if r[0] == "Real")

    return {"Fake": fake, "Real": real}