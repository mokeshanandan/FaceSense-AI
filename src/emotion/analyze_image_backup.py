from src.face.face_detector import detect_and_crop_faces
from src.emotion.predictor import predict_face


def analyze_image(image):

    faces = detect_and_crop_faces(image)

    if not faces:
        return {
            "error": "No face detected"
        }

    results = []

    for face in faces:
        prediction = predict_face(face)

        if prediction:
            results.append(prediction)

    return {
        "faces_detected": len(results),
        "results": results
    }
