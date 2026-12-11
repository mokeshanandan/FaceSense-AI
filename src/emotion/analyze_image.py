from src.face.face_detector import detect_and_crop_faces
from src.emotion.predictor import predict_face
from src.emotion.stress_predictor import predict_stress


def analyze_image(image):

    faces = detect_and_crop_faces(image)

    if not faces:
        return {
            "error": "No face detected"
        }

    results = []

    for face in faces:

        emotion_prediction = predict_face(face)
        stress_prediction = predict_stress(face)

        if emotion_prediction and stress_prediction:
            results.append({
                "emotion_analysis": emotion_prediction,
                "stress_analysis": stress_prediction
            })

    return {
        "faces_detected": len(results),
        "results": results
    }
