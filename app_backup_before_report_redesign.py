import os
import cv2
import gradio as gr

from pathlib import Path
from datetime import datetime
from collections import defaultdict

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

from src.emotion.analyze_image import analyze_image
from src.face.face_mesh import draw_face_mesh


# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "results" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DRAW FACIAL MESH AND DOMINANT EXPRESSION
# --------------------------------------------------

def create_annotated_image(image, dominant, percentage):

    output = draw_face_mesh(image.copy())

    height, width = output.shape[:2]

    cv2.rectangle(
        output,
        (10, 10),
        (min(width - 10, 430), 75),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"Expression: {dominant}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Score: {percentage:.2f}%",
        (20, 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

def create_pdf(emotion_scores, expression_scores,
               stress_score, dominant, face_count,
               source, annotated_image):

    from reportlab.platypus import Image as PDFImage

    filename = REPORT_DIR / (
        f"FaceSense_Report_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.pdf"
    )

    image_path = REPORT_DIR / "report_annotated.png"
    cv2.imwrite(str(image_path), annotated_image)

    doc = SimpleDocTemplate(str(filename), pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(
        "FACESENSE AI - ANALYSIS REPORT",
        styles["Title"]
    ))

    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        f"Input Type: {source}", styles["Normal"]
    ))

    elements.append(Paragraph(
        f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
        styles["Normal"]
    ))

    elements.append(Paragraph(
        f"Face observations: {face_count}",
        styles["Normal"]
    ))

    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        "Annotated Facial Image", styles["Heading2"]
    ))

    elements.append(PDFImage(
        str(image_path), width=350, height=250
    ))

    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        "Seven-Class Emotion Analysis", styles["Heading2"]
    ))

    data = [["Emotion", "Score"]]

    for name, score in emotion_scores.items():
        data.append([name, f"{score:.2f}%"])

    elements.append(Table(data, colWidths=[250, 120]))
    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        "Four-Class CASME Expression Analysis",
        styles["Heading2"]
    ))

    data = [["Expression", "Score"]]

    for name, score in expression_scores.items():
        data.append([name, f"{score:.2f}%"])

    elements.append(Table(data, colWidths=[250, 120]))
    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        f"Experimental Stress-Related Score: {stress_score:.2f}%",
        styles["Heading2"]
    ))

    elements.append(Paragraph(
        f"Dominant Emotion: {dominant}",
        styles["Normal"]
    ))

    elements.append(Spacer(1, 15))

    elements.append(Paragraph(
        "IMPORTANT LIMITATION", styles["Heading2"]
    ))

    elements.append(Paragraph(
        "The stress-related score is calculated from the "
        "Tense and Repression model outputs. This is an "
        "experimental facial-expression indicator, not a "
        "clinically validated measurement of psychological "
        "stress. The four-class model has limited test "
        "performance and requires further validation.",
        styles["Normal"]
    ))

    doc.build(elements)

    return str(filename)


# --------------------------------------------------
# FORMAT RESULTS
# --------------------------------------------------

def format_result(frame_results, source, display_image):

    if not frame_results:
        return (
            "No face detected. Please try another image or video.",
            None,
            None
        )

    emotion_values = defaultdict(list)
    expression_values = defaultdict(list)
    stress_values = []

    for result in frame_results:

        emotion_data = result["emotion_analysis"]
        stress_data = result["stress_analysis"]

        for name, score in emotion_data["scores"].items():
            emotion_values[name].append(score)

        for name, score in stress_data["expression_scores"].items():
            expression_values[name].append(score)

        stress_values.append(stress_data["stress_score"])

    emotion_scores = {
        name: sum(values) / len(values)
        for name, values in emotion_values.items()
    }

    expression_scores = {
        name: sum(values) / len(values)
        for name, values in expression_values.items()
    }

    average_stress = sum(stress_values) / len(stress_values)

    dominant = max(emotion_scores, key=emotion_scores.get)

    output = "# FACESENSE AI - ANALYSIS\n\n"

    output += "## SEVEN-CLASS EMOTION ANALYSIS\n\n"

    for name, score in emotion_scores.items():
        output += f"**{name}:** {score:.2f}%  \n"

    output += f"\n**Dominant Emotion:** {dominant}\n"

    output += "\n## FOUR-CLASS CASME ANALYSIS\n\n"

    for name, score in expression_scores.items():
        output += f"**{name}:** {score:.2f}%  \n"

    output += (
        f"\n## EXPERIMENTAL STRESS-RELATED SCORE: "
        f"{average_stress:.2f}%\n"
    )

    output += (
        "\nCalculated as Tense + Repression model scores. "
        "This is an experimental facial-expression indicator, "
        "not a validated psychological stress measurement.\n"
    )

    output += f"\n**Face observations:** {len(frame_results)}\n"

    output += (
        "\n*Model scores are not calibrated probabilities. "
        "The four-class model requires further validation.*"
    )

    annotated_image = create_annotated_image(
        display_image,
        dominant,
        emotion_scores[dominant]
    )

    pdf_path = create_pdf(
        emotion_scores,
        expression_scores,
        average_stress,
        dominant,
        len(frame_results),
        source,
        cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
    )

    return output, annotated_image, pdf_path

# --------------------------------------------------
# PHOTO ANALYSIS
# --------------------------------------------------

def analyze_photo(image_path):

    if not image_path:
        return "Please upload a photo.", None, None

    image = cv2.imread(str(image_path))

    if image is None:
        return "Unable to read the image.", None, None

    result = analyze_image(image)

    if "error" in result:
        return result["error"], None, None

    return format_result(
        result["results"],
        "Photo",
        image
    )


# --------------------------------------------------
# WEBCAM ANALYSIS
# --------------------------------------------------

def analyze_webcam(image_path):

    if not image_path:
        return "Please capture an image using the webcam.", None, None

    image = cv2.imread(str(image_path))

    if image is None:
        return "Unable to read the webcam image.", None, None

    result = analyze_image(image)

    if "error" in result:
        return result["error"], None, None

    return format_result(
        result["results"],
        "Webcam",
        image
    )


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

def analyze_video(video_path):

    if not video_path:
        return "Please upload a video.", None, None

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return "Unable to open the video.", None, None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25

    # Analyse approximately one frame per second
    frame_interval = max(1, int(fps))

    frame_number = 0

    frame_results = []

    display_image = None

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % frame_interval == 0:

            result = analyze_image(frame)

            if "results" in result and result["results"]:

                frame_results.extend(result["results"])

                # Keep the latest frame containing a detected face
                display_image = frame.copy()

        frame_number += 1

    cap.release()

    if not frame_results or display_image is None:

        return (
            "No faces detected in the video.",
            None,
            None
        )

    return format_result(
        frame_results,
        "Video",
        display_image
    )


# --------------------------------------------------
# GRADIO INTERFACE
# --------------------------------------------------

with gr.Blocks(title="FaceSense AI") as demo:

    gr.Markdown(
        """
        # FaceSense AI
        ### Facial Expression Analysis System

        Upload a photo, video or capture an image using your webcam.

        Facial mesh detection and expression analysis.
        """
    )

    # ---------------- PHOTO TAB ----------------

    with gr.Tab("Photo"):

        photo_input = gr.Image(
            type="filepath",
            sources=["upload"],
            label="Upload Photo"
        )

        photo_button = gr.Button(
            "Analyse Photo",
            variant="primary"
        )

        photo_output = gr.Markdown()

        photo_annotated = gr.Image(
            label="Facial Mesh and Expression Analysis"
        )

        photo_pdf = gr.File(
            label="Download PDF Report"
        )

        photo_button.click(
            fn=analyze_photo,
            inputs=photo_input,
            outputs=[
                photo_output,
                photo_annotated,
                photo_pdf
            ]
        )

    # ---------------- VIDEO TAB ----------------

    with gr.Tab("Video"):

        video_input = gr.Video(
            sources=["upload"],
            label="Upload Video"
        )

        video_button = gr.Button(
            "Analyse Video",
            variant="primary"
        )

        video_output = gr.Markdown()

        video_annotated = gr.Image(
            label="Video Facial Mesh Analysis Frame"
        )

        video_pdf = gr.File(
            label="Download PDF Report"
        )

        video_button.click(
            fn=analyze_video,
            inputs=video_input,
            outputs=[
                video_output,
                video_annotated,
                video_pdf
            ]
        )

    # ---------------- WEBCAM TAB ----------------

    with gr.Tab("Webcam"):

        webcam_input = gr.Image(
            type="filepath",
            sources=["webcam"],
            label="Capture Webcam Image"
        )

        webcam_button = gr.Button(
            "Analyse Webcam",
            variant="primary"
        )

        webcam_output = gr.Markdown()

        webcam_annotated = gr.Image(
            label="Webcam Facial Mesh Analysis"
        )

        webcam_pdf = gr.File(
            label="Download PDF Report"
        )

        webcam_button.click(
            fn=analyze_webcam,
            inputs=webcam_input,
            outputs=[
                webcam_output,
                webcam_annotated,
                webcam_pdf
            ]
        )

    gr.Markdown(
        """
        ---
        **Disclaimer:** This is an experimental facial expression
        analysis system. It does not diagnose emotions or measure
        psychological stress.
        """
    )


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    demo.launch()
