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

def create_pdf(scores, dominant, face_count, source):

    filename = REPORT_DIR / (
        f"FaceSense_Report_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.pdf"
    )

    doc = SimpleDocTemplate(str(filename), pagesize=A4)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "FACESENSE AI - ANALYSIS REPORT",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(f"Input Type: {source}", styles["Normal"])
    )

    elements.append(
        Paragraph(
            f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Face observations: {face_count}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Facial Expression Scores",
            styles["Heading2"]
        )
    )

    data = [["Expression", "Model Score"]]

    for emotion, score in scores.items():
        data.append([emotion, f"{score:.2f}%"])

    table = Table(data, colWidths=[250, 150])

    table.setStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
    ])

    elements.append(table)

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Dominant Expression: {dominant} "
            f"({scores[dominant]:.2f}%)",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Stress Analysis: NOT AVAILABLE",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "The current model is trained to recognise seven "
            "facial expression categories. It is not trained "
            "to classify stress. A separate validated "
            "stress-labelled dataset and classifier are "
            "required for stress analysis.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "Note: Expression scores are model outputs and "
            "are not calibrated probabilities or psychological diagnoses.",
            styles["Italic"]
        )
    )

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

    all_scores = defaultdict(list)

    for result in frame_results:

        for emotion, score in result["scores"].items():
            all_scores[emotion].append(score)

    average_scores = {
        emotion: sum(values) / len(values)
        for emotion, values in all_scores.items()
    }

    dominant = max(
        average_scores,
        key=average_scores.get
    )

    dominant_score = average_scores[dominant]

    output = "# FACESENSE AI - ANALYSIS\n\n"

    for emotion, score in average_scores.items():

        output += f"**{emotion}:** {score:.2f}%  \n"

    output += (
        f"\n## DOMINANT EXPRESSION: "
        f"{dominant} ({dominant_score:.2f}%)\n"
    )

    output += (
        f"\n**Face observations:** {len(frame_results)}\n"
    )

    output += "\n## STRESS RESULT: NOT AVAILABLE\n"

    output += (
        "\nThe current model does not contain a stress classifier. "
        "Stress cannot be reliably determined from these seven "
        "expression scores.\n"
    )

    output += (
        "\n*Expression scores are model outputs, "
        "not calibrated probabilities.*"
    )

    # Draw mesh and dominant expression on the image
    annotated_image = create_annotated_image(
        display_image,
        dominant,
        dominant_score
    )

    # Generate PDF
    pdf_path = create_pdf(
        average_scores,
        dominant,
        len(frame_results),
        source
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
