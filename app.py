import cv2
import gradio as gr

from pathlib import Path
from datetime import datetime
from collections import defaultdict

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER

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
        (min(width - 10, 450), 80),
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
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


# --------------------------------------------------
# PDF TABLE HELPER
# --------------------------------------------------

def create_score_table(data, header_color):
    table = Table(
        data,
        colWidths=[250, 150],
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F2F5F9")),
    ]))

    return table


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

def create_pdf(face_results, source, annotated_image):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = REPORT_DIR / f"FaceSense_Report_{timestamp}.pdf"
    image_path = REPORT_DIR / f"annotated_{timestamp}.png"

    # annotated_image is BGR here; OpenCV writes BGR correctly.
    cv2.imwrite(str(image_path), annotated_image)

    doc = SimpleDocTemplate(
        str(filename),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_CENTER
    styles["Title"].textColor = colors.HexColor("#17365D")

    elements = []

    elements.append(Paragraph("FACESENSE AI", styles["Title"]))
    elements.append(Paragraph(
        "FACIAL EXPRESSION ANALYSIS REPORT",
        styles["Heading2"]
    ))
    elements.append(Spacer(1, 12))

    elements.append(Paragraph(
        f"<b>Input Type:</b> {source}<br/>"
        f"<b>Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}<br/>"
        f"<b>Face observations:</b> {len(face_results)}",
        styles["Normal"]
    ))
    elements.append(Spacer(1, 18))

    elements.append(Paragraph("Annotated Facial Image", styles["Heading2"]))

    image = PDFImage(str(image_path))
    max_width = 500
    max_height = 300
    ratio = min(
        max_width / image.imageWidth,
        max_height / image.imageHeight
    )
    image.drawWidth = image.imageWidth * ratio
    image.drawHeight = image.imageHeight * ratio

    elements.append(image)
    elements.append(Spacer(1, 20))

    # Each result is an individual face for photos/webcam.
    # For video, each result is a face observation in a sampled frame.
    for index, result in enumerate(face_results, start=1):
        emotion_data = result["emotion_analysis"]
        stress_data = result["stress_analysis"]

        emotion_scores = emotion_data["scores"]
        expression_scores = stress_data["expression_scores"]

        dominant = max(emotion_scores, key=emotion_scores.get)

        elements.append(Paragraph(
            f"Face Observation {index}",
            styles["Heading2"]
        ))
        elements.append(Paragraph(
            f"<b>Dominant Emotion:</b> {dominant} "
            f"({emotion_scores[dominant]:.2f}%)",
            styles["Normal"]
        ))
        elements.append(Spacer(1, 10))

        elements.append(Paragraph(
            "Seven-Class Emotion Analysis",
            styles["Heading3"]
        ))
        data = [["Emotion", "Score"]]
        for name, score in emotion_scores.items():
            data.append([name, f"{score:.2f}%"])
        elements.append(create_score_table(data, "#17365D"))
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(
            "Four-Class CASME Expression Analysis",
            styles["Heading3"]
        ))
        data = [["Expression", "Score"]]
        for name, score in expression_scores.items():
            data.append([name, f"{score:.2f}%"])
        elements.append(create_score_table(data, "#2874A6"))
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(
            f"<b>Experimental Stress-Related Score:</b> "
            f"{stress_data['stress_score']:.2f}%",
            styles["Normal"]
        ))
        elements.append(Spacer(1, 20))

    elements.append(Paragraph("IMPORTANT LIMITATIONS", styles["Heading2"]))
    elements.append(Paragraph(
        "The stress-related score is calculated using the Tense and "
        "Repression outputs of the CASME model. It is an experimental "
        "facial-expression indicator and is not a clinically validated "
        "measurement of psychological stress. The four-class model has "
        "limited test performance and requires further validation. "
        "Model scores should not be interpreted as calibrated probabilities "
        "or as a psychological diagnosis.",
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

    output = "# FACESENSE AI - ANALYSIS REPORT\n\n"
    output += f"**Input Type:** {source}\n\n"
    output += f"**Face observations:** {len(frame_results)}\n\n"
    output += "---\n\n"

    for index, result in enumerate(frame_results, start=1):
        emotion_data = result["emotion_analysis"]
        stress_data = result["stress_analysis"]

        emotion_scores = emotion_data["scores"]
        expression_scores = stress_data["expression_scores"]
        stress_score = stress_data["stress_score"]

        dominant = max(emotion_scores, key=emotion_scores.get)

        for name, score in emotion_scores.items():
            emotion_values[name].append(score)

        for name, score in expression_scores.items():
            expression_values[name].append(score)

        stress_values.append(stress_score)

        output += f"## Face Observation {index}\n\n"
        output += (
            f"**Dominant Emotion:** {dominant} "
            f"({emotion_scores[dominant]:.2f}%)\n\n"
        )

        output += "### Seven-Class Emotion Analysis\n\n"
        for name, score in emotion_scores.items():
            output += f"- **{name}:** {score:.2f}%\n"

        output += "\n### Four-Class CASME Analysis\n\n"
        for name, score in expression_scores.items():
            output += f"- **{name}:** {score:.2f}%\n"

        output += (
            f"\n**Experimental Stress-Related Score:** "
            f"{stress_score:.2f}%\n\n"
        )
        output += "---\n\n"

    # Overall averages are supplementary; individual results remain above.
    emotion_averages = {
        name: sum(values) / len(values)
        for name, values in emotion_values.items()
    }
    expression_averages = {
        name: sum(values) / len(values)
        for name, values in expression_values.items()
    }
    average_stress = sum(stress_values) / len(stress_values)

    overall_dominant = max(
        emotion_averages,
        key=emotion_averages.get
    )

    output += "# OVERALL AVERAGE ANALYSIS\n\n"
    output += "### Average Seven-Class Emotion Scores\n\n"
    for name, score in emotion_averages.items():
        output += f"- **{name}:** {score:.2f}%\n"

    output += (
        f"\n**Overall Dominant Emotion:** {overall_dominant} "
        f"({emotion_averages[overall_dominant]:.2f}%)\n\n"
    )

    output += "### Average Four-Class CASME Scores\n\n"
    for name, score in expression_averages.items():
        output += f"- **{name}:** {score:.2f}%\n"

    output += (
        f"\n## Average Experimental Stress-Related Score: "
        f"{average_stress:.2f}%\n\n"
    )
    output += (
        "The stress-related score is calculated as Tense + Repression "
        "from the separate CASME model.\n\n"
    )
    output += (
        "*These are experimental model scores, not calibrated "
        "probabilities. They do not diagnose emotions or measure "
        "psychological stress. The four-class model requires "
        "further validation.*"
    )

    annotated_image = create_annotated_image(
        display_image,
        overall_dominant,
        emotion_averages[overall_dominant]
    )

    pdf_path = create_pdf(
        frame_results,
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

    return format_result(result["results"], "Photo", image)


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

    return format_result(result["results"], "Webcam", image)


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

    # Analyse approximately one frame per second.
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
                display_image = frame.copy()

        frame_number += 1

    cap.release()

    if not frame_results or display_image is None:
        return "No faces detected in the video.", None, None

    return format_result(frame_results, "Video", display_image)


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

    # PHOTO TAB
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

        photo_pdf = gr.File(label="Download PDF Report")

        photo_button.click(
            fn=analyze_photo,
            inputs=photo_input,
            outputs=[photo_output, photo_annotated, photo_pdf]
        )

    # VIDEO TAB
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

        video_pdf = gr.File(label="Download PDF Report")

        video_button.click(
            fn=analyze_video,
            inputs=video_input,
            outputs=[video_output, video_annotated, video_pdf]
        )

    # WEBCAM TAB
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

        webcam_pdf = gr.File(label="Download PDF Report")

        webcam_button.click(
            fn=analyze_webcam,
            inputs=webcam_input,
            outputs=[webcam_output, webcam_annotated, webcam_pdf]
        )

    gr.Markdown(
        """
        ---

        **Disclaimer:** This is an experimental facial expression
        analysis system. It does not diagnose emotions or measure
        psychological stress. The stress-related score is an
        experimental indicator and requires further validation.
        """
    )


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch()
