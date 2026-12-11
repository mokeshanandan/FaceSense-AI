import os
import re
import shutil
import pandas as pd

EXCEL_FILE = "dataset/annotations/CASME-coded-20190721.xls"

IMAGE_ROOT = "dataset/processed/casme_cropped/Cropped"

OUTPUT_ROOT = "dataset/processed/apex_images"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

df = pd.read_excel(EXCEL_FILE, sheet_name="Sheet1")

records = []

matched = 0
missing_folder = 0
missing_frame = 0

for _, row in df.iterrows():

    subject = f"sub{int(row['Subject']):02d}"
    sequence = str(row["Filename"])
    emotion = str(row["Emotion"]).strip().lower()

    apex = int(row["ApexF1"])

    folder = os.path.join(IMAGE_ROOT, subject, sequence)

    if not os.path.isdir(folder):
        missing_folder += 1
        continue

    image_path = None

    # Match frame numbers even when filenames contain leading zeros
    for filename in os.listdir(folder):

        match = re.fullmatch(
            rf"reg_{re.escape(sequence)}-(\d+)\.jpg",
            filename,
            re.IGNORECASE
        )

        if match and int(match.group(1)) == apex:
            image_path = os.path.join(folder, filename)
            break

    if image_path is None:
        missing_frame += 1
        continue

    output_folder = os.path.join(OUTPUT_ROOT, emotion)

    os.makedirs(output_folder, exist_ok=True)

    output_name = f"{subject}_{sequence}_{apex}.jpg"

    destination = os.path.join(output_folder, output_name)

    shutil.copy2(image_path, destination)

    records.append({
        "image_path": destination,
        "subject": subject,
        "sequence": sequence,
        "emotion": emotion,
        "apex_frame": apex
    })

    matched += 1

# Save a CSV manifest for later Colab training
manifest = pd.DataFrame(records)

manifest.to_csv(
    "dataset/annotations/casme_apex_manifest.csv",
    index=False
)

print("\nDATASET PREPARATION RESULTS")
print("---------------------------")
print("Total annotations:", len(df))
print("Apex images matched:", matched)
print("Missing sequence folders:", missing_folder)
print("Missing apex frames:", missing_frame)

print("\nEMOTION DISTRIBUTION:")
print(manifest["emotion"].value_counts())

print("\nManifest saved successfully.")
