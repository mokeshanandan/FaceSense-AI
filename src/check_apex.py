import os
import pandas as pd

excel = "dataset/annotations/CASME-coded-20190721.xls"
root = "dataset/processed/casme_cropped/Cropped"

df = pd.read_excel(excel, sheet_name="Sheet1")

folder_missing = 0
frame_missing = 0
frame_found = 0

examples = []

for _, row in df.iterrows():

    subject = f"sub{int(row['Subject']):02d}"
    sequence = str(row["Filename"])
    apex = int(row["ApexF1"])

    folder = os.path.join(root, subject, sequence)

    if not os.path.isdir(folder):
        folder_missing += 1
        examples.append((subject, sequence, apex, "Folder missing"))
        continue

    image = os.path.join(folder, f"reg_{sequence}-{apex}.jpg")

    if os.path.isfile(image):
        frame_found += 1
    else:
        frame_missing += 1
        available = os.listdir(folder)
        examples.append(
            (subject, sequence, apex, "Frame missing", available[:5])
        )

print("Apex frames found:", frame_found)
print("Sequence folders missing:", folder_missing)
print("Apex frames missing inside existing folders:", frame_missing)

print("\nFirst 20 missing examples:")

for item in examples[:20]:
    print(item)
