import os
import pandas as pd

excel_file = "dataset/annotations/CASME-coded-20190721.xls"
image_root = "dataset/processed/casme_cropped/Cropped"

df = pd.read_excel(excel_file, sheet_name="Sheet1")

matched = []
missing = []

for _, row in df.iterrows():
    subject = f"sub{int(row['Subject']):02d}"
    filename = str(row["Filename"])

    folder = os.path.join(image_root, subject, filename)

    if os.path.isdir(folder):
        matched.append((subject, filename, row["Emotion"]))
    else:
        missing.append((subject, filename, row["Emotion"]))

print("Total annotations:", len(df))
print("Matched sequences:", len(matched))
print("Missing sequences:", len(missing))

print("\nFirst 10 matched sequences:")
for item in matched[:10]:
    print(item)

print("\nMissing sequences:")
for item in missing:
    print(item)
