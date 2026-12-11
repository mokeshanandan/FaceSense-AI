import os
import shutil
import pandas as pd

CLASSES = ["tense", "disgust", "repression", "surprise"]

SOURCE = "dataset/processed/apex_images"

OUTPUT = "dataset/colab_dataset"

TRAIN_CSV = "dataset/annotations/train.csv"
TEST_CSV = "dataset/annotations/test.csv"

os.makedirs(OUTPUT, exist_ok=True)

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

train = train[train["emotion"].isin(CLASSES)].copy()
test = test[test["emotion"].isin(CLASSES)].copy()

def copy_images(data, split):

    records = []

    for _, row in data.iterrows():

        emotion = row["emotion"]
        filename = os.path.basename(row["image_path"])

        source = os.path.join(SOURCE, emotion, filename)

        destination_folder = os.path.join(
            OUTPUT, "images", split, emotion
        )

        os.makedirs(destination_folder, exist_ok=True)

        destination = os.path.join(destination_folder, filename)

        if not os.path.isfile(source):
            print("Missing:", source)
            continue

        shutil.copy2(source, destination)

        records.append({
            "image_path": os.path.relpath(destination, OUTPUT),
            "subject": row["subject"],
            "sequence": row["sequence"],
            "emotion": emotion,
            "apex_frame": row["apex_frame"]
        })

    return pd.DataFrame(records)

train_result = copy_images(train, "train")
test_result = copy_images(test, "test")

train_result.to_csv(
    os.path.join(OUTPUT, "train.csv"), index=False
)

test_result.to_csv(
    os.path.join(OUTPUT, "test.csv"), index=False
)

print("\nCOLAB DATASET CREATED")
print("---------------------")

print("\nTraining images:", len(train_result))
print(train_result["emotion"].value_counts())

print("\nTesting images:", len(test_result))
print(test_result["emotion"].value_counts())

print("\nDataset location:", OUTPUT)
