```python
import cv2
import os


def process_video(video_path):
    if not os.path.exists(video_path):
        print("Error: Video file not found.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Unable to open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / fps if fps > 0 else 0

    print("\nVIDEO INFORMATION")
    print("-------------------------")
    print(f"FPS: {fps}")
    print(f"Total Frames: {total_frames}")
    print(f"Resolution: {width} x {height}")
    print(f"Duration: {duration:.2f} seconds")

    frame_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        if frame_count % 30 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")

    cap.release()
    print("\nVideo processing completed.")


if __name__ == "__main__":
    video_path = input("Enter video file path: ")
    process_video(video_path)
```
