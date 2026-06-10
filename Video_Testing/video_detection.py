from groundingdino.util.inference import Model
import supervision as sv
import cv2
import os
import time

# ------------------------------
# Configuration
# ------------------------------

MODEL_CONFIG_PATH = r"C:\Users\harsh\OneDrive\Documents\OpenCV\.venv\Lib\site-packages\groundingdino\config\GroundingDINO_SwinT_OGC.py"

MODEL_WEIGHTS_PATH = "groundingdino_swint_ogc.pth"

VIDEO_PATH = "samples_data_vtest.avi"

OUTPUT_DIR = "Output"
OUTPUT_VIDEO_PATH = os.path.join(
    OUTPUT_DIR,
    "detected_video.mp4"
)

CLASSES = [
    "person",
    "car"
]

BOX_THRESHOLD = 0.5
TEXT_THRESHOLD = 0.4

# ------------------------------
# Create output folder
# ------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------
# Load model
# ------------------------------

print("Loading Grounding DINO...")

model = Model(
    model_config_path=MODEL_CONFIG_PATH,
    model_checkpoint_path=MODEL_WEIGHTS_PATH,
    device="cpu"
)

print("Model loaded successfully.\n")

# ------------------------------
# Open video
# ------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

# ------------------------------
# Process only a portion of video
# ------------------------------

START_TIME = 0      # seconds
END_TIME = 15       # seconds

fps = cap.get(cv2.CAP_PROP_FPS)

start_frame = int(START_TIME * fps)
end_frame = int(END_TIME * fps)

frames_to_process = end_frame - start_frame

print(f"Processing frames: {start_frame} to {end_frame}")
print(f"Frames to process: {frames_to_process}")

# Jump to start frame
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Original FPS: {fps}")
print(f"Resolution: {width} x {height}")
print(f"Total Frames: {total_frames}\n")

# ------------------------------
# Output video writer
# ------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO_PATH,
    fourcc,
    fps,
    (width, height)
)

box_annotator = sv.BoxAnnotator()

frame_count = 0

start_time = time.time()

# ------------------------------
# Process video
# ------------------------------

while True:

    current_frame = int(
        cap.get(cv2.CAP_PROP_POS_FRAMES)
    )

    if current_frame > end_frame:
        break

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    detections = model.predict_with_classes(
        image=frame,
        classes=CLASSES,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD
    )

    labels = [
        f"{CLASSES[class_id]} {confidence:.2f}"
        for class_id, confidence in zip(
            detections.class_id,
            detections.confidence
        )
    ]

    annotated_frame = box_annotator.annotate(
        scene=frame.copy(),
        detections=detections,
        labels=labels
    )

    elapsed_time = time.time() - start_time

    processing_fps = frame_count / elapsed_time

    cv2.putText(
        annotated_frame,
        f"Processing FPS: {processing_fps:.2f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Frame: {frame_count}/{frames_to_process}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    out.write(annotated_frame)

    cv2.imshow(
        "Grounding DINO Video Detection",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ------------------------------
# Cleanup
# ------------------------------

cap.release()
out.release()

cv2.destroyAllWindows()

print("\nProcessing completed.")
print(f"Processed Frames: {frame_count}")
print(f"Output saved to: {OUTPUT_VIDEO_PATH}")