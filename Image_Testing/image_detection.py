from groundingdino.util.inference import Model
import supervision as sv
import cv2
import os

# ------------------------------
# Configuration
# ------------------------------

# Grounding DINO config path
MODEL_CONFIG_PATH = r"C:\Users\harsh\OneDrive\Documents\OpenCV\.venv\Lib\site-packages\groundingdino\config\GroundingDINO_SwinT_OGC.py"

# Grounding DINO weights path
MODEL_WEIGHTS_PATH = "groundingdino_swint_ogc.pth"

# Input image path
IMAGE_PATH = "test.png"

# Output folder
OUTPUT_DIR = "Output"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "detected_image.png")

# Text prompts
CLASSES = [
    "cat",
    "sofa",
    "lamp",
    "picture frame"
]

# Detection thresholds
BOX_THRESHOLD = 0.50
TEXT_THRESHOLD = 0.40


# ------------------------------
# Create output directory
# ------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------
# Load Grounding DINO model
# ------------------------------

print("Loading Grounding DINO model...")

model = Model(
    model_config_path=MODEL_CONFIG_PATH,
    model_checkpoint_path=MODEL_WEIGHTS_PATH,
    device="cpu"
)

print("Model loaded successfully.\n")


# ------------------------------
# Load image
# ------------------------------

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )


# ------------------------------
# Perform detection
# ------------------------------

print("Running detection...")

detections = model.predict_with_classes(
    image=image,
    classes=CLASSES,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD
)


# ------------------------------
# Generate labels
# ------------------------------

labels = [
    f"{CLASSES[class_id]} {confidence:.2f}"
    for class_id, confidence in zip(
        detections.class_id,
        detections.confidence
    )
]


# ------------------------------
# Print detections
# ------------------------------

print(f"\nDetected {len(detections)} objects:\n")

for label in labels:
    print(f"• {label}")


# ------------------------------
# Annotate image
# ------------------------------

box_annotator = sv.BoxAnnotator()

annotated_image = box_annotator.annotate(
    scene=image.copy(),
    detections=detections,
    labels=labels
)


# ------------------------------
# Save output image
# ------------------------------

cv2.imwrite(
    OUTPUT_PATH,
    annotated_image
)

print(f"\nOutput saved to: {OUTPUT_PATH}")


# ------------------------------
# Display result
# ------------------------------

cv2.imshow(
    "Grounding DINO Detection",
    annotated_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()