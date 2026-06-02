import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# --------------------------------
# LOAD MODEL ONCE (GLOBAL)
# --------------------------------
model = YOLO("yolov8m.pt")   # change to yolov8s.pt if needed


# --------------------------------
# FUNCTION: CROWD ANALYSIS
# --------------------------------
def analyze_crowd(image_path):
    # Load image
    image = cv2.imread(image_path)

    if image is None:
        print(f"[ERROR] Image not found: {image_path}")
        return None

    # Resize for consistency
    image = cv2.resize(image, (1280, 720))

    # Run detection
    results = model(image, conf=0.4, iou=0.5)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Filter PERSON class (COCO id = 0)
    person_detections = detections[detections.class_id == 0]

    # Apply NMS
    person_detections = person_detections.with_nms(threshold=0.5)

    person_count = len(person_detections)

    # --------------------------------
    # AREA COVERAGE (no overlap double count)
    # --------------------------------
    mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    for box in person_detections.xyxy:
        x1, y1, x2, y2 = map(int, box)
        mask[y1:y2, x1:x2] = 1

    coverage = np.sum(mask) / (image.shape[0] * image.shape[1])

    # --------------------------------
    # DENSITY CALCULATION
    # --------------------------------
    count_score = min(person_count / 50, 1)
    final_score = 0.6 * coverage + 0.4 * count_score

    if final_score < 0.25:
        density = "LOW"
    elif final_score < 0.55:
        density = "MEDIUM"
    else:
        density = "HIGH"

    # --------------------------------
    # PRINT OUTPUT (inside function)
    # --------------------------------
    occupancy_pct = round(coverage * 100, 2)

    print(f"\n--- Crowd Analysis for: {image_path} ---")
    print("Number of People:", person_count)
    print("Occupancy Percentage:", occupancy_pct, "%")
    print("Final Score:", round(final_score, 2))
    print("Crowd Density:", density)

    # Return results (optional, useful for further use)
    return {
        "count": person_count,
        "occupancy": occupancy_pct,
        "score": final_score,
        "density": density
    }
# --------------------------------
# EXAMPLE USAGE (MULTIPLE IMAGES)
# --------------------------------
if __name__ == "__main__":
    images = [
        r"C:\Users\HP\Desktop\MetroProject\backend\coach1.webp",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach2.jpg",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach3.jpg",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach4.jpg",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach5.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach6.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach7.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach8.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach9.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach10.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach11.png",
        r"C:\Users\HP\Desktop\MetroProject\backend\coach12.png"
    ]
        
import json

all_results = {}

for i, img in enumerate(images):
    coach_number = str(i + 1)
    result = analyze_crowd(img)

    if result:
        all_results[coach_number] = {
                "density": result["density"],
                "occupancy": result["occupancy"]
            }

with open("output.json", "w") as f:
    json.dump(all_results, f,indent=4)

print("Saved JSON:", all_results)