from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

IMG_SIZE = 640

MIN_CONFIDENCE = 0.05

CONF_THRESHOLDS = {"smoke": 0.10, "fire": 0.35}

DEVICE = 0 if torch.cuda.is_available() else "cpu"

FONT = cv2.FONT_HERSHEY_SIMPLEX

COLORS = {
    "smoke": (255, 195, 0),
    "fire": (0, 35, 255),
}

TEXT_COLORS = {
    "smoke": (15, 15, 15),
    "fire": (255, 255, 255),
}


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    print("Modèle chargé :", MODEL_PATH)
    print("Device :", "GPU" if DEVICE == 0 else "CPU")
    print("Image size :", IMG_SIZE)
    print("Classes :", model.names)
    print("Seuils :", CONF_THRESHOLDS)

    return model


def get_class_color(class_name):

    return COLORS.get(class_name.lower(), (0, 255, 0))


def get_text_color(class_name):

    return TEXT_COLORS.get(class_name.lower(), (255, 255, 255))


def process_frame(model, frame, debug=False):

    result = model.predict(
        source=frame,
        imgsz=IMG_SIZE,
        conf=MIN_CONFIDENCE,
        iou=0.45,
        device=DEVICE,
        verbose=False,
    )[0]

    annotated = frame.copy()
    frame_h, frame_w = annotated.shape[:2]

    counts = {"fire": 0, "smoke": 0}

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:

        xyxy = boxes.xyxy.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        for box, class_id, conf in zip(xyxy, class_ids, confidences):

            class_name = str(model.names[class_id]).lower()
            threshold = CONF_THRESHOLDS.get(class_name, 0.35)

            if debug:
                print(
                    f"Classe : {class_name} | "
                    f"Confidence : {conf:.3f} | "
                    f"Seuil : {threshold:.2f}"
                )

            if conf < threshold:
                continue

            x1, y1, x2, y2 = box

            x1 = max(2, min(x1, frame_w - 3))
            y1 = max(2, min(y1, frame_h - 3))
            x2 = max(2, min(x2, frame_w - 3))
            y2 = max(2, min(y2, frame_h - 3))

            color = get_class_color(class_name)
            text_color = get_text_color(class_name)

            if class_name in counts:
                counts[class_name] += 1

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            label = f"{class_name.upper()} {conf:.2f}"

            (tw, th), baseline = cv2.getTextSize(label, FONT, 0.65, 2)
            pad_x = 8
            pad_y = 6
            box_w = tw + pad_x * 2
            box_h = th + baseline + pad_y * 2

            label_x1 = min(x1, max(2, frame_w - box_w - 2))
            label_x2 = label_x1 + box_w

            if y1 - box_h >= 2:
                label_y1 = y1 - box_h
                label_y2 = y1
            else:
                label_y1 = y1
                label_y2 = min(frame_h - 2, y1 + box_h)

            cv2.rectangle(
                annotated,
                (label_x1, label_y1),
                (label_x2, label_y2),
                color,
                -1,
            )

            text_y = label_y2 - baseline - pad_y

            cv2.putText(
                annotated,
                label,
                (label_x1 + pad_x, text_y),
                FONT,
                0.65,
                text_color,
                2,
                cv2.LINE_AA,
            )

    return annotated, counts


def draw_status(frame, counts):

    fire_detected = counts["fire"] > 0
    smoke_detected = counts["smoke"] > 0

    if fire_detected and smoke_detected:
        message = "ALERT: FIRE & SMOKE DETECTED"
        color = (0, 35, 255)

    elif fire_detected:
        message = "ALERT: FIRE DETECTED"
        color = (0, 35, 255)

    elif smoke_detected:
        message = "WARNING: SMOKE DETECTED"
        color = (255, 195, 0)

    else:
        message = "STATUS: NO FIRE OR SMOKE"
        color = (0, 210, 90)

    (tw, th), baseline = cv2.getTextSize(message, FONT, 0.75, 2)

    cv2.rectangle(
        frame,
        (14, 14),
        (24 + tw + 14, 24 + th + baseline + 12),
        (20, 20, 20),
        -1,
    )

    cv2.rectangle(
        frame,
        (14, 14),
        (24 + tw + 14, 24 + th + baseline + 12),
        color,
        2,
    )

    cv2.putText(
        frame,
        message,
        (24, 24 + th),
        FONT,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )

    return frame