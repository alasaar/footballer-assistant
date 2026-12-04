"""Video -> list of player crops at ~25 fps (optionally detecting/tracking the player with YOLO)."""
import numpy as np
from PIL import Image

from .config import FPS


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def read_frames(video_path, target_fps=FPS, max_seconds=3.0):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(src_fps / target_fps, 1.0)
    frames, i, next_keep = [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= next_keep:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            next_keep += step
            if len(frames) >= int(max_seconds * min(src_fps, target_fps)):
                break
        i += 1
    cap.release()
    return frames, min(src_fps, target_fps)


def _box_to_crop(box, W, H, pad, aspect=0.75):
    """Pad the person box and grow it to the model's 3:4 (w:h) input shape, so the player isn't squashed."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * (1 + 2 * pad), (y2 - y1) * (1 + 2 * pad)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, W), min(h, H)
    x1 = min(max(0, cx - w / 2), W - w)
    y1 = min(max(0, cy - h / 2), H - h)
    return int(x1), int(y1), int(x1 + w), int(y1 + h)


class PlayerCropper:
    """Detects people with a pretrained YOLO, follows the shooter across frames (IoU tracking),
    smooths the box over time and crops it at the pose model's 3:4 shape."""

    def __init__(self, weights="yolov8n.pt", pad=0.15, smooth=0.6):
        from ultralytics import YOLO
        self.det = YOLO(weights)
        self.pad, self.smooth = pad, smooth

    def __call__(self, frames):
        boxes_t, prev = [], None
        for f in frames:
            res = self.det(np.array(f), classes=[0], verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
            if len(boxes):
                if prev is None:
                    box = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
                else:
                    ious = [_iou(prev, b) for b in boxes]
                    box = boxes[int(np.argmax(ious))] if max(ious) > 0.1 else prev
                prev = box if prev is None else self.smooth * np.asarray(box) + (1 - self.smooth) * prev
            boxes_t.append(prev)
        first = next((b for b in boxes_t if b is not None), None)
        if first is None:
            return frames, 0
        crops = []
        for f, b in zip(frames, boxes_t):
            crops.append(f.crop(_box_to_crop(b if b is not None else first, f.width, f.height, self.pad)))
        return crops, sum(b is not None for b in boxes_t)


def load_player_frames(video_path, crop=True, max_seconds=3.0):
    frames, fps = read_frames(video_path, max_seconds=max_seconds)
    if crop:
        try:
            frames, found = PlayerCropper()(frames)
            if not found:
                print("No person detected: using full frames.")
        except ImportError:
            print("ultralytics not installed: using full frames (film the player close-up).")
    return frames, fps
