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


class PlayerCropper:
    """Detects people with a pretrained YOLO and follows the largest one across frames (IoU tracking)."""

    def __init__(self, weights="yolov8n.pt", pad=0.2):
        from ultralytics import YOLO
        self.det = YOLO(weights)
        self.pad = pad

    def __call__(self, frames):
        crops, prev = [], None
        for f in frames:
            res = self.det(np.array(f), classes=[0], verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
            if len(boxes):
                if prev is None:
                    box = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
                else:
                    ious = [_iou(prev, b) for b in boxes]
                    box = boxes[int(np.argmax(ious))] if max(ious) > 0.1 else prev
                prev = box
            if prev is None:
                crops.append(f)
                continue
            x1, y1, x2, y2 = prev
            w, h = x2 - x1, y2 - y1
            x1, x2 = max(0, x1 - self.pad * w), min(f.width, x2 + self.pad * w)
            y1, y2 = max(0, y1 - self.pad * h), min(f.height, y2 + self.pad * h)
            crops.append(f.crop((int(x1), int(y1), int(x2), int(y2))))
        return crops


def load_player_frames(video_path, crop=True, max_seconds=3.0):
    frames, fps = read_frames(video_path, max_seconds=max_seconds)
    if crop:
        try:
            frames = PlayerCropper()(frames)
        except ImportError:
            print("ultralytics not installed: using full frames (film the player close-up).")
    return frames, fps
