"""Local text-line detection and portrait composition for landscape sources."""
import cv2
import numpy as np


def document_box(frame):
    height, width = frame.shape[:2]
    if width <= height:
        return None
    scale = 1280 / width
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if width != 1280:
        gray = cv2.resize(gray, (1280, max(1, round(height * scale))))
    gradient = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0))
    edges = cv2.threshold(gradient, 85, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(0, (12, 1)))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    lines = [r for r in map(cv2.boundingRect, contours)
             if r[2] >= 110 and 5 <= r[3] <= 38 and r[2] >= 5 * r[3]]
    if len(lines) < 4:
        return None
    group = max(([r for r in lines if abs(r[0] - x) < 22] for x, *_ in lines), key=len)
    if len(group) < 4:
        return None
    x1 = min(x for x, y, w, h in group)
    y1 = min(y for x, y, w, h in group)
    x2 = max(x + w for x, y, w, h in group)
    y2 = max(y + h for x, y, w, h in group)
    if y2 - y1 < 55:
        return None
    return (max(0, int((x1 - 24) / scale)), max(0, int((y1 - 40) / scale)),
            min(width, round((x2 + 32) / scale)), min(height, round((y2 + 40) / scale)))


class DocumentTracker:
    def __init__(self):
        self.box = None
        self.misses = 0

    def update(self, frame):
        box = document_box(frame)
        if box is None:
            self.misses += 1
            if self.misses >= 2:
                self.box = None
            return
        self.misses = 0
        if self.box and abs(box[0] - self.box[0]) < frame.shape[1] * 0.06:
            # Keep the same viewport while lines scroll or briefly disappear.
            x, y, r, b = self.box
            box = min(x, box[0]), min(y, box[1]), max(r, box[2]), max(b, box[3])
        self.box = box


def _fit(image, canvas):
    h, w = image.shape[:2]
    height, width = canvas.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (width - rw) // 2, (height - rh) // 2
    canvas[y:y + rh, x:x + rw] = cv2.resize(image, (rw, rh))


def compose(frame, box, width, height):
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    if box is None:
        _fit(frame, canvas)
    else:
        x, y, right, bottom = box
        split = min(height // 2, round(width * frame.shape[0] / frame.shape[1]))
        _fit(frame, canvas[:split])
        _fit(frame[y:bottom, x:right], canvas[split:])
    return canvas
