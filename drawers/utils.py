import cv2
import sys
sys.path.append("../")
from utils import get_center_of_bbox, get_bbox_width
import numpy as np

def draw_triangle(frame, bbox, color):
    y = int(bbox[1])
    x, _ = get_center_of_bbox(bbox)

    triangle_points = np.array([[x, y], [x - 10, y - 20], [x + 10, y - 20]], np.int32)
    cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
    cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)

    return frame

def draw_ellipse(frame, bbox, color, track_id = None):
    y2 = int(bbox[3])
    x_center, y_center = get_center_of_bbox(bbox)
    width = get_bbox_width(bbox)
    cv2.ellipse(frame, center=(x_center, y2), axes=(int(width), int(0.35 * width)), angle=0, startAngle=-45, endAngle=235, color=color, thickness=2, lineType=cv2.LINE_4)

    if track_id is not None:
        draw_name_box(frame, bbox, color, track_id)
    return frame


def draw_name_box(frame, bbox, color, track_id):
    """The filled label box under a player's feet (draw_ellipse), drawn alone to put it back on top of other marks."""
    y2 = int(bbox[3])
    x_center, _ = get_center_of_bbox(bbox)
    # track_id is a player ID or label ("#12" for a player whose number was read, "P7" for one
    # whose number wasn't, "R2" for a referee); the box widens to fit
    text = str(track_id)
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    rectangle_width = max(40, text_width + 16)
    rectangle_height = 20
    x1_rect = x_center - rectangle_width // 2
    x2_rect = x_center + rectangle_width // 2
    y1_rect = (y2 - rectangle_height // 2) + 15
    y2_rect = (y2 + rectangle_height // 2) + 15

    cv2.rectangle(frame,
                  (int(x1_rect), int(y1_rect)),
                  (int(x2_rect), int(y2_rect)), color, cv2.FILLED)

    x1_text = x_center - text_width // 2
    cv2.putText(frame, text, (int(x1_text), int(y1_rect) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return frame


def draw_shot_marker(img, center, color, made, radius, outline=(0, 0, 0)):
    """A filled circle for a make, a cross for a miss, with a dark outline so it shows on any floor."""
    cx, cy = center
    if made:
        cv2.circle(img, center, radius + 2, outline, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(img, center, radius, color, cv2.FILLED, cv2.LINE_AA)
    else:
        for dx, dy in ((radius, radius), (radius, -radius)):
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), outline, max(3, radius // 2 + 2), cv2.LINE_AA)
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), color, max(2, radius // 3), cv2.LINE_AA)
