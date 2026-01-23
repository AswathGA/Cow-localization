import cv2
import numpy as np
from ultralytics import YOLO
import torch
import argparse
import os
import time
from skimage.metrics import structural_similarity as ssim
from sklearn.cluster import DBSCAN

parser = argparse.ArgumentParser(description='Detect cows in a video and assign simple IDs.')
parser.add_argument('--weights', default='yolo11x.pt', help='Path to .pt weights (pretrained or your trained best.pt)')
parser.add_argument('--video', default='NVR_02_20250724203753.mp4', help='Path to input video file or 0 for webcam')
parser.add_argument('--show', action='store_true', help='Show live annotated frames while processing')
parser.add_argument('--nosave', action='store_true', help='Do not save an output video')
parser.add_argument('--output', default=None, help='Output video path (.mp4 or .avi). If omitted, a safe default is chosen')
parser.add_argument('--conf', type=float, default=0.02, help='Confidence threshold')
parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold for NMS')
parser.add_argument('--imgsz', type=int, default=1280, help='Inference image size')
parser.add_argument('--max-det', type=int, default=200, help='Maximum detections per image')
parser.add_argument('--device', default=None, help='cuda:0 / cpu (optional)')
args = parser.parse_args()

def _open_writer(path_hint, fps, size):
    w, h = size
    # Try user-specified path first if provided
    if path_hint:
        ext = os.path.splitext(path_hint)[1].lower()
        if ext == '.mp4':
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        writer = cv2.VideoWriter(path_hint, fourcc, fps, (w, h))
        if writer.isOpened():
            return path_hint, writer
        print('Warning: could not open specified output path, trying fallbacks...')
    # Fallbacks
    for fourcc_str, ext in [('mp4v', '.mp4'), ('MJPG', '.avi'), ('XVID', '.avi')]:
        out_path = f'output{ext}'
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc_str), fps, (w, h))
        if writer.isOpened():
            return out_path, writer
    return None, None

# Load a stronger YOLO11 model and prefer GPU
model = YOLO(args.weights)
try:
    if args.device:
        model.to(args.device)
    elif torch.cuda.is_available():
        model.to('cuda:0')
except Exception:
    pass

# Open the video file or webcam
video_path = args.video
cap = cv2.VideoCapture(0 if str(video_path) == '0' else video_path)

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0 else 0

out = None
output_path = None
if not args.nosave:
    output_path, out = _open_writer(args.output, fps, (width, height))
    if out is None:
        print('Warning: could not open any VideoWriter; continuing without saving.')

# Store features of identified cows
identified_cows = []
next_cow_id = 1
EXIT_ON_FIRST_COW = True
MAX_FRAMES = 1000
LOG_EVERY = 50

# Performance metrics
fps_start_time = time.time()
fps_frame_count = 0
current_fps = 0.0
total_detections = 0
processing_times = []

# If showing live, do not exit on first cow and prepare window
if args.show:
    EXIT_ON_FIRST_COW = False
    try:
        cv2.namedWindow('YOLO Live', cv2.WINDOW_NORMAL)
    except Exception:
        pass

def get_cow_feature(cow_patch):
    """Extracts features from a cow patch."""
    gray_patch = cv2.cvtColor(cow_patch, cv2.COLOR_BGR2GRAY)
    # Resize for consistent feature vector size
    resized_patch = cv2.resize(gray_patch, (128, 128))
    return resized_patch.flatten()

def detect_cow_pose(x1, y1, x2, y2):
    """Detect cow pose based on bounding box aspect ratio."""
    width = x2 - x1
    height = y2 - y1
    if width == 0:
        return 'unknown', (128, 128, 128)
    aspect_ratio = height / width
    
    # Standing: taller box (height > width)
    if aspect_ratio > 1.2:
        return 'Standing', (0, 255, 0)  # Green
    # Lying: wider box (width > height)
    elif aspect_ratio < 0.6:
        return 'Lying', (255, 165, 0)  # Orange
    # Sitting: roughly square
    else:
        return 'Sitting', (0, 191, 255)  # Gold/Yellow

def draw_rounded_box(img, pt1, pt2, color, thickness=2, corner_radius=15):
    """Draw a rounded rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Draw lines
    cv2.line(img, (x1 + corner_radius, y1), (x2 - corner_radius, y1), color, thickness)
    cv2.line(img, (x1 + corner_radius, y2), (x2 - corner_radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + corner_radius), (x1, y2 - corner_radius), color, thickness)
    cv2.line(img, (x2, y1 + corner_radius), (x2, y2 - corner_radius), color, thickness)
    
    # Draw corners
    cv2.ellipse(img, (x1 + corner_radius, y1 + corner_radius), (corner_radius, corner_radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - corner_radius, y1 + corner_radius), (corner_radius, corner_radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + corner_radius, y2 - corner_radius), (corner_radius, corner_radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - corner_radius, y2 - corner_radius), (corner_radius, corner_radius), 0, 0, 90, color, thickness)

def draw_stats_overlay(img, fps, total_cows, current_detections, avg_process_time):
    """Draw performance statistics overlay on top-left corner."""
    overlay = img.copy()
    h, w = img.shape[:2]
    
    # Stats panel dimensions
    panel_width = 280
    panel_height = 130
    
    # Draw semi-transparent background
    cv2.rectangle(overlay, (10, 10), (10 + panel_width, 10 + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # Draw stats text
    y_offset = 35
    cv2.putText(img, f'FPS: {fps:.1f}', (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y_offset += 30
    cv2.putText(img, f'Unique Cows: {total_cows}', (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_offset += 30
    cv2.putText(img, f'Current Frame: {current_detections}', (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_offset += 30
    cv2.putText(img, f'Process: {avg_process_time:.0f}ms', (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 191, 255), 2)

frame_idx = 0
found_first_cow = False
while cap.isOpened():
    frame_start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    
    # Calculate FPS
    fps_frame_count += 1
    if time.time() - fps_start_time >= 1.0:
        current_fps = fps_frame_count / (time.time() - fps_start_time)
        fps_frame_count = 0
        fps_start_time = time.time()
    
    if MAX_FRAMES and frame_idx > MAX_FRAMES:
        print(f"Reached MAX_FRAMES={MAX_FRAMES}, stopping early.")
        break
    if LOG_EVERY and frame_idx % LOG_EVERY == 0:
        if total_frames > 0:
            pct = 100.0 * frame_idx / total_frames
            print(f"Processing frame {frame_idx}/{total_frames} ({pct:.1f}%)")
        else:
            print(f"Processing frame {frame_idx}")

    # Detect cows in the frame with tuned params
    # Maximize recall: remove class filter, lower conf, increase size
    results = model.predict(
        source=frame,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        half=True if torch.cuda.is_available() else False,
        device=0 if torch.cuda.is_available() else 'cpu',
        verbose=False
    )

    detected_cows_features = []
    cow_boxes = []

    for result in results:
        for box in result.boxes:
            cls_idx = int(box.cls)
            cls_name = model.names.get(cls_idx, str(cls_idx)) if isinstance(model.names, dict) else str(cls_idx)
            if cls_name == 'cow':
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Clip to frame bounds
                x1 = max(0, min(x1, width - 1))
                x2 = max(0, min(x2, width - 1))
                y1 = max(0, min(y1, height - 1))
                y2 = max(0, min(y2, height - 1))
                if x2 > x1 and y2 > y1:
                    cow_patch = frame[y1:y2, x1:x2]
                    if cow_patch.size > 0:
                        feature = get_cow_feature(cow_patch)
                        detected_cows_features.append(feature)
                        cow_boxes.append((x1, y1, x2, y2))

    if not detected_cows_features:
        out.write(frame)
        continue

    if not identified_cows:
        # First detected cows
        for i, feature in enumerate(detected_cows_features):
            identified_cows.append({'id': next_cow_id, 'feature': feature})
            x1, y1, x2, y2 = cow_boxes[i]
            pose, color = detect_cow_pose(x1, y1, x2, y2)
            
            # Draw rounded box
            draw_rounded_box(frame, (x1, y1), (x2, y2), color, thickness=2, corner_radius=12)
            
            # Add semi-transparent background for text
            label = f'ID:{next_cow_id} {pose}'
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            next_cow_id += 1
    else:
        # Compare with already identified cows
        for i, feature in enumerate(detected_cows_features):
            is_new_cow = True
            best_match_id = -1
            highest_similarity = -1

            for cow in identified_cows:
                similarity = ssim(feature.reshape(128, 128), cow['feature'].reshape(128, 128))
                if similarity > highest_similarity:
                    highest_similarity = similarity
                    best_match_id = cow['id']

            if highest_similarity > 0.3: # Similarity threshold
                is_new_cow = False
                cow_id = best_match_id
            else:
                cow_id = next_cow_id
                identified_cows.append({'id': cow_id, 'feature': feature})
                next_cow_id += 1

            x1, y1, x2, y2 = cow_boxes[i]
            pose, color = detect_cow_pose(x1, y1, x2, y2)
            
            # Draw rounded box
            draw_rounded_box(frame, (x1, y1), (x2, y2), color, thickness=2, corner_radius=12)
            
            # Add semi-transparent background for text
            label = f'ID:{cow_id} {pose}'
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Track processing time
    frame_process_time = (time.time() - frame_start_time) * 1000  # ms
    processing_times.append(frame_process_time)
    if len(processing_times) > 30:  # Keep last 30 frames
        processing_times.pop(0)
    avg_process_time = sum(processing_times) / len(processing_times)
    
    # Draw stats overlay if showing live
    if args.show:
        draw_stats_overlay(frame, current_fps, len(identified_cows), len(cow_boxes), avg_process_time)
    
    if out is not None:
        out.write(frame)
    if args.show:
        try:
            cv2.imshow('YOLO Live', frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')):
                print('Interrupted by user (q/ESC).')
                break
        except Exception:
            pass
    if EXIT_ON_FIRST_COW and cow_boxes and not found_first_cow:
        found_first_cow = True
        try:
            cv2.imwrite('first_cow.jpg', frame)
            print('Saved snapshot: first_cow.jpg')
        except Exception:
            pass
        print('First cow detected; exiting early.')
        break

cap.release()
if out is not None:
    out.release()
cv2.destroyAllWindows()

if output_path and not args.nosave:
    print(f"Processing complete. Output saved to {output_path}")
print(f"Identified {len(identified_cows)} unique cows.")
