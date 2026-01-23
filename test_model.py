"""
Test script to evaluate cow detection model performance
Usage:
  # Test on video file with metrics
  python test_model.py --video NVR_02_20250724203753.mp4 --show
  
  # Test on live webcam feed
  python test_model.py --video 0 --show
  
  # Quick test (first 100 frames)
  python test_model.py --video NVR_02_20250724203753.mp4 --frames 100 --show
"""

import argparse
import cv2
import time
import torch
from ultralytics import YOLO

parser = argparse.ArgumentParser(description='Test YOLO model on video/webcam')
parser.add_argument('--video', default='NVR_02_20250724203753.mp4', help='Video file path or 0 for webcam')
parser.add_argument('--weights', default='yolo11x.pt', help='Model weights')
parser.add_argument('--show', action='store_true', help='Show live feed')
parser.add_argument('--frames', type=int, default=None, help='Max frames to test (None = all)')
parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
parser.add_argument('--save-report', action='store_true', help='Save performance report to file')
args = parser.parse_args()

print("=" * 60)
print("YOLO11 Model Test")
print("=" * 60)

# Load model
print(f"\n[1/4] Loading model: {args.weights}")
model = YOLO(args.weights)

# Check device
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"[2/4] Using device: {device}")
if torch.cuda.is_available():
    model.to('cuda:0')
    print(f"      GPU: {torch.cuda.get_device_name(0)}")
    print(f"      VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Open video
print(f"[3/4] Opening video: {args.video}")
cap = cv2.VideoCapture(0 if str(args.video) == '0' else args.video)
if not cap.isOpened():
    print("ERROR: Cannot open video!")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else 0

print(f"      Resolution: {width}x{height}")
print(f"      FPS: {fps:.1f}")
if total_frames > 0:
    print(f"      Total frames: {total_frames}")

# Performance metrics
print("\n[4/4] Running inference...")
if args.show:
    cv2.namedWindow('Model Test', cv2.WINDOW_NORMAL)

frame_times = []
detection_counts = []
cow_counts = []
frame_idx = 0
start_time = time.time()

max_frames = args.frames if args.frames else (total_frames if total_frames > 0 else float('inf'))

try:
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Time inference
        inference_start = time.time()
        results = model.predict(
            source=frame,
            conf=args.conf,
            verbose=False,
            device=device
        )
        inference_time = (time.time() - inference_start) * 1000  # ms
        frame_times.append(inference_time)
        
        # Count detections
        total_dets = 0
        cow_dets = 0
        for result in results:
            total_dets += len(result.boxes)
            for box in result.boxes:
                cls_idx = int(box.cls)
                cls_name = model.names.get(cls_idx, str(cls_idx))
                if cls_name == 'cow':
                    cow_dets += 1
        
        detection_counts.append(total_dets)
        cow_counts.append(cow_dets)
        
        # Display
        if args.show:
            # Draw detections
            annotated_frame = results[0].plot()
            
            # Add stats overlay
            stats_text = [
                f"Frame: {frame_idx}/{max_frames if max_frames != float('inf') else '?'}",
                f"Inference: {inference_time:.1f}ms",
                f"FPS: {1000/inference_time:.1f}",
                f"Cows detected: {cow_dets}",
                f"Total detections: {total_dets}"
            ]
            
            y_offset = 30
            for text in stats_text:
                cv2.putText(annotated_frame, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += 30
            
            cv2.imshow('Model Test', annotated_frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                print("\nStopped by user")
                break
        
        # Progress update
        if frame_idx % 50 == 0:
            avg_time = sum(frame_times[-50:]) / min(50, len(frame_times))
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            print(f"  Processed {frame_idx} frames | Avg: {avg_time:.1f}ms ({avg_fps:.1f} FPS) | Cows: {cow_dets}")

except KeyboardInterrupt:
    print("\n\nInterrupted by user")

total_time = time.time() - start_time

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Print results
print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

if frame_times:
    avg_inference = sum(frame_times) / len(frame_times)
    max_inference = max(frame_times)
    min_inference = min(frame_times)
    avg_fps = 1000 / avg_inference if avg_inference > 0 else 0
    
    print(f"\nInference Performance:")
    print(f"  Average time: {avg_inference:.2f}ms ({avg_fps:.1f} FPS)")
    print(f"  Min time: {min_inference:.2f}ms ({1000/min_inference:.1f} FPS)")
    print(f"  Max time: {max_inference:.2f}ms ({1000/max_inference:.1f} FPS)")
    
    print(f"\nDetection Statistics:")
    print(f"  Total frames processed: {frame_idx}")
    print(f"  Total processing time: {total_time:.2f}s")
    print(f"  Average cows per frame: {sum(cow_counts)/len(cow_counts):.2f}")
    print(f"  Average total detections per frame: {sum(detection_counts)/len(detection_counts):.2f}")
    print(f"  Frames with cows: {sum(1 for c in cow_counts if c > 0)} ({100*sum(1 for c in cow_counts if c > 0)/len(cow_counts):.1f}%)")
    
    # Save report
    if args.save_report:
        report_file = 'test_report.txt'
        with open(report_file, 'w') as f:
            f.write("YOLO11 Model Test Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Model: {args.weights}\n")
            f.write(f"Video: {args.video}\n")
            f.write(f"Device: {device}\n")
            f.write(f"Confidence threshold: {args.conf}\n\n")
            f.write(f"Inference Performance:\n")
            f.write(f"  Average: {avg_inference:.2f}ms ({avg_fps:.1f} FPS)\n")
            f.write(f"  Min: {min_inference:.2f}ms\n")
            f.write(f"  Max: {max_inference:.2f}ms\n\n")
            f.write(f"Detection Statistics:\n")
            f.write(f"  Frames processed: {frame_idx}\n")
            f.write(f"  Total time: {total_time:.2f}s\n")
            f.write(f"  Avg cows/frame: {sum(cow_counts)/len(cow_counts):.2f}\n")
            f.write(f"  Frames with cows: {sum(1 for c in cow_counts if c > 0)}\n")
        print(f"\nReport saved to: {report_file}")

print("\n" + "=" * 60)
