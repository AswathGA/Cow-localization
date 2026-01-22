import argparse
import os
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


def compute_heatmap(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Use Laplacian magnitude as a simple saliency/texture proxy
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    mag = np.abs(lap)
    mag -= mag.min()
    if mag.max() > 0:
        mag /= mag.max()
    heat = (mag * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return heat_color


def overlay_heatmap(base_bgr: np.ndarray, heatmap_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    overlay = base_bgr.copy()
    # Ensure mask is 3-channel
    mask3 = cv2.merge([mask, mask, mask])
    blend = cv2.addWeighted(base_bgr, 1 - alpha, heatmap_bgr, alpha, 0)
    overlay = np.where(mask3 == 255, blend, base_bgr)
    return overlay


class PolygonAnnotator:
    def __init__(self, image_bgr: np.ndarray, window_name: str = 'Annotate Cow (LMB:add, RMB:undo, ENTER:finish, R:reset, ESC:quit)'):
        self.image = image_bgr
        self.clone = image_bgr.copy()
        self.window_name = window_name
        self.points = []
        self.finished = False

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.points:
                self.points.pop()

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse)
        while True:
            vis = self.clone.copy()
            # Draw polygon in progress
            for i, p in enumerate(self.points):
                cv2.circle(vis, p, 3, (0, 255, 0), -1)
                if i > 0:
                    cv2.line(vis, self.points[i - 1], p, (0, 255, 0), 2)
            if len(self.points) > 2:
                cv2.line(vis, self.points[-1], self.points[0], (0, 255, 0), 2)
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key == 13:  # ENTER
                self.finished = True
                break
            elif key in (27,):  # ESC
                self.finished = False
                break
            elif key in (ord('r'), ord('R')):
                self.points = []
        cv2.destroyWindow(self.window_name)
        return self.finished, self.points


def pick_frame_with_cow(video_path: str, model_path: str = None, step: int = 15, max_frames: int = 1500):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')
    model = None
    if YOLO is not None:
        try:
            model = YOLO(model_path) if model_path else YOLO('yolov8x.pt')
        except Exception:
            model = None

    frame_idx = 0
    chosen = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame_idx += 1
        if model is not None and frame_idx % step == 0:
            try:
                res = model.predict(source=frame, conf=0.15, iou=0.5, imgsz=960, classes=None, verbose=False)
                for r in res:
                    if len(r.boxes) == 0:
                        continue
                    for b in r.boxes:
                        cls_id = int(b.cls)
                        name = model.names.get(cls_id, str(cls_id)) if isinstance(model.names, dict) else str(cls_id)
                        if name == 'cow':
                            chosen = frame.copy()
                            raise StopIteration
            except StopIteration:
                break
            except Exception:
                pass
        if frame_idx >= max_frames and chosen is None:
            chosen = frame.copy()
            break
    cap.release()
    if chosen is None:
        raise RuntimeError('Failed to sample a frame from the video.')
    return chosen


def main():
    parser = argparse.ArgumentParser(description='Manually annotate a cow polygon and generate a heatmap overlay.')
    parser.add_argument('--video', default='NVR_02_20250724203753.mp4', help='Path to video file')
    parser.add_argument('--output', default='cow_heatmap.png', help='Output heatmap image path')
    parser.add_argument('--auto', action='store_true', help='Auto-generate heatmap using first detected cow bbox')
    parser.add_argument('--weights', default='', help='Optional YOLO weights path (.pt)')
    args = parser.parse_args()

    frame = pick_frame_with_cow(args.video, model_path=args.weights or None)

    if args.auto and YOLO is not None:
        # Auto mode: use model to get cow bbox and produce heatmap crop overlay
        try:
            model = YOLO(args.weights) if args.weights else YOLO('yolov8x.pt')
            res = model.predict(source=frame, conf=0.15, iou=0.5, imgsz=1280, verbose=False)
            best = None
            for r in res:
                for b in r.boxes:
                    cls_id = int(b.cls)
                    name = model.names.get(cls_id, str(cls_id)) if isinstance(model.names, dict) else str(cls_id)
                    if name == 'cow':
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        if area > 0 and (best is None or area > best[0]):
                            best = (area, (x1, y1, x2, y2))
            if best is not None:
                _, (x1, y1, x2, y2) = best
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                heat = compute_heatmap(frame)
                out_img = overlay_heatmap(frame, heat, mask, alpha=0.6)
                cv2.imwrite(args.output, out_img)
                print(f'Saved heatmap to {args.output}')
                return
        except Exception as e:
            print(f'Auto mode failed ({e}); falling back to manual annotation.')

    # Manual polygon annotation
    annot = PolygonAnnotator(frame)
    finished, points = annot.run()
    if not finished or len(points) < 3:
        print('Annotation cancelled or insufficient points. No output saved.')
        return
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    heat = compute_heatmap(frame)
    out_img = overlay_heatmap(frame, heat, mask, alpha=0.6)
    cv2.polylines(out_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.imwrite(args.output, out_img)
    print(f'Saved heatmap to {args.output}')


if __name__ == '__main__':
    main()
