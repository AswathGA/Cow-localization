import argparse
import cv2
import numpy as np


def build_ground_mask(h: int, w: int, bottom_percent: float = 0.4) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    y0 = int(h * (1.0 - bottom_percent))
    mask[y0:h, :] = 255
    return mask


def accumulate_excretion_heat(video_path: str,
                              frame_step: int = 3,
                              max_frames: int = 3000,
                              bottom_percent: float = 0.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # Read first frame to init shapes
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read first frame")
    h, w = frame.shape[:2]
    ground_mask = build_ground_mask(h, w, bottom_percent)

    # Heatmaps
    heat_poop = np.zeros((h, w), dtype=np.float32)
    heat_urine = np.zeros((h, w), dtype=np.float32)

    # Background subtractor to capture new blobs appearing on ground
    bg = cv2.createBackgroundSubtractorMOG2(history=800, varThreshold=16, detectShadows=True)

    prev_v = None
    frame_count = 0
    processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        if frame_step > 1 and (frame_count % frame_step != 0):
            continue
        processed += 1
        if processed > max_frames:
            break

        # Slight blur to stabilize noise
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        fg = bg.apply(blur)
        # Remove shadows (127) and small specks
        fg_bin = (fg > 0).astype(np.uint8) * 255
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hch, sch, vch = cv2.split(hsv)

        # Candidate poop: new/different blobs on ground that are dark
        # Conditions: foreground + ground + low V (dark) and some saturation
        poop_mask = (fg_bin == 255) & (ground_mask == 255) & (vch < 70) & (sch > 20)

        # Candidate urine: bright/new wet-looking areas. Use high V and low S, and/or positive delta V
        if prev_v is None:
            delta_v_pos = np.zeros_like(vch, dtype=bool)
        else:
            delta = (vch.astype(np.int16) - prev_v.astype(np.int16))
            delta_v_pos = (delta > 25)

        urine_mask = (fg_bin == 255) & (ground_mask == 255) & (((vch > 180) & (sch < 80)) | delta_v_pos)

        # Accumulate heat
        heat_poop[poop_mask] += 1.0
        heat_urine[urine_mask] += 1.0

        prev_v = vch.copy()

    cap.release()
    return heat_poop, heat_urine, ground_mask


def to_red_overlay(base_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    h_norm = heat.copy()
    if h_norm.max() > 0:
        h_norm = h_norm / (h_norm.max() + 1e-6)
    h_img = (h_norm * 255).astype(np.uint8)
    # Create red-only map in BGR (blue, green, red)
    red_layer = np.zeros_like(base_bgr)
    red_layer[:, :, 2] = h_img  # red channel
    out = cv2.addWeighted(base_bgr, 1 - alpha, red_layer, alpha, 0)
    return out


def main():
    ap = argparse.ArgumentParser(description="Generate red heatmap for poop/urination if visible.")
    ap.add_argument("--video", default="NVR_02_20250724203753.mp4", help="Path to input video")
    ap.add_argument("--output", default="excretion_heatmap.png", help="Path to output image")
    ap.add_argument("--frame-step", type=int, default=3, help="Process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=3000, help="Max frames to process (after stepping)")
    ap.add_argument("--bottom", type=float, default=0.4, help="Bottom percentage considered as ground [0-1]")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read a frame from the video")

    heat_poop, heat_urine, ground_mask = accumulate_excretion_heat(
        args.video, frame_step=args.frame_step, max_frames=args.max_frames, bottom_percent=args.bottom
    )

    # Combine poop and urine heat into a single map (weight equally)
    heat_total = heat_poop + heat_urine
    # Avoid all-zero heat by adding tiny epsilon for visibility
    if float(heat_total.max()) == 0.0:
        heat_total += 1e-3

    # Visualize red heat overlay on the first frame for context
    overlay = to_red_overlay(first, heat_total, alpha=0.6)

    # Optional: dim outside ground area for emphasis
    mask3 = cv2.merge([ground_mask, ground_mask, ground_mask])
    dimmed = (overlay * (mask3.astype(np.float32) / 255.0 * 0.8 + 0.2)).astype(np.uint8)

    ok = cv2.imwrite(args.output, dimmed)
    if ok:
        print(f"Saved red excretion heatmap to {args.output}")
    else:
        raise RuntimeError(f"Failed to save heatmap to {args.output}")


if __name__ == "__main__":
    main()
