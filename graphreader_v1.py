#   python D:\RAProj\graphreader_v1_windows_flip.py --webcam 0 --width 1280 --height 720 --outdir D:\out --show --popup --flip-h --flip-v --warmup-frames 30 --popup
#   graph-monitor.exe --video D:\sample.avi --outdir D:\out --show --popup --flip-h --flip-v
#   graph-monitor.exe --webcam 0 --width 1280 --height 720 --outdir D:\out --show --popup --flip-h --flip-v --warmup-frames 30 --popup

import argparse
import csv
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from plyer import notification as _plyer_notif  # optional
except Exception:
    _plyer_notif = None


# -------------------------- Notifications --------------------------
class Notifier:
    def __init__(self, enable: bool = False, cooldown_sec: int = 30):
        self.enable = enable
        self.cooldown_sec = cooldown_sec
        self._last_ts_by_key: Dict[str, float] = {}

    def _throttled(self, key: str) -> bool:
        now = time.time()
        last = self._last_ts_by_key.get(key, 0.0)
        if now - last < self.cooldown_sec:
            return True
        self._last_ts_by_key[key] = now
        return False

    def alert(self, title: str, message: str, key: str = "global"):
        if not self.enable or self._throttled(key):
            return

        # 1) plyer toast (non-blocking)
        if _plyer_notif is not None:
            threading.Thread(
                target=_plyer_notif.notify,
                kwargs={"title": title, "message": message, "timeout": 5},
                daemon=True,
            ).start()
            return

        sysname = platform.system().lower()

        # 2) Native OS routes
        try:
            if "windows" in sysname:
                def _msgbox():
                    MB_OK = 0x0
                    MB_ICONWARNING = 0x30
                    MB_TOPMOST = 0x00040000
                    ctypes.windll.user32.MessageBoxW(
                        None,
                        str(message),
                        str(title),
                        MB_OK | MB_ICONWARNING | MB_TOPMOST,
                    )
                threading.Thread(target=_msgbox, daemon=True).start()
                return

            elif "darwin" in sysname:
                subprocess.Popen(
                    [
                        "osascript",
                        "-e",
                        f'display notification "{message}" with title "{title}"',
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return

            else:
                if shutil.which("notify-send"):
                    subprocess.Popen(
                        ["notify-send", title, message],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
        except Exception:
            pass

        # 3) Fallback
        print("\a", end="", flush=True)
        print(f"[POPUP-FALLBACK] {title}: {message}")


# -------------------------- Config --------------------------
@dataclass
class MonitorCfg:
    # Graphs to process (by detected ROI index)
    target_graph_indices = [0, 1, 4]   # 0-based indices in detected ROI list
    target_graph_labels = [1, 2, 5]    # Human labels used in CSV headers

    # Deviation rule
    tolerance = 20.0
    min_consecutive_frames = 3  # avoid flicker

    # Baseline strategy
    use_first_frame_baseline = False
    rolling_window = 5

    # UI / headless preview
    show_live_monitor = False
    roi_preview_filename = "roi_preview.png"

    print_alerts = True
    terminal_beep = True
    alert_repeat_every_n_frames = 600

    # ROI cache
    save_rois_path: Optional[str] = None
    load_rois_path: Optional[str] = None

    # Preprocess
    flip_h: bool = False  # left-right
    flip_v: bool = False  # up-down


def _has_display() -> bool:
    if os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("MIR_SOCKET"))


def _peak_from_mapping(mapping: dict) -> Optional[float]:
    vals = [v for v in mapping.values() if v is not None]
    return None if not vals else float(np.max(vals))


# -------------------------- Preprocess --------------------------
def preprocess_frame(frame: np.ndarray, cfg: MonitorCfg) -> np.ndarray:
    if frame is None or frame.size == 0:
        return frame
    if cfg.flip_h and cfg.flip_v:
        return cv2.flip(frame, -1)  # both axes
    if cfg.flip_h:
        return cv2.flip(frame, 1)   # horizontal
    if cfg.flip_v:
        return cv2.flip(frame, 0)   # vertical
    return frame


# -------------------------- ROI detection --------------------------
def find_graph_rois(frame, min_area=2000, max_area=30000) -> List[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 151, 10
    )
    thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois: List[Tuple[int, int, int, int]] = []
    large_frame_roi = None
    frame_height, frame_width = frame.shape[:2]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)

        if min_area < area < max_area:
            if x <= 5 and y <= 5 and w >= frame_width - 10 and h >= frame_height - 10:
                large_frame_roi = (x, y, w, h)
                continue

            margin = 30
            too_close_to_edge = (
                x < margin
                or y < margin
                or x + w > frame_width - margin
                or y + h > frame_height - margin
            )
            if too_close_to_edge and area > 20000:
                continue
            rois.append((x, y, w, h))

    if len(rois) >= 2:
        x_coords = [roi[0] for roi in rois]
        median_x = sorted(x_coords)[len(x_coords) // 2]
        left_rois = [roi for roi in rois if roi[0] < median_x]
        right_rois = [roi for roi in rois if roi[0] >= median_x]
        left_rois.sort(key=lambda r: r[1])
        right_rois.sort(key=lambda r: r[1])
        rois = left_rois + right_rois
    else:
        rois.sort(key=lambda r: (r[1], r[0]))

    if large_frame_roi:
        rois.append(large_frame_roi)

    return rois


def save_rois(path: str, rois: List[Tuple[int, int, int, int]], frame_shape: Tuple[int, int, int]):
    meta = {"frame_h": frame_shape[0], "frame_w": frame_shape[1], "rois": rois}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f)


def load_rois(path: str) -> Optional[List[Tuple[int, int, int, int]]]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r") as f:
        meta = json.load(f)
    rois = meta.get("rois")
    if not isinstance(rois, list):
        return None
    return [tuple(map(int, r)) for r in rois]


def detect_or_load_rois(frame, cfg: MonitorCfg) -> List[Tuple[int, int, int, int]]:
    rois = None
    if cfg.load_rois_path:
        rois = load_rois(cfg.load_rois_path)
        if rois:
            print(f"Loaded {len(rois)} ROIs from {cfg.load_rois_path}")

    if not rois:
        print("Detecting ROIs…")
        rois = find_graph_rois(frame)
        print(f"Detected {len(rois)} ROIs")
        if cfg.save_rois_path:
            save_rois(cfg.save_rois_path, rois, frame.shape)
            print(f"Saved ROIs to {cfg.save_rois_path}")

    # Preview image with green boxes
    visualization_frame = frame.copy()
    for i, (x, y, w, h) in enumerate(rois):
        cv2.rectangle(visualization_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            visualization_frame,
            f"Graph {i + 1}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    roi_preview_path = cfg.roi_preview_filename
    if _has_display() and cfg.show_live_monitor:
        try:
            cv2.imshow("Detected ROIs", visualization_frame)
            cv2.waitKey(800)
            cv2.destroyWindow("Detected ROIs")
        except Exception:
            cv2.imwrite(roi_preview_path, visualization_frame)
            print(f"No GUI available; saved ROI preview to: {roi_preview_path}")
    else:
        cv2.imwrite(roi_preview_path, visualization_frame)
        print(f"Saved ROI preview to: {roi_preview_path}")

    return rois


# -------------------------- Per-frame graph reading --------------------------
def read_graph_line_values_all_x(graph_roi, graph_number):
    if graph_roi is None or graph_roi.size == 0:
        return {}

    h, w = graph_roi.shape[:2]
    hsv = cv2.cvtColor(graph_roi, cv2.COLOR_BGR2HSV)

    # Red detection ranges
    lower_red1 = np.array([0, 120, 70], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 120, 70], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = cv2.bitwise_or(mask1, mask2)

    line_values: Dict[int, Optional[float]] = {}
    for real_x in range(201):
        x_pixel = int((real_x / 200) * w)
        if x_pixel < w:
            column_pixels = red_mask[:, x_pixel]
            red_y_pixels = np.where(column_pixels > 0)[0]
            if len(red_y_pixels) > 0:
                y_pixel = int(np.mean(red_y_pixels))
                real_y = ((h - y_pixel) / h) * 100.0  # map pixel to 0..100
                line_values[real_x] = round(float(real_y), 2)
            else:
                line_values[real_x] = None
        else:
            line_values[real_x] = None
    return line_values


# -------------------------- Main analyzer --------------------------
def analyze_capture_with_csv(
    cap: cv2.VideoCapture,
    outdir: str,
    cfg: MonitorCfg,
    stream_name: str = "stream",
    warmup_frames: int = 0,
    notifier: Optional[Notifier] = None,
):
    os.makedirs(outdir, exist_ok=True)

    # Warmup (webcams)
    if warmup_frames > 0:
        for _ in range(warmup_frames):
            ret, _ = cap.read()
            if not ret:
                break

    # First valid (preprocessed) frame
    first = None
    while True:
        ret, first_frame = cap.read()
        if not ret:
            print("Error: Could not read the first frame.")
            return
        if first_frame is not None and first_frame.size > 0:
            first = preprocess_frame(first_frame, cfg)
            break

    # detect or load ROIs once (on preprocessed frame)
    graph_rois = detect_or_load_rois(first, cfg)
    if not graph_rois:
        print("Could not find any graph ROIs. Exiting.")
        return

    # Live preview window
    if cfg.show_live_monitor and _has_display():
        try:
            cv2.namedWindow("Live Monitor", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Live Monitor", 1280, 720)
        except Exception:
            pass

    # Baselines
    target_graphs = cfg.target_graph_indices
    target_graph_nums = cfg.target_graph_labels

    baselines: Dict[int, Optional[float]] = {}
    peak_history: Dict[int, List[float]] = {g: [] for g in target_graph_nums}
    violate_count: Dict[int, int] = {g: 0 for g in target_graph_nums}
    last_print_frame: Dict[int, Optional[int]] = {g: None for g in target_graph_nums}

    for graph_idx, graph_label in zip(target_graphs, target_graph_nums):
        if graph_idx < len(graph_rois):
            x, y, w, h = graph_rois[graph_idx]
            roi = first[y : y + h, x : x + w]
            mapping = read_graph_line_values_all_x(roi, graph_label)
            baselines[graph_label] = _peak_from_mapping(mapping)
        else:
            baselines[graph_label] = None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{stream_name}_{timestamp}"

    all_points_path = os.path.join(outdir, f"{base}_graph_line_data_full.csv")
    peaks_timeseries_csv = os.path.join(outdir, f"{base}_peaks_timeseries.csv")
    peaks_alerts_csv = os.path.join(outdir, f"{base}_peaks_alerts.csv")

    # CSV writers
    all_points_file = open(all_points_path, "w", newline="")
    all_points_writer = csv.writer(all_points_file)
    header = ["Frame"]
    for graph_num in target_graph_nums:
        for x_pos in range(201):
            header.append(f"Graph_{graph_num}_X{x_pos}")
    all_points_writer.writerow(header)

    peaks_ts_file = open(peaks_timeseries_csv, "w", newline="")
    peaks_ts_writer = csv.writer(peaks_ts_file)
    peaks_ts_writer.writerow(
        ["Frame"]
        + [f"Graph_{g}_peak" for g in target_graph_nums]
        + [f"Graph_{g}_baseline" for g in target_graph_nums]
    )

    alerts_file = open(peaks_alerts_csv, "w", newline="")
    alerts_writer = csv.writer(alerts_file)
    alerts_writer.writerow(["Frame", "Graph_Label", "Peak", "Baseline", "AbsDeviation"])

    # Reset to beginning if file
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    except Exception:
        pass

    frame_number = 0

    try:
        while True:
            ret, raw = cap.read()
            if not ret:
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if frame_count > 0:
                    break
                else:
                    time.sleep(0.005)
                    continue

            frame = preprocess_frame(raw, cfg)

            row_data = [frame_number]
            peaks_now: Dict[int, Optional[float]] = {}

            for graph_idx, graph_label in zip(target_graphs, target_graph_nums):
                if graph_idx < len(graph_rois):
                    x, y, w, h = graph_rois[graph_idx]
                    graph_roi = frame[y : y + h, x : x + w]

                    mapping = read_graph_line_values_all_x(graph_roi, graph_label)

                    # Save full trace
                    for x_pos in range(201):
                        y_value = mapping.get(x_pos, None)
                        row_data.append(y_value if y_value is not None else "")

                    peak_now = _peak_from_mapping(mapping)
                    peaks_now[graph_label] = peak_now

                    # Baseline choice
                    if cfg.use_first_frame_baseline:
                        baseline = baselines.get(graph_label, None)
                    else:
                        if peak_now is not None:
                            peak_history[graph_label].append(peak_now)
                            if len(peak_history[graph_label]) > MonitorCfg.rolling_window:
                                peak_history[graph_label].pop(0)
                        baseline = (
                            float(np.mean(peak_history[graph_label]))
                            if peak_history[graph_label]
                            else None
                        )

                    # Deviation & alerting
                    if baseline is not None and peak_now is not None:
                        dev = abs(peak_now - baseline)
                        if dev > MonitorCfg.tolerance:
                            violate_count[graph_label] += 1
                        else:
                            violate_count[graph_label] = 0

                        if violate_count[graph_label] >= MonitorCfg.min_consecutive_frames:
                            alerts_writer.writerow(
                                [
                                    frame_number,
                                    graph_label,
                                    round(peak_now, 3),
                                    round(baseline, 3),
                                    round(dev, 3),
                                ]
                            )
                            alerts_file.flush()

                            if cfg.print_alerts:
                                last = last_print_frame.get(graph_label)
                                if last is None or (frame_number - last) >= cfg.alert_repeat_every_n_frames:
                                    last_print_frame[graph_label] = frame_number
                                    bell = "\a" if cfg.terminal_beep else ""
                                    print(
                                        f"{bell}\033[91mALERT\033[0m "
                                        f"G{graph_label} frame={frame_number} "
                                        f"peak={peak_now:.2f} baseline={baseline:.2f} "
                                        f"Δ={dev:.2f} (>{cfg.tolerance})",
                                        flush=True,
                                    )
                                    if notifier is not None:
                                        title = f"Graph {graph_label}: Alert"
                                        message = (
                                            f"Frame {frame_number} | "
                                            f"Peak={peak_now:.2f} | "
                                            f"Baseline={baseline:.2f} | "
                                            f"Δ={dev:.2f} (>{cfg.tolerance})"
                                        )
                                        notifier.alert(title, message, key=f"graph-{graph_label}")
                else:
                    for _ in range(201):
                        row_data.append("")
                    peaks_now[graph_label] = None

            # Peaks time-series
            peaks_ts_row = [frame_number]
            for g in target_graph_nums:
                peaks_ts_row.append("" if peaks_now.get(g) is None else round(peaks_now[g], 3))
            for g in target_graph_nums:
                if cfg.use_first_frame_baseline:
                    b = baselines.get(g, None)
                else:
                    b = float(np.mean(peak_history[g])) if peak_history[g] else None
                peaks_ts_row.append("" if b is None else round(b, 3))
            peaks_ts_writer.writerow(peaks_ts_row)
            peaks_ts_file.flush()

            # Full traces row
            all_points_writer.writerow(row_data)

            if frame_number % 100 == 0:
                print(f"Processed frame {frame_number}…")

            # Live preview (corrected orientation)
            if cfg.show_live_monitor and _has_display():
                try:
                    disp = frame.copy()
                    for idx in MonitorCfg.target_graph_indices:
                        if idx < len(graph_rois):
                            x, y, w, h = graph_rois[idx]
                            cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.imshow("Live Monitor", disp)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except Exception:
                    pass

            frame_number += 1

    finally:
        cap.release()
        try:
            if cfg.show_live_monitor and _has_display():
                cv2.destroyAllWindows()
        except Exception:
            pass
        all_points_file.close()
        peaks_ts_file.close()
        alerts_file.close()

    print("\nProcessing complete!")
    print(f"  Graph data:        {all_points_path}")
    print(f"  Peaks time-series: {peaks_timeseries_csv}")
    print(f"  Alerts:            {peaks_alerts_csv}")


# -------------------------- Video/Webcam openers --------------------------
def open_video_file(path: str) -> cv2.VideoCapture:
    # Strip hidden LTR/RTL marks that can sneak in from copy/paste
    for ch in ["\u202A", "\u202B", "\u202C", "\u202D", "\u202E"]:
        path = path.replace(ch, "")
    if not os.path.exists(path):
        print(f"Video path not found: {path}")
        sys.exit(1)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {path}")
        sys.exit(1)
    return cap


def open_webcam(index: int, width: Optional[int], height: Optional[int]) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        print(f"Error: Could not open webcam index {index}")
        sys.exit(1)
    return cap


# -------------------------- CLI --------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Graph monitor with optional pre-processing flips (H/V)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=str, help="Path to a video file")
    src.add_argument("--webcam", type=int, help="Webcam index (e.g., 0)")
    src.add_argument("--input-dir", type=str, help="Process all videos in this folder (recursively)")

    parser.add_argument("--outdir", type=str, default="outputs", help="Output folder (CSV files)")
    parser.add_argument("--warmup-frames", type=int, default=30, help="Webcam warmup frames")
    parser.add_argument("--width", type=int, default=None, help="Webcam width (optional)")
    parser.add_argument("--height", type=int, default=None, help="Webcam height (optional)")

    parser.add_argument("--tolerance", type=float, default=MonitorCfg.tolerance, help="Deviation tolerance")
    parser.add_argument("--rolling-window", type=int, default=MonitorCfg.rolling_window, help="Rolling baseline window N")
    parser.add_argument("--first-frame-baseline", action="store_true", help="Use first frame as fixed baseline")

    parser.add_argument("--save-rois", type=str, default=None, help="Path to save detected ROIs JSON")
    parser.add_argument("--load-rois", type=str, default=None, help="Path to load ROIs JSON")

    parser.add_argument("--show", action="store_true", help="Show preview windows if a display is available")
    parser.add_argument("--popup", action="store_true", help="Show system popup notifications on alerts")
    parser.add_argument("--popup-cooldown", type=int, default=30, help="Min seconds between same-type popups")

    # New: flips
    parser.add_argument("--flip-h", action="store_true", help="Flip image horizontally (mirror left↔right)")
    parser.add_argument("--flip-v", action="store_true", help="Flip image vertically (up↕down)")

    args = parser.parse_args()

    # runtime config
    MonitorCfg.tolerance = args.tolerance
    MonitorCfg.rolling_window = args.rolling_window
    MonitorCfg.use_first_frame_baseline = bool(args.first_frame_baseline)
    MonitorCfg.show_live_monitor = bool(args.show)
    MonitorCfg.save_rois_path = args.save_rois
    MonitorCfg.load_rois_path = args.load_rois
    MonitorCfg.flip_h = bool(args.flip_h)
    MonitorCfg.flip_v = bool(args.flip_v)

    notifier = Notifier(enable=args.popup, cooldown_sec=args.popup_cooldown)

    if args.video:
        cap = open_video_file(args.video)
        analyze_capture_with_csv(
            cap,
            outdir=args.outdir,
            cfg=MonitorCfg,
            stream_name=os.path.splitext(os.path.basename(args.video))[0],
            notifier=notifier,
        )
    elif args.webcam is not None:
        cap = open_webcam(args.webcam, args.width, args.height)
        analyze_capture_with_csv(
            cap,
            outdir=args.outdir,
            cfg=MonitorCfg,
            stream_name=f"webcam{args.webcam}",
            warmup_frames=args.warmup_frames,
            notifier=notifier,
        )
    elif args.input_dir:
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
        pending: List[str] = []
        for root, _, files in os.walk(args.input_dir):
            for f in files:
                if os.path.splitext(f.lower())[1] in video_exts:
                    pending.append(os.path.join(root, f))
        if not pending:
            print(f"No videos found in: {args.input_dir}")
            sys.exit(1)

        print(f"Found {len(pending)} videos. Processing…")
        for p in pending:
            print(f"\n=== {p} ===")
            cap = open_video_file(p)
            analyze_capture_with_csv(
                cap,
                outdir=args.outdir,
                cfg=MonitorCfg,
                stream_name=os.path.splitext(os.path.basename(p))[0],
                notifier=notifier,
            )
    else:
        parser.error("No valid source provided.")


if __name__ == "__main__":
    main()
