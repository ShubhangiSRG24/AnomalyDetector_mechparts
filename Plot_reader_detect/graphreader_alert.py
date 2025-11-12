import csv
import cv2
import numpy as np
import os
from dataclasses import dataclass

@dataclass
class MonitorCfg:
    # graphs to process
    target_graph_indices = [0, 1, 4]   # Graphs 1, 2, 5 
    target_graph_labels  = [1, 2, 5]

    # Deviation rule
    tolerance = 20.0
    min_consecutive_frames = 3          # avoid flicker

    # Baseline strategy
    use_first_frame_baseline = False    
    rolling_window = 5               

    # UI / headless preview
    show_live_monitor = False           # no UI set to true
    roi_preview_filename = "roi_preview.png"

    print_alerts = True
    terminal_beep = True
    alert_repeat_every_n_frames = 600 

def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY"))

def _peak_from_mapping(mapping: dict) -> float or None:
    """Return max y among valid points in mapping {x:int -> y:float|None}."""
    vals = [v for v in mapping.values() if v is not None]
    return None if not vals else float(np.max(vals))

def find_graph_rois(frame, min_area=2000, max_area=30000):
    """
    Detects the rectangular regions of the graphs on the screen. Run once for stationary camera.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 151, 10
    )
    thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    large_frame_roi = None
    frame_height, frame_width = frame.shape[:2]

    print(f"Frame dimensions: {frame_width}x{frame_height}")
    print(f"Found {len(contours)} total contours")

    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)

        if min_area < area < max_area:
            # full-frame (add last)
            if x <= 5 and y <= 5 and w >= frame_width - 10 and h >= frame_height - 10:
                large_frame_roi = (x, y, w, h)
                continue

            margin = 30
            too_close_to_edge = (
                x < margin or y < margin or x + w > frame_width - margin or y + h > frame_height - margin
            )
            if too_close_to_edge and area > 20000:
                continue
            rois.append((x, y, w, h))

    # left column top->bottom, then right column top->bottom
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
        print("Added large frame ROI as the last graph")

    print(f"Final ROI count: {len(rois)}")
    return rois

def read_graph_line_values_all_x(graph_roi, graph_number):
    """
    Extracts red line values from a graph ROI at ALL X positions from 0 to 200. returns dict values for x, y values
    """
    if graph_roi is None or graph_roi.size == 0:
        return {}

    h, w = graph_roi.shape[:2]
    hsv = cv2.cvtColor(graph_roi, cv2.COLOR_BGR2HSV)

    # Red detection ranges
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2

    line_values = {}
    for real_x in range(201):
        x_pixel = int((real_x / 200) * w)
        if x_pixel < w:
            column_pixels = red_mask[:, x_pixel]
            red_y_pixels = np.where(column_pixels > 0)[0]
            if len(red_y_pixels) > 0:
                y_pixel = int(np.mean(red_y_pixels))
                real_y = ((h - y_pixel) / h) * 100  # map pixel to 0..100
                line_values[real_x] = round(real_y, 2)
            else:
                line_values[real_x] = None
        else:
            line_values[real_x] = None
    return line_values

def analyze_video_with_csv(video_path, output_csv_path):
    """
    Process video and save ALL graph line values to CSV. Monitor per-graph peaks vs baselines.
    """
    base_dir = os.path.dirname(output_csv_path) or "."
    peaks_timeseries_csv = os.path.join(base_dir, "peaks_timeseries.csv")
    peaks_alerts_csv     = os.path.join(base_dir, "peaks_alerts.csv")
    roi_preview_path     = os.path.join(base_dir, MonitorCfg.roi_preview_filename)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    ret, first_frame = cap.read()
    if not ret:
        print("Error: Could not read the first frame.")
        return

    graph_rois = find_graph_rois(first_frame)
    if not graph_rois:
        print("Could not find any graph ROIs. Exiting.")
        return

    visualization_frame = first_frame.copy()
    for i, (x, y, w, h) in enumerate(graph_rois):
        cv2.rectangle(visualization_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(visualization_frame, f"Graph {i + 1}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    if _has_display():
        try:
            cv2.imshow("Detected ROIs", visualization_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            cv2.imwrite(roi_preview_path, visualization_frame)
            print(f"No GUI available; saved ROI preview to: {roi_preview_path}")
    else:
        cv2.imwrite(roi_preview_path, visualization_frame)
        print(f"Headless: saved ROI preview to: {roi_preview_path}")

    # Graphs 1, 2, and 5
    target_graphs = MonitorCfg.target_graph_indices
    target_graph_nums = MonitorCfg.target_graph_labels

    # Fixed baselines from the FIRST frame
    baselines = {}
    for graph_idx, graph_label in zip(target_graphs, target_graph_nums):
        if graph_idx < len(graph_rois):
            x, y, w, h = graph_rois[graph_idx]
            roi = first_frame[y:y+h, x:x+w]
            mapping = read_graph_line_values_all_x(roi, graph_label)
            baselines[graph_label] = _peak_from_mapping(mapping)
        else:
            baselines[graph_label] = None

    print("Baselines (first frame peaks):")
    for g in target_graph_nums:
        print(f"  Graph {g}: {baselines.get(g)}")

    # Prepare big CSV of all x-values
    all_points_file = open(output_csv_path, "w", newline="")
    all_points_writer = csv.writer(all_points_file)
    header = ["Frame"]
    for graph_num in target_graph_nums:
        for x_pos in range(201):
            header.append(f"Graph_{graph_num}_X{x_pos}")
    all_points_writer.writerow(header)

    # Prepare peaks time series CSV
    peaks_ts_file = open(peaks_timeseries_csv, "w", newline="")
    peaks_ts_writer = csv.writer(peaks_ts_file)
    peaks_ts_writer.writerow(
        ["Frame"] +
        [f"Graph_{g}_peak" for g in target_graph_nums] +
        [f"Graph_{g}_baseline" for g in target_graph_nums]
    )

    # Prepare alerts CSV
    alerts_file = open(peaks_alerts_csv, "w", newline="")
    alerts_writer = csv.writer(alerts_file)
    alerts_writer.writerow(["Frame", "Graph_Label", "Peak", "Baseline", "AbsDeviation"])

    # Per-graph state
    violate_count    = {g: 0    for g in target_graph_nums}
    last_print_frame = {g: None for g in target_graph_nums}
    peak_history     = {g: []   for g in target_graph_nums}

    print(f"Processing and extracting values for graphs {target_graph_nums}")
    frame_number = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            row_data = [frame_number]
            peaks_now = {}

            for graph_idx, graph_label in zip(target_graphs, target_graph_nums):
                if graph_idx < len(graph_rois):
                    x, y, w, h = graph_rois[graph_idx]
                    graph_roi = frame[y:y+h, x:x+w]

                    mapping = read_graph_line_values_all_x(graph_roi, graph_label)

                    for x_pos in range(201):
                        y_value = mapping.get(x_pos, None)
                        row_data.append(y_value if y_value is not None else "")

                    peak_now = _peak_from_mapping(mapping)
                    peaks_now[graph_label] = peak_now

                    if MonitorCfg.use_first_frame_baseline:
                        baseline = baselines.get(graph_label, None)
                    else:
                        # Rolling average over last N frames
                        if peak_now is not None:
                            peak_history[graph_label].append(peak_now)
                            if len(peak_history[graph_label]) > MonitorCfg.rolling_window:
                                peak_history[graph_label].pop(0)
                        baseline = np.mean(peak_history[graph_label]) if peak_history[graph_label] else None

                    if baseline is not None and peak_now is not None:
                        dev = abs(peak_now - baseline)
                        if dev > MonitorCfg.tolerance:
                            violate_count[graph_label] += 1
                        else:
                            violate_count[graph_label] = 0

                        # alert
                        if violate_count[graph_label] >= MonitorCfg.min_consecutive_frames:
                            alerts_writer.writerow([
                                frame_number, graph_label,
                                round(peak_now, 3), round(baseline, 3), round(dev, 3)
                            ])
                            alerts_file.flush()

                            if MonitorCfg.print_alerts:
                                last = last_print_frame.get(graph_label)
                                if last is None or (frame_number - last) >= MonitorCfg.alert_repeat_every_n_frames:
                                    last_print_frame[graph_label] = frame_number
                                    bell = "\a" if MonitorCfg.terminal_beep else ""
                                    print(
                                        f"{bell}\033[91mALERT\033[0m "
                                        f"G{graph_label} frame={frame_number} "
                                        f"peak={peak_now:.2f} baseline={baseline:.2f} "
                                        f"Δ={dev:.2f} (>{MonitorCfg.tolerance})",
                                        flush=True
                                    )
                else:
                    for _ in range(201):
                        row_data.append("")
                    peaks_now[graph_label] = None

            peaks_ts_row = [frame_number]
            for g in target_graph_nums:
                peaks_ts_row.append("" if peaks_now.get(g) is None else round(peaks_now[g], 3))
            for g in target_graph_nums:
                if MonitorCfg.use_first_frame_baseline:
                    b = baselines.get(g, None)
                else:
                    b = np.mean(peak_history[g]) if peak_history[g] else None
                peaks_ts_row.append("" if b is None else round(b, 3))
            peaks_ts_writer.writerow(peaks_ts_row)
            peaks_ts_file.flush()

            # Write full row
            all_points_writer.writerow(row_data)

            if frame_number % 100 == 0:
                print(f"Processed frame {frame_number}...")

            frame_number += 1

    finally:
        cap.release()
        all_points_file.close()
        peaks_ts_file.close()
        alerts_file.close()
        if MonitorCfg.show_live_monitor and _has_display():
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    print("\nVideo processing complete!")
    print(f" Graph data saved to: {output_csv_path}")
    print(f" Peaks time-series saved to: {peaks_timeseries_csv}")
    print(f" Alerts saved to: {peaks_alerts_csv}")

if __name__ == "__main__":
    input_video = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715_oriented_ffmpeg.mp4"
    )
    output_csv = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/graph_line_data_full1.csv"
    )

    analyze_video_with_csv(input_video, output_csv)
