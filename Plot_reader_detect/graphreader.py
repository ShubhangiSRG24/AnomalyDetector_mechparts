import csv

import cv2
import numpy as np


def find_graph_rois(frame, min_area=2000, max_area=30000):
    """
    Detects the rectangular regions of the graphs on the screen.
    This should be run only once if the camera is stationary.
    """
    # grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # adaptive thresholding threshold for small regions instead of one for the whole image.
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
            print(
                f"Candidate contour: area={area:.0f}, position=({x},{y}), size={w}x{h}"
            )

            # Checklarge frame-sized ROI
            if x <= 5 and y <= 5 and w >= frame_width - 10 and h >= frame_height - 10:
                print("  -> Large frame ROI detected, will add last")
                large_frame_roi = (x, y, w, h)
                continue

            # edge filtering for regular graph panels
            margin = 30
            too_close_to_edge = (
                x < margin
                or y < margin
                or x + w > frame_width - margin
                or y + h > frame_height - margin
            )

            if too_close_to_edge and area > 20000:
                print("  -> Excluded: too close to edge and too large")
                continue
            else:
                print("  -> Included as ROI")
                rois.append((x, y, w, h))

    # Custom numbering: LC:1, 2, 3 (top to bottom), RC:4, 5, 6 (top to bottom)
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

    # large frame ROI Graph 7
    if large_frame_roi:
        rois.append(large_frame_roi)
        print("Added large frame ROI as the last graph")

    print(f"Final ROI count: {len(rois)}")
    return rois


def read_graph_line_values_all_x(graph_roi, graph_number):
    """
    Extracts red line values from a graph ROI at ALL X positions from 0 to 200.
    Returns a dictionary with X positions 0-200 as keys and Y values as values.
    """
    if graph_roi is None or graph_roi.size == 0:
        return {}

    h, w = graph_roi.shape[:2]

    # HSV color space for ed detection
    hsv = cv2.cvtColor(graph_roi, cv2.COLOR_BGR2HSV)

    # Define range for red detection
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 + mask2

    # Extract red pixel val from 0 to 200
    line_values = {}

    for real_x in range(201):
        # X coordinate to pixel coordinate
        x_pixel = int((real_x / 200) * w)

        if x_pixel < w:
            column_pixels = red_mask[:, x_pixel]
            red_y_pixels = np.where(column_pixels > 0)[0]

            if len(red_y_pixels) > 0:
                y_pixel = int(np.mean(red_y_pixels))

                # Convert pixel Y coordinate to real graph coordinate
                # Y-axis: 0 to 100 (pixel h to 0 maps to 0 to 100, since y is inverted)
                real_y = ((h - y_pixel) / h) * 100

                line_values[real_x] = round(real_y, 2)
            else:
                line_values[real_x] = None
        else:
            line_values[real_x] = None

    return line_values


def analyze_video_with_csv(video_path, output_csv_path):
    """
    Process video and save ALL graph line values to CSV (X positions 0-200).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    # ROIs on the first frame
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
        cv2.putText(
            visualization_frame,
            f"Graph {i + 1}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    print("Displaying detected ROIs. Press key to continue...")
    cv2.imshow("Detected ROIs", visualization_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Graphs 1, 2, and 5 (indices 0, 1, and 4)
    target_graphs = [0, 1, 4]
    target_graph_nums = [1, 2, 5]

    with open(output_csv_path, "w", newline="") as csvfile:
        csv_writer = csv.writer(csvfile)

        # Header ALL X positions/each graph
        header = ["Frame"]

        # columns for each graph & each X position
        for graph_num in target_graph_nums:
            for x_pos in range(201):
                header.append(f"Graph_{graph_num}_X{x_pos}")

        csv_writer.writerow(header)

        print("Processing and extracting values for graphs 1, 2, and 5")

        frame_number = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            row_data = [frame_number]

            for graph_idx in target_graphs:
                if graph_idx < len(graph_rois):
                    x, y, w, h = graph_rois[graph_idx]
                    graph_roi = frame[y : y + h, x : x + w]

                    # Extract line values
                    line_values = read_graph_line_values_all_x(graph_roi, graph_idx + 1)

                    for x_pos in range(201):
                        y_value = line_values.get(x_pos, None)
                        row_data.append(y_value if y_value is not None else "")
                else:
                    for _ in range(201):
                        row_data.append("")

            csv_writer.writerow(row_data)

            if frame_number % 100 == 0:
                print(f"  Processed frame {frame_number}...")

            frame_number += 1

    cap.release()
    print("\n Video processing complete!")
    print(f" Graph data saved to: {output_csv_path}")
    print(" Extracted actual line values for graphs 1, 2, and 5")


if __name__ == "__main__":
    input_video = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715_oriented_ffmpeg.mp4"
    )
    output_csv = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/graph_line_data_full.csv"
    )

    analyze_video_with_csv(input_video, output_csv)
