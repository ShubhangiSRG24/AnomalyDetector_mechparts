import cv2


def flip_video(input_path, output_path):
    """
    Flips a video both vertically and horizontally (180-degree rotation).
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {input_path}")
        return

    # video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define codec and VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Processing '{input_path}'...")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip vertically horizontally
        corrected_frame = cv2.flip(cv2.flip(frame, 0), 1)

        out.write(corrected_frame)
        frame_count += 1

        if frame_count % 100 == 0:
            print(f"  Processed {frame_count} / {total_frames} frames")

    cap.release()
    out.release()
    print(f"\n Successfully created correctly oriented video: {output_path}")


if __name__ == "__main__":
    input_file = "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715.avi"
    output_file = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715_oriented.mp4"
    )

    flip_video(input_file, output_file)

# Opencv approach --> leads to an error due to corrupted AVI file
#   Processed 90500 / 90703 frames
# [rawvideo @ 0x1ed57640] Invalid buffer size, packet size 115200 < expected frame_size 153600

# Successfully created correctly oriented video: /home/young/RA project_Spring2025/ToolVideoAnalysis/250715_oriented.mp4


# or ffmpeg command: ffmpeg -i "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715.avi" -vf "vflip,hflip" -c:v libx264 -preset medium -crf 23 "/home/young/RA project_Spring2025/ToolVideoAnalysis/250715_oriented_ffmpeg.mp4"

# ffmpeg video processing also runs into error --> corrupted AVI file

# [rawvideo @ 0x65477a1dc140] Invalid buffer size, packet size 115200 < expected frame_size 153600
# Error while decoding stream #0:0: Invalid argument
