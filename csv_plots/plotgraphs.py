import matplotlib.pyplot as plt
import pandas as pd


def plot_graphs_from_csv(csv_file_path, frame_number=0, save_plot=True):
    """
    Read CSV file and plot the extracted graph data for visual confirmation.

    Args:
        csv_file_path: Path to the CSV file with graph data
        frame_number: Which frame to plot (default: 0 for first frame)
        save_plot: Whether to save the plot as an image file
    """

    # Read the CSV file
    try:
        df = pd.read_csv(csv_file_path)
        print(f" Successfully loaded CSV file with {len(df)} frames")
        print(f" CSV has {len(df.columns)} columns")
    except Exception as e:
        print(f" Error reading CSV file: {e}")
        return

    # Check if the frame exists
    if frame_number >= len(df):
        print(f" Frame {frame_number} not found. Available frames: 0 to {len(df) - 1}")
        return

    # Get the specified frame data
    frame_data = df.iloc[frame_number]

    # Extract X coordinates (0 to 200)
    x_coords = list(range(201))  # 0, 1, 2, ..., 200

    # Create the plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Extracted Graph Data - Frame {frame_number}", fontsize=16, fontweight="bold"
    )

    # Graph 1
    graph1_cols = [col for col in df.columns if col.startswith("Graph_1_X")]
    graph1_values = []
    graph1_x_coords = []

    for i, col in enumerate(sorted(graph1_cols, key=lambda x: int(x.split("_X")[1]))):
        value = frame_data[col]
        if pd.notna(value) and value != "":
            graph1_values.append(float(value))
            graph1_x_coords.append(i)

    if graph1_values:
        ax1.plot(
            graph1_x_coords, graph1_values, "r-", linewidth=2, marker="o", markersize=3
        )
        ax1.set_title("Graph 1", fontweight="bold")
        ax1.set_xlabel("X Position (0-200)")
        ax1.set_ylabel("Y Value (0-100)")
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 200)
        ax1.set_ylim(0, 100)
        print(f" Graph 1: {len(graph1_values)} data points")
    else:
        ax1.text(100, 50, "No data detected", ha="center", va="center", fontsize=12)
        ax1.set_title("Graph 1 - No Data", fontweight="bold")

    # Graph 2
    graph2_cols = [col for col in df.columns if col.startswith("Graph_2_X")]
    graph2_values = []
    graph2_x_coords = []

    for i, col in enumerate(sorted(graph2_cols, key=lambda x: int(x.split("_X")[1]))):
        value = frame_data[col]
        if pd.notna(value) and value != "":
            graph2_values.append(float(value))
            graph2_x_coords.append(i)

    if graph2_values:
        ax2.plot(
            graph2_x_coords, graph2_values, "r-", linewidth=2, marker="o", markersize=3
        )
        ax2.set_title("Graph 2", fontweight="bold")
        ax2.set_xlabel("X Position (0-200)")
        ax2.set_ylabel("Y Value (0-100)")
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 200)
        ax2.set_ylim(0, 100)
        print(f" Graph 2: {len(graph2_values)} data points")
    else:
        ax2.text(100, 50, "No data detected", ha="center", va="center", fontsize=12)
        ax2.set_title("Graph 2 - No Data", fontweight="bold")

    # Graph 5
    graph5_cols = [col for col in df.columns if col.startswith("Graph_5_X")]
    graph5_values = []
    graph5_x_coords = []

    for i, col in enumerate(sorted(graph5_cols, key=lambda x: int(x.split("_X")[1]))):
        value = frame_data[col]
        if pd.notna(value) and value != "":
            graph5_values.append(float(value))
            graph5_x_coords.append(i)

    if graph5_values:
        ax3.plot(
            graph5_x_coords, graph5_values, "r-", linewidth=2, marker="o", markersize=3
        )
        ax3.set_title("Graph 5", fontweight="bold")
        ax3.set_xlabel("X Position (0-200)")
        ax3.set_ylabel("Y Value (0-100)")
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 200)
        ax3.set_ylim(0, 100)
        print(f" Graph 5: {len(graph5_values)} data points")
    else:
        ax3.text(100, 50, "No data detected", ha="center", va="center", fontsize=12)
        ax3.set_title("Graph 5 - No Data", fontweight="bold")

    plt.tight_layout()

    if save_plot:
        plot_filename = f"/home/young/RA project_Spring2025/ToolVideoAnalysis/extracted_graphs_frame_{frame_number}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches="tight")
        print(f" Plot saved as: {plot_filename}")

    plt.show()


def plot_multiple_frames(csv_file_path, frame_numbers=[0, 50, 100, 150]):
    """
    Plot multiple frames to see how the graphs change over time.
    """

    try:
        df = pd.read_csv(csv_file_path)
        print(f" Successfully loaded CSV file with {len(df)} frames")
    except Exception as e:
        print(f" Error reading CSV file: {e}")
        return

    # Filter frame numbers to only include valid ones
    valid_frames = [f for f in frame_numbers if f < len(df)]

    if not valid_frames:
        print(f" No valid frames found. Available frames: 0 to {len(df) - 1}")
        return

    fig, axes = plt.subplots(len(valid_frames), 3, figsize=(18, 5 * len(valid_frames)))
    fig.suptitle("Graph Data Over Multiple Frames", fontsize=16, fontweight="bold")

    if len(valid_frames) == 1:
        axes = axes.reshape(1, -1)

    for row, frame_num in enumerate(valid_frames):
        frame_data = df.iloc[frame_num]

        # Process each graph
        for col, graph_num in enumerate([1, 2, 5]):
            ax = axes[row, col]

            # Get data for this graph
            graph_cols = [c for c in df.columns if c.startswith(f"Graph_{graph_num}_X")]
            values = []
            x_coords = []

            for i, col_name in enumerate(
                sorted(graph_cols, key=lambda x: int(x.split("_X")[1]))
            ):
                value = frame_data[col_name]
                if pd.notna(value) and value != "":
                    values.append(float(value))
                    x_coords.append(i)

            if values:
                ax.plot(x_coords, values, "r-", linewidth=2)
                ax.set_title(f"Frame {frame_num} - Graph {graph_num}")
                ax.set_xlim(0, 200)
                ax.set_ylim(0, 100)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(100, 50, "No data", ha="center", va="center")
                ax.set_title(f"Frame {frame_num} - Graph {graph_num} (No Data)")

            if row == len(valid_frames) - 1:  # Only label x-axis on bottom row
                ax.set_xlabel("X Position (0-200)")
            if col == 0:  # Only label y-axis on leftmost column
                ax.set_ylabel("Y Value (0-100)")

    plt.tight_layout()
    plt.savefig(
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/multiple_frames_comparison1.png",
        dpi=300,
        bbox_inches="tight",
    )
    print(" Multi-frame plot saved as: multiple_frames_comparison.png")
    plt.show()


if __name__ == "__main__":
    # Path to your CSV file
    csv_file_path = (
        "/home/young/RA project_Spring2025/ToolVideoAnalysis/graph_line_data_full.csv"
        # "/home/young/RA project_Spring2025/ToolVideoAnalysis/cleaned_data.csv"
    )

    print(" Plotting extracted graph data for verification...")
    print("=" * 50)

    # Plot first frame
    plot_graphs_from_csv(csv_file_path, frame_number=0)

    # Plot multiple frames for comparison
    print("\n Plotting multiple frames for comparison...")
    plot_multiple_frames(csv_file_path, frame_numbers=[0, 10, 20, 30])
