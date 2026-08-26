import json
import matplotlib.pyplot as plt
import os
from config import DATA_ROOT, RECORDING_NAME3, SAVEDFILE3

def read_trajectory_from_file(filepath):

    try:
        with open(filepath, 'r') as f:
            content = f.read()
            if not content:
                print(f"Warning: '{filepath}' is empty")
                return None, None
            f.seek(0)
            poses = json.load(f)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' cannot be found")
        return None, None
    except json.JSONDecodeError:
        print(f"Error: File'{filepath}' is not a valid JSON file")
        return None, None

    if not isinstance(poses, list) or not poses:
        print(f"Warning: In'{filepath}' valid poses cannot be found. ")
        return None, None
    
    poses.sort(key=lambda pose: pose['timestamp'])
    
    x_coords = [pose['x'] for pose in poses]
    y_coords = [pose['y'] for pose in poses]
    
    return x_coords, y_coords

def plot_trajectory_comparison(reference_file, reference_label, other_trajectories, output_filename='trajectory_comparison.png'):
    """
    NOTE: `reference_file` is typically AMCL's own pose output (pose_amcl.json) -- i.e. the
    two-stage GMapping+AMCL pipeline's result, plotted against another pose-estimation method
    (e.g. this project's FastSLAM2 output) in `other_trajectories`. Neither is independently-
    verified ground truth (no motion capture/survey data was recorded for these runs), so label
    `reference_label` accordingly (e.g. "AMCL") rather than "Ground Truth".
    """
    plt.figure(figsize=(12, 10))

    gt_x, gt_y = read_trajectory_from_file(reference_file)
    if gt_x and gt_y:
        plt.plot(gt_x, gt_y, color='black', linestyle='-', linewidth=2.5, label=reference_label)
        plt.plot(gt_x[0], gt_y[0], 'go', markersize=10, label='Start') # 标记起点
        plt.plot(gt_x[-1], gt_y[-1], 'ro', markersize=10, label='End')   # 标记终点

    #循环绘制其他需要比较的轨迹
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'] 
    for i, (label, filepath) in enumerate(other_trajectories.items()):
        x, y = read_trajectory_from_file(filepath)
        if x and y:
            color = colors[i % len(colors)]
            plt.plot(x, y, color=color, linestyle='--', linewidth=1.0, label=label)

    plt.title('Trajectory Comparison')
    plt.xlabel('X Coordinate (meters)')
    plt.ylabel('Y Coordinate (meters)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')  # 保持X和Y轴的比例相同，防止轨迹变形

    plt.savefig(output_filename, dpi=300)
    print(f"轨迹对比图已保存为 '{output_filename}'")
    plt.show()


if __name__ == '__main__':
    # AMCL's own pose output, used as the position reference (see docstring above).
    reference_filepath = os.path.join(DATA_ROOT, RECORDING_NAME3, 'pose_amcl.json')

    # {'legend label': 'file path'}
    # TODO: point this at your own FastSLAM2 output (the pose JSON written by Fastslam.py),
    # e.g. os.path.join(DATA_ROOT, RECORDING_NAME1, SAVEDFILE3, 'pose_slam.json')
    comparison_files = {
        'FastSLAM2 (dual-LiDAR)': '/path/to/your/pose_slam.json',
    }
    plot_trajectory_comparison(reference_filepath, 'AMCL', comparison_files)