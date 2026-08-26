#!/usr/bin/env python3
"""
Synchronizes and exports front/rear laser scan and odometry data from a ROS bag 
to a specified JSON format for input.

The modified output structure explicitly distinguishes between front and rear lidar data:
{
  "map": {
    "<timestamp>": {
      "front_range": [...], // Front laser data
      "rear_range": [...],  // Rear laser data
      "x": ...,
      "y": ...,
      "theta": ...
    },
    ...
  }
}
"""
import rosbag
import json
import bisect
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
from config import DATA_ROOT, RECORDING_NAME, RECORDING_NAME1,SAVEDFILE2
import os

def find_closest_timestamp(target_ts, timestamp_list, tolerance=0.02):
    """
    Finds the timestamp in the sorted timestamp_list that is closest to target_ts.
    Returns the timestamp if the difference is <= tolerance, otherwise returns None.
    """
    # Find the insertion point for target_ts in the sorted list
    insertion_point = bisect.bisect_left(timestamp_list, target_ts)
    
    candidates = []
    # Check the timestamp at the insertion point
    if insertion_point < len(timestamp_list):
        candidates.append(timestamp_list[insertion_point])
    # Check the timestamp before the insertion point
    if insertion_point > 0:
        candidates.append(timestamp_list[insertion_point - 1])
        
    if not candidates:
        return None
        
    # Find the candidate with the minimum absolute difference
    best_match = min(candidates, key=lambda t: abs(t - target_ts))
    
    # Return the best match only if it's within the tolerance
    return best_match if abs(best_match - target_ts) <= tolerance else None

def convert_bag_to_dual_laser_json(bag_path, output_path):
    # Read odometry data and cache it into odom_buffer
    odom_buffer = {}
    bag = rosbag.Bag(bag_path, 'r')
    for _, msg, _ in bag.read_messages(topics=['/mouse001/odometry']):
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([orientation.x, orientation.y, orientation.z, orientation.w])
        odom_buffer[msg.header.stamp.to_sec()] = {'x': position.x, 'y': position.y, 'theta': yaw}

    # Read front and rear laser scans, caching them separately
    front_laser_buffer = {}
    rear_laser_buffer = {}
    for _, scan_msg, _ in bag.read_messages(topics=['/mouse001/front_laser']):
        front_laser_buffer[scan_msg.header.stamp.to_sec()] = list(scan_msg.ranges)
    for _, scan_msg, _ in bag.read_messages(topics=['/mouse001/rear_laser']):
        rear_laser_buffer[scan_msg.header.stamp.to_sec()] = list(scan_msg.ranges)
    bag.close()

    # Align front and rear laser scans, then align with odometry
    front_timestamps = sorted(front_laser_buffer.keys())
    rear_timestamps = sorted(rear_laser_buffer.keys())
    odom_timestamps = sorted(odom_buffer.keys())
    
    sensor_data = []
    time_tolerance_ms = 0.02  # Time matching tolerance: 20 ms

    for front_ts in front_timestamps:
        # Find the closest rear laser timestamp
        rear_ts = find_closest_timestamp(front_ts, rear_timestamps, time_tolerance_ms)
        if rear_ts is None:
            continue
            
        # Create a composite timestamp for the synchronized scan frame
        scan_timestamp = front_ts#只保存front时间戳
        
        # Find the closest odometry timestamp to the composite scan time
        odom_ts = find_closest_timestamp(scan_timestamp, odom_timestamps, time_tolerance_ms)
        if odom_ts is None:
            continue
        
        # Combine the data into a single entry
        data_entry = {
        'front_range': front_laser_buffer[front_ts],
        'rear_range': rear_laser_buffer[rear_ts]
        }
        data_entry.update(odom_buffer[odom_ts])
        full_entry = {
        "timestamp": scan_timestamp, # 直接保存为数字
        "data": data_entry
        }
        sensor_data.append(full_entry)

    # Write the result to a JSON file
    with open(output_path, 'w') as file_out:
        json.dump({'map': sensor_data}, file_out, indent=4)
        
    print(f"Successfully exported {len(sensor_data)} frames of dual-laser data to {output_path}")

if __name__ == '__main__':
    bag_file_path = os.path.join(DATA_ROOT, RECORDING_NAME1,SAVEDFILE2,  '2_clean.bag')
    output_file_path = os.path.join(DATA_ROOT, RECORDING_NAME1, SAVEDFILE2, 'DualSensorData_2.json')
    convert_bag_to_dual_laser_json(bag_file_path, output_file_path)