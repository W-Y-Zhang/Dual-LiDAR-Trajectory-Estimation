# FileName: LidarFusion.py
import numpy as np

class LidarFuser:
    """
    A processor for fusing front and rear dual lidar data.
    
    This modified version correctly handles both the rotation and translation (physical offset)
    of the sensors relative to the robot's base_link, providing a geometrically accurate
    360-degree laser scan.
    """
    def __init__(self):
        # These are fixed hardware values for the specific dual-lidar setup.
        self.angle_min = -2.1981613636016846  
        self.angle_inc = 0.00672220578417182  
        
        # Rotation values confirmed from tf_echo.
        self.front_rot = 0.785                
        self.rear_rot = -2.360                 

        self.front_offset = np.array([0.27, 0.21])
        self.rear_offset  = np.array([-0.27, -0.21])
    
        # Calculate how many "angular bins" are needed to represent a full 360-degree circle.
        self.num_angular_bins = int(np.ceil(2 * np.pi / self.angle_inc))
        # The precise angular step for each bin in the fused 360-degree scan.
        self.angular_step = 2 * np.pi / self.num_angular_bins

    def _transform_scan(self, range_data, rotation_angle, translation_offset):
        """
        Helper function to transform a single lidar scan to the base_link frame.
        """
        # 1. Filter out invalid range measurements
        ranges = np.array(range_data)
        indices = np.arange(len(ranges))
        valid_indices = np.where(ranges < np.inf)[0]

        valid_ranges = ranges[valid_indices]
        valid_angles_in_sensor_frame = self.angle_min + indices[valid_indices] * self.angle_inc

        # 2. Convert from polar to local Cartesian coordinates (sensor's frame)
        x_local = valid_ranges * np.cos(valid_angles_in_sensor_frame)
        y_local = valid_ranges * np.sin(valid_angles_in_sensor_frame)
        
        # 3. Apply rotation and translation to transform to the base_link frame
        c, s = np.cos(rotation_angle), np.sin(rotation_angle)
        x_base = translation_offset[0] + c * x_local - s * y_local
        y_base = translation_offset[1] + s * x_local + c * y_local
        
        return x_base, y_base

    def process_scan(self, front_range_data, rear_range_data):
        """
        Processes raw front and rear lidar data, returning a single, geometrically correct,
        fused 360-degree scan.
        """
        # Step 1: Transform front and rear scans from their local frames to the robot's base_link frame
        front_x, front_y = self._transform_scan(front_range_data, self.front_rot, self.front_offset)
        rear_x, rear_y = self._transform_scan(rear_range_data, self.rear_rot, self.rear_offset)
        
        # Step 2: Combine the two transformed point clouds into a single cloud
        all_x = np.concatenate((front_x, rear_x))
        all_y = np.concatenate((front_y, rear_y))
        
        # Step 3: Convert the combined Cartesian point cloud back into a 360-degree polar laser scan
        new_ranges = np.sqrt(all_x**2 + all_y**2)
        new_angles = np.arctan2(all_y, all_x)
        
        new_angles_normalized = (new_angles + 2 * np.pi) % (2 * np.pi)
        bin_indices = (new_angles_normalized / self.angular_step).astype(int)
        
        # Step 4: Populate the final scan, correctly handling overlaps
        final_ranges = np.full(self.num_angular_bins, np.inf)
        
        if len(bin_indices) > 0:
            sorted_order = np.lexsort((new_ranges, bin_indices))
            sorted_bins = bin_indices[sorted_order]
            sorted_ranges = new_ranges[sorted_order]
            
            unique_bins, first_occurrence_indices = np.unique(sorted_bins, return_index=True)
            
            min_ranges_for_unique_bins = sorted_ranges[first_occurrence_indices]
            
            final_ranges[unique_bins] = min_ranges_for_unique_bins

        return final_ranges