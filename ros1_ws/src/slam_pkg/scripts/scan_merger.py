#!/usr/bin/env python3
import rospy
import tf2_ros
import tf2_geometry_msgs
import tf                                          
import tf.transformations                          
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PointStamped
from message_filters import Subscriber, ApproximateTimeSynchronizer
import numpy as np

class ScanMerger:
    def __init__(self):
        rospy.init_node('scan_merger')
        #Publisher for the merged LaserScan
        self.pub = rospy.Publisher('/scan', LaserScan, queue_size=1)

        #TF2 buffer and listener for transform lookup
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        #Static transforms from base_link to each laser (obtained via tf_echo)
        self.front_pos = (0.27, 0.21, 0.0)
        self.front_quat = tf.transformations.quaternion_from_euler(0, 0, 0.785)
        self.rear_pos  = (-0.27, -0.21, 0.0)
        self.rear_quat = tf.transformations.quaternion_from_euler(0, 0, -2.360)

        #Synchronize front and rear LaserScan topics
        front_sub = Subscriber('/mouse001/front_laser', LaserScan)
        rear_sub  = Subscriber('/mouse001/rear_laser', LaserScan)
        sync = ApproximateTimeSynchronizer([front_sub, rear_sub], queue_size=10, slop=0.05)
        sync.registerCallback(self.merge_scans)

    def merge_scans(self, front_scan: LaserScan, rear_scan: LaserScan):
        merged_points = []  #List of tuples: (angle_in_base, range, intensity)

        #Process front and rear scans
        for scan in (front_scan, rear_scan):
            #Extract the bare frame name (without namespace)
            frame = scan.header.frame_id.split('/')[-1]
            try:
                #Lookup transform from laser frame to base_link
                transform = self.tf_buffer.lookup_transform(
                    'base_link', frame, scan.header.stamp, rospy.Duration(1.0)
                )
            except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
                rospy.logwarn(f"TF lookup failed for '{frame}': {e}")
                return

            #Project each beam to Cartesian, transform, then back to polar
            for i, distance in enumerate(scan.ranges):
                if not np.isfinite(distance):
                    continue  # Skip invalid measurements (inf or NaN)
                angle = scan.angle_min + i * scan.angle_increment
                x_l = distance * np.cos(angle)
                y_l = distance * np.sin(angle)

                #Create a PointStamped for TF transform
                point = PointStamped()
                point.header.frame_id = frame
                point.header.stamp    = scan.header.stamp
                point.point.x, point.point.y, point.point.z = x_l, y_l, 0.0

                #Transform point to base_link frame
                transformed = tf2_geometry_msgs.do_transform_point(point, transform)

                #Convert back to polar coordinates
                r_b   = np.hypot(transformed.point.x, transformed.point.y)
                ang_b = np.arctan2(transformed.point.y, transformed.point.x)
                intensity = scan.intensities[i] if scan.intensities else 0.0
                merged_points.append((ang_b, r_b, intensity))

        if not merged_points:
            return  # No valid points collected

        #Determine merged scan angular parameters
        angles = [p[0] for p in merged_points]
        amin, amax = min(angles), max(angles)
        inc = front_scan.angle_increment
        count = int(round((amax - amin) / inc)) + 1

        #Initialize the output LaserScan
        out_scan = LaserScan()
        out_scan.header.stamp       = front_scan.header.stamp
        out_scan.header.frame_id    = 'base_link'
        out_scan.angle_min          = amin
        out_scan.angle_max          = amax
        out_scan.angle_increment    = inc
        out_scan.time_increment     = min(front_scan.time_increment, rear_scan.time_increment)
        out_scan.scan_time          = max(front_scan.scan_time, rear_scan.scan_time)
        out_scan.range_min          = min(front_scan.range_min, rear_scan.range_min)
        out_scan.range_max          = max(front_scan.range_max, rear_scan.range_max)
        out_scan.ranges             = [float('inf')] * count
        out_scan.intensities        = [0.0] * count

        #Fill in merged data, taking minimum range and maximum intensity per angle
        for ang, dist, inten in merged_points:
            idx = int(round((ang - amin) / inc))
            if 0 <= idx < count:
                if np.isfinite(out_scan.ranges[idx]):
                    out_scan.ranges[idx]      = min(out_scan.ranges[idx], dist)
                    out_scan.intensities[idx] = max(out_scan.intensities[idx], inten)
                else:
                    out_scan.ranges[idx]      = dist
                    out_scan.intensities[idx] = inten

        #Publish the merged scan
        self.pub.publish(out_scan)

if __name__ == '__main__':
    ScanMerger()
    rospy.spin()
