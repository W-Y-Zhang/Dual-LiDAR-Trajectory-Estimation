#!/usr/bin/env python3
"""
pose_recorder.py

Subscribes to the front laser scan topic and, for each incoming scan message,
looks up the robot’s pose in the 'map' frame at the exact scan timestamp.
On shutdown, writes a JSON array of objects, each with named fields:
  timestamp, x, y, z, qx, qy, qz, qw
"""

import rospy
import tf2_ros
import json
from sensor_msgs.msg import LaserScan

class PoseRecorder:
    def __init__(self):
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        #Output of the file
        # TODO: override via <param name="out_file" value="..."/> in your launch file
        self.out_file = rospy.get_param('~out_file', '/path/to/your/output/poses.json')

        #Store list of dict records
        self.records = []

        #Hook for shutdown and subscriber
        rospy.on_shutdown(self.save_json)
        rospy.Subscriber('/scan', LaserScan, self.on_scan)

        rospy.loginfo(f"PoseRecorder started. Recording to '{self.out_file}' on shutdown.")

    def on_scan(self, msg: LaserScan):
        stamp = msg.header.stamp
        try:
            trans = self.tf_buffer.lookup_transform(
                'map', 'base_link', stamp, rospy.Duration(0.1)
            )
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn(f"TF lookup failed at {stamp.to_sec():.6f}: {e}")
            return

        t = trans.transform.translation
        r = trans.transform.rotation
        #Record as dict with named keys
        rec = {
            'timestamp': stamp.to_sec(),
            'x': t.x, 'y': t.y, 'z': t.z,
            'qx': r.x, 'qy': r.y, 'qz': r.z, 'qw': r.w
        }
        self.records.append(rec)

    def save_json(self):
        """
        On shutdown, write the list of dicts to the JSON file.
        """
        try:
            with open(self.out_file, 'w') as f:
                json.dump(self.records, f, indent=2)
            rospy.loginfo(f"Saved {len(self.records)} pose records to '{self.out_file}'")
        except IOError as e:
            rospy.logerr(f"Failed to write JSON: {e}")

if __name__ == '__main__':
    rospy.init_node('pose_recorder')
    PoseRecorder()
    rospy.spin()

