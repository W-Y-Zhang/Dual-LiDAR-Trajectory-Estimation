#!/usr/bin/env python3
import rosbag
from tf2_msgs.msg import TFMessage

def filter_bag():
    # TODO: point these at your own input/output bag paths
    input_bag  = '/path/to/your/input.bag'
    output_bag = '/path/to/your/output_clean.bag'

    #Topics to keep
    keep_topics = {
        '/odom',
        '/mouse001/front_laser',
        '/mouse001/rear_laser',
        '/tf',
        '/tf_static'
    }
    #frames to keep
    allowed = {'base_link', 'front_laser', 'rear_laser'}

    #Open the bag, original bag to be read, new bag to be written
    inbag  = rosbag.Bag(input_bag,  'r')
    outbag = rosbag.Bag(output_bag, 'w')

    for topic, msg, t in inbag.read_messages():
        if topic not in keep_topics:
            continue

        #Dynamic tf
        if topic == '/tf':
            f = TFMessage()
            f.transforms = [
                tr for tr in msg.transforms
                if tr.child_frame_id in allowed
            ]
            if f.transforms:
                outbag.write('/tf', f, t)

        #static tf
        elif topic == '/tf_static':
            f = TFMessage()
            f.transforms = [
                tr for tr in msg.transforms
                if tr.child_frame_id in allowed
            ]
            if f.transforms:#At least one transform
                outbag.write('/tf_static', f, t)#write(topic,msg,t)

        else:
            outbag.write(topic, msg, t)

    inbag.close()
    outbag.close()
    print(f'Filtered bag written to {output_bag}')

if __name__ == '__main__':
    filter_bag()
