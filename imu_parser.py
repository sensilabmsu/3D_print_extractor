from mcap_ros2.decoder import DecoderFactory
from mcap.reader import make_reader
from datetime import timezone, datetime
import math


class IMU_PARSER:
    def __init__(self, path):
        self.path = path
        self.imu_data = []

    def parse(self):
        with open(self.path, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for schema, channel, message, ros_msg in reader.iter_decoded_messages():
                if (channel.topic == '/mavros/imu/data'):

                    imu_time_secs = ros_msg.header.stamp.sec
                    
                    utc_date_time = datetime.fromtimestamp(imu_time_secs, tz = timezone.utc)
                    readable_utc = utc_date_time.strftime('%Y-%m-%d %H:%M:%S UTC')
                    
                    orientation_x = ros_msg.orientation.x
                    orientation_y = ros_msg.orientation.y
                    orientation_z = ros_msg.orientation.z
                    orientation_w = ros_msg.orientation.w

                    angular_velocity_x = ros_msg.angular_velocity.x
                    angular_velocity_y = ros_msg.angular_velocity.y
                    angular_velocity_z = ros_msg.angular_velocity.z

                    linear_acceleration_x = ros_msg.linear_acceleration.x
                    linear_acceleration_y = ros_msg.linear_acceleration.y
                    linear_acceleration_z = ros_msg.linear_acceleration.z

                    self.imu_data.append({
                        'datetime': readable_utc,
                        'orientation_x':orientation_x,
                        'orientation_y':orientation_y,
                        'orientation_z':orientation_z,
                        'orientation_w': orientation_w,

                        'angular_velocity_x':angular_velocity_x,
                        'angular_velocity_y':angular_velocity_y,
                        'angular_velocity_z':angular_velocity_z,

                        'linear_acceleration_x': linear_acceleration_x,
                        'linear_acceleration_y':linear_acceleration_y,
                        'linear_acceleration_z':linear_acceleration_z,

                        'pitch':  (math.asin(2 * (orientation_w * orientation_y -orientation_z * orientation_x)) * (180 / math.pi)
)

                    })

        return self.imu_data