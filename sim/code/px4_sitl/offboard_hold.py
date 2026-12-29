#!/usr/bin/env python3
"""MAVROS offboard position-hold test: stream >2 Hz, then switch, hold, land."""
import csv, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget
from mavros_msgs.srv import SetMode, CommandBool

class OffboardHold(Node):
    def __init__(self):
        super().__init__('atmo_offboard_hold')
        self.pub = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.pose = None
        self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.on_pose, qos_profile_sensor_data)
        self.mode = self.create_client(SetMode, '/mavros/set_mode')
        self.arm = self.create_client(CommandBool, '/mavros/cmd/arming')

    def on_pose(self, msg):
        self.pose = msg.pose.position

    def send(self, x, y, z):
        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
        sp.type_mask = 0b0000111111111000  # position only
        sp.position.x, sp.position.y, sp.position.z = x, y, z
        self.pub.publish(sp)

    def main(self):
        end = time.time() + 10
        while self.pose is None and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.pose is None:
            raise RuntimeError('no local position')
        x, y = self.pose.x, self.pose.y
        z = self.pose.z
        for _ in range(60):  # 2 s at 30 Hz, exceeds 2 Hz requirement
            self.send(x, y, z)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(1/30)
        req = SetMode.Request(); req.custom_mode = 'OFFBOARD'
        if self.mode.wait_for_service(timeout_sec=5):
            fut = self.mode.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5)
        rows = []
        t0 = time.time()
        while time.time() - t0 < 6.0:
            self.send(x, y, z)
            rclpy.spin_once(self, timeout_sec=0.0)
            rows.append((time.time()-t0, self.pose.x, self.pose.y, self.pose.z))
            time.sleep(1/30)
        with open('/home/zy/学校/课设/px4_sitl/out/offboard_hold.csv','w',newline='') as f:
            w=csv.writer(f); w.writerow(['t','x','y','z']); w.writerows(rows)
        req.custom_mode = 'AUTO.LAND'
        if self.mode.wait_for_service(timeout_sec=5):
            fut = self.mode.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5)
        print('offboard samples', len(rows), 'z range', min(r[3] for r in rows), max(r[3] for r in rows))

if __name__ == '__main__':
    rclpy.init(); node = OffboardHold(); node.main(); node.destroy_node(); rclpy.shutdown()
