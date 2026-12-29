import csv, os, time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from std_msgs.msg import Float64
from rclpy.qos import qos_profile_sensor_data

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PX4_LOG_CSV", os.path.join(HERE, "out", "px4_flight.csv"))
DUR = float(os.environ.get("LOG_DUR", "45"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)

class Logger(Node):
    def __init__(self):
        super().__init__("px4_flight_logger")
        self.armed = False
        self.mode = ""
        self.connected = False
        self.rel_alt = 0.0
        self.t0 = time.time()
        self.last = 0.0
        self.rows = []
        self.create_subscription(State, "/mavros/state", self.on_state, 20)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose",
                                 self.on_pose, qos_profile_sensor_data)
        self.create_subscription(Float64, "/mavros/global_position/rel_alt",
                                 self.on_alt, qos_profile_sensor_data)

    def on_state(self, m):
        self.armed = bool(m.armed)
        self.mode = str(m.mode)
        self.connected = bool(m.connected)

    def on_alt(self, m):
        self.rel_alt = float(m.data)

    def on_pose(self, m):
        t = time.time() - self.t0
        if t - self.last < 0.05:
            return
        self.last = t
        p = m.pose.position
        self.rows.append((round(t, 3), round(p.x, 4), round(p.y, 4), round(p.z, 4),
                          round(self.rel_alt, 3), int(self.armed), self.mode))

def main():
    rclpy.init()
    n = Logger()
    end = time.time() + DUR
    try:
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.05)
    finally:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "z", "rel_alt", "armed", "mode"])
            w.writerows(n.rows)
        print("wrote", OUT, len(n.rows), flush=True)
        n.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
