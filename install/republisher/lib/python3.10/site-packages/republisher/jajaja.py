import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class Ree(Node):

    def __init__(self):
        super().__init__("Republisher")

        # Store latest altitude
        self.latest_alt = None

        # Publisher
        self.repub = self.create_publisher(
            Float64,
            '/republished',
            10
        )

        # Subscriber
        self.mav_sub = self.create_subscription(
            Float64,
            '/mavros/global_position/rel_alt',
            self.callback,
            10
        )

        # Timer (10 Hz)
        self.timer = self.create_timer(
            0.1,
            self.timer_callback
        )

    def callback(self, msg):
        # Save latest altitude
        self.latest_alt = msg.data

    def timer_callback(self):
        # Only publish if we have received data
        if self.latest_alt is None:
            return

        corrected_msg = Float64()
        corrected_msg.data = self.latest_alt - 0.4

        self.repub.publish(corrected_msg)

        self.get_logger().info(
            f"Publishing corrected altitude: {corrected_msg.data:.3f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = Ree()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()