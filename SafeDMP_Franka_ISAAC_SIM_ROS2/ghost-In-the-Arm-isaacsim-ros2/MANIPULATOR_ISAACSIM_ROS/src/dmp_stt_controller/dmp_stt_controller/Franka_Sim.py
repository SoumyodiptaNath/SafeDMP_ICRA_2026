import numpy as np
import pybullet_data
import pybullet as pb

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState


#######################################################################################
#######################################################################################


class FrankaPandaArm(Node):
    '''
    A ROS2 node that uses PyBullet as a headless inverse kinematics (IK) solver 
    for a Franka Emika Panda robotic arm.

    Attributes:
        robot_id (int): The unique ID for the robot model loaded in PyBullet.
        ee_idx (int): The joint index for the end-effector link.
        urdf_joint_names (dict): A mapping from URDF joint names to their PyBullet indices.
        joint_states_flag (bool): A flag that becomes true after receiving the first joint state message.
    '''
    
    def __init__(self):
        '''
        Initializes the ROS2 node, connects to PyBullet, and loads the robot model.
        '''
        
        # --- ROS2 Node and Communications Setup ---
        super().__init__("Franka_Node")
        self.get_logger().info("Franka IK Solver Node has started.")

        # Subscribes to the target end-effector pose
        self.create_subscription(Pose, "/goal_pose", self.control_arm, 10)
        # Publishes the calculated joint commands
        self.cmd_pub = self.create_publisher(JointState, "/joint_command", 10)
        # Subscribes to the robot's current joint states to update the internal model
        self.create_subscription(JointState, "/joint_states", self.update_joint_state, 10)
        # Flag to ensure IK is not calculated before the current robot state is known
        self.joint_states_flag = False

        # --- PyBullet Setup ---
        # Connect to PyBullet in DIRECT mode: no GUI or physics simulation is run.
        # It is used purely for its kinematics and collision detection capabilities.
        try:
            pb.connect(pb.DIRECT)
            self.get_logger().info("Successfully connected to PyBullet in DIRECT mode.")
        except pb.error:
            self.get_logger().error("Failed to connect to PyBullet.", exc_info=True)
            return

        # Add the PyBullet data path to the search path to find default URDFs.
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load the robot's URDF model. useFixedBase=True anchors the robot's base to the world origin.
        self.robot_id = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        num_joints = pb.getNumJoints(self.robot_id)
        # The end-effector index is typically the last link in the kinematic chain.
        self.ee_idx = num_joints - 1
        self.get_logger().info(f"Robot model loaded with ID: {self.robot_id} and {num_joints} joints.")

        # --- Joint Mapping ---
        # Create a dictionary to map the string name of each joint to its integer index in PyBullet.
        # This is useful because ROS messages use names, while PyBullet functions use indices.
        self.urdf_joint_names = {}
        for i in range(num_joints):
            joint_info = pb.getJointInfo(self.robot_id, i)
            joint_name = joint_info[1].decode('utf-8')
            self.urdf_joint_names[joint_name] = i
        
        # Define the names of the specific joints we want to control, matching the ROS driver.
        self.sim_joint_names = [
            "panda_joint1", "panda_joint2", "panda_joint3",
            "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7",
        ]


    def update_joint_state(self, msg: JointState):
        '''
        Callback to update the internal PyBullet model with the robot's current joint angles.
        This synchronization is essential for accurate inverse kinematics calculations.
        
        Args:
            msg (JointState): The message containing the current names and positions of the robot's joints.
        '''
        # On the first received message, set the flag and log that the node is ready.
        if not self.joint_states_flag:
            self.get_logger().info("First joint state received. IK solver is now active.")
            self.joint_states_flag = True
            
        # Update the state of each joint in the PyBullet model to match the received message.
        for i, joint_name in enumerate(msg.name):
            if joint_name in self.urdf_joint_names:
                joint_idx = self.urdf_joint_names[joint_name]
                angle = msg.position[i]
                # resetJointState forces the joint to a specific angle without simulation.
                pb.resetJointState(self.robot_id, joint_idx, angle)


    def control_arm(self, msg: Pose, Ki:float=1e-3):
        """
        Calculates the required joint angles to move the end-effector to a target pose
        and publishes them as a joint command.

        Args:
            msg (Pose): The desired 6D pose for the end-effector.
        """
        # Do not proceed if we haven't received the robot's current state yet.
        if not self.joint_states_flag:
            return

        # Extract the target 3D position from the Pose message.
        target_pos = np.array([msg.position.x, msg.position.y, msg.position.z])
        target_orien = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w])

        # Calculate the inverse kinematics to find the joint angles that achieve the target position.
        # PyBullet's IK solver uses the current joint configuration (set by update_joint_state)
        # as the starting point for its optimization.
        target_angles = pb.calculateInverseKinematics(
                    bodyUniqueId=self.robot_id,
                    endEffectorLinkIndex=self.ee_idx,
                    targetPosition=target_pos,
                    targetOrientation=target_orien
                )

        # --- Prepare and Publish the Joint Command ---
        cmd = JointState()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.name = self.sim_joint_names
        cmd.position = [] # This will be populated with the calculated angles.

        # Populate the command message for each controllable joint.
        for joint_name in self.sim_joint_names:
            joint_index = self.urdf_joint_names[joint_name]
            target_joint_angle = target_angles[joint_index]
            
            # The command directly sends the IK solution.
            # A smoother alternative could be a simple proportional controller or filter:
            current_joint_angle = pb.getJointState(self.robot_id, joint_index)[0]
            command = Ki * target_joint_angle + (1 - Ki) * current_joint_angle
            command = target_joint_angle
            cmd.position.append(command)
            
        self.cmd_pub.publish(cmd)


#######################################################################################
#######################################################################################


def main():
    # Initialize the ROS2 client library.
    rclpy.init()
    # Create an instance of the FrankaPandaArm node.
    franka_ik_node = FrankaPandaArm()
    try:
        # Spin the node, allowing its callbacks to be executed until shutdown.
        rclpy.spin(franka_ik_node)
    except KeyboardInterrupt:
        franka_ik_node.get_logger().info("Shutting down Franka IK Node.")
    finally:
        # Cleanly destroy the node and shut down ROS2.
        franka_ik_node.destroy_node()
        rclpy.shutdown()


#######################################################################################
#######################################################################################