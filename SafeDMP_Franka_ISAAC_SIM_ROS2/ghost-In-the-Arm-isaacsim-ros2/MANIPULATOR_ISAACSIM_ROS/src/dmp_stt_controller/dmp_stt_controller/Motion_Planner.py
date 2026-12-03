import numpy as np
from .Controllers import DMP, STT
from .utilities import plot_trajectories, extract_lasa_data

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from rcl_interfaces.msg import SetParametersResult


#######################################################################################
#######################################################################################


class MotionPlanner(Node):
    """
    A motion planning interface that integrates Dynamic Movement Primitives (DMPs) and
    Spatio Temporal Tubes (STT) with a simulated Franka Emika Panda robotic arm using PyBullet.

    Attributes:
        D (DMP): Instance of the DMP class for trajectory generation.
        S (STT): Instance of the STT class for ensuring spatio temporal specifications & safety constraints.
    """

    def __init__(self, DMP_alpha, DMP_n_features, STT_gain, STT_width, dt):
        """
        Initializes the motion planner by setting up the DMP and robot simulator.

        Args:
            DMP_alpha (float): Stiffness parameter for DMP (affects convergence behaviour).
            DMP_n_features (int): Number of basis functions used in the DMP representation.
            STT_gain (float): Controller gain for Spatio Temporal Tubes.
            STT_width (float): Width of the Spatio Temporal Tubes.
        """
        
        # --- Node and Controller Definitions ---
        # Initialize the ROS2 Node with the name "Motion_Planner"
        super().__init__("Motion_Planner")
        
        # State variables
        self.desired_ee_pos = np.zeros(3)      # The target end-effector position sent as a command
        self.ee_pos = None                     # Current end-effector 3D position, updated by subscription
        self.dt = dt                           # Define controller time period (60 Hz)
        
        # --- ROS2 Communications Setup ---
        # Create a timer to call the main control loop at the specified frequency (dt)
        self.create_timer(self.dt, self.step_follow_traj)
        # Create a one-shot timer to start the main sequence after a 1s delay (allows ROS2 to set up)
        self.timer = self.create_timer(1., self.run_sequence)
        
        # Publisher for sending the desired end-effector pose to the robot controller
        self.cmd_pub = self.create_publisher(Pose, "/goal_pose", 10)
        # Subscriber to receive the current end-effector pose from the robot
        self.create_subscription(Pose, "/ee_pose", self.retrieve_ee_pos, 10)
        # Subscriber to receive the pose of a dynamic obstacle
        self.create_subscription(Pose, "/obstacle_pose", self.update_obstacle_pose, 10)

        # --- Controller Initialization ---
        # Initialise Dynamic Movement Primitive (DMP) and Spatio-Temporal Tube (STT) controllers
        self.get_logger().info("Initializing DMP and STT controllers...")
        self.D = DMP(alpha=DMP_alpha, n_features=DMP_n_features)
        self.S = STT(controller_gain=STT_gain, tube_width=STT_width)
    
        # --- Logging and State Flags ---
        self.count = 0           # Timestep counter for periodic data logging
        # Lists to store trajectory data for later plotting and analysis
        self.X_DMP = []          # Stores the nominal trajectory from DMP
        self.X_STT = []          # Stores the rerouted target from STT
        self.X_test = []         # Stores the actual end-effector trajectory
        self.X_train = []      # Stores the final commanded trajectory

        # Flag to indicate if the trajectory following is complete
        self.follow_done = True
                
        # --- ROS2 Parameter Setup ---
        # Declare a ROS parameter 'key' to select the desired trajectory shape
        self.declare_parameter('key', 'S')
        self.key = self.get_parameter('key').value
        # Register a callback function to handle changes to this parameter
        self.add_on_set_parameters_callback(self.param_callback)
        self.get_logger().info("\nMotion Planner started successfully! Waiting for initial end-effector pose...")


    def param_callback(self, params):
        '''
        Callback function for updating the param representing the nominal trajectory being followed.
        This is triggered when the 'key' parameter is changed, e.g., via the command line.
        '''
        for param in params:
            # Check if the changed parameter is 'key' and is of type string
            if param.name == 'key' and param.type_ == param.Type.STRING:
                self.key = param.value
                self.get_logger().info(f"Parameter 'key' changed to: '{self.key}'. Triggering new sequence.")
                # Execute a new motion sequence with the updated trajectory key
                self.run_sequence()
        return SetParametersResult(successful=True)


    def retrieve_ee_pos(self, msg:Pose):
        '''
        Callback function for updating the current end effector position from the /ee_pose topic.

        Args:
            msg (Pose): Current 6D pose of the end effector.
        '''
        # Extract the 3D position from the Pose message and store it as a NumPy array
        self.ee_pos = np.array([msg.position.x, msg.position.y, msg.position.z])

    
    def update_obstacle_pose(self, msg:Pose):
        '''
        Callback function to update the STT controller with obstacle information.
        
        Args:
            msg (Pose): Current 6D pose of the obstacle.
        '''
        obstacle_size = 2e-2
        obstacle_center = np.array([msg.position.x, msg.position.y, msg.position.z])
        
        # Add the obstacle to the STT controller for safety and avoidance calculations
        self.S.add_obst(obstacle_center, obstacle_size)


    def run_sequence(self):
        """
        Plans and initiates the execution of a new trajectory. This involves loading
        a demonstrated trajectory, creating a smooth path to its start, and setting up the controllers.
        """
        # Wait until the first end-effector position is received
        if self.ee_pos is None: 
            self.get_logger().warn("Cannot run sequence, end-effector position is not yet available.")
            return
            
        self.get_logger().info(f"Running new sequence for trajectory: '{self.key}'")
        self.timer.cancel() # Cancel the one-shot startup timer if it's still active

        self.follow_done = True # Reset the completion flag
        
        # Load the demonstrated trajectory data from the LASA dataset based on the current 'key'
        X_track, dt_traj = extract_lasa_data(dataset_dict[self.key])
        self.get_logger().info(f"Loaded dataset '{dataset_dict[self.key]}' with {len(X_track)} points.")
        
        # Generate a straight-line path from the current EE position to the start of the demonstration
        X_init = np.linspace(self.ee_pos, X_track[0], int((np.linalg.norm(self.ee_pos-X_track[0])*1e3)))

        # Combine the initial approach path with the main demonstrated trajectory
        X = np.concatenate((X_init, X_track), axis=0)
        self.desired_ee_pos = np.copy(X[0])
        self.X_train.extend(np.copy(X_track))
        
        # Call the setup function to prepare controllers for execution
        self.setup(dt_traj, X)

    
    def setup(self, dt_traj, X, X_dot=None, X_dot_dot=None, tau=3., goal_offset=None):
        """
        Fits the DMP to a given trajectory and prepares both DMP and STT controllers for tracking.

        Args:
            dt_traj (float): Time step of the demonstration data.
            X (np.ndarray): Reference trajectory (N x 3 array of 3D positions).
            X_dot (np.ndarray or None): Optional velocity data.
            X_dot_dot (np.ndarray or None): Optional acceleration data.
            tau (float): Scaling factor for trajectory duration.
            goal_offset (np.ndarray or None): Optional offset to be applied to the goal.
        """
        self.get_logger().info("Setting up controllers for new trajectory...")
        
        # Teach the DMP the new trajectory by fitting the basis functions
        self.D.fit(X, X_dot, X_dot_dot)
        
        # Scale the total duration of the trajectory based on the number of points and original time step
        tau *= X.shape[0] * dt_traj
        self.get_logger().info(f"Trajectory duration (tau) set to: {tau:.2f} seconds.")
        
        # Reset and configure the DMP and STT controllers with the new trajectory parameters
        self.D.setup_test(tau, self.dt, X[0, :], goal_offset)
        self.S.setup_test(X[0, :], self.dt)
        
        # Reset state variables for the new run
        self.follow_done = False
        self.count = 0
        self.get_logger().info("Setup complete. Starting trajectory following.")
        
    
    def step_follow_traj(self):
        '''
        This is the main control loop, executed at 60 Hz by a timer. It calculates
        and publishes the next desired end-effector position.
        '''
        # Execute only if a trajectory is being followed and the robot's state is known
        if (not self.follow_done) and (self.ee_pos is not None):
        
            # X_ee = np.copy(self.ee_pos)
            X_ee = np.copy(self.desired_ee_pos)
            
            # --- DMP Step: Generate Nominal Trajectory ---
            # Advance the DMP state by one time step (dt) to get the next desired position (DMP_X)
            self.follow_done, DMP_X = self.D.step_sim(X_ee)
            
            # --- STT Step: Ensure Safety and Constraints ---
            # Get a corrective velocity from the STT controller to keep the arm within the safe tube
            STT_X_dot, rerouted_target = self.S.get_ctrl_input(X_ee, DMP_X)
            
            # --- Command Generation ---
            # Calculate the final target position by applying the STT's corrective input to the DMP's output
            desired_ee_pos = np.copy(DMP_X + STT_X_dot * self.dt)
            # Apply a simple low-pass filter for smoother motion
            self.desired_ee_pos += 1e-1*(desired_ee_pos - self.desired_ee_pos) * self.dt
            
            # --- Data Logging ---
            # Store values at a lower frequency (e.g., 5 Hz) for plotting
            if self.count % int(1/(self.dt * 5.)) == 0:
                self.X_DMP.append(np.copy(DMP_X))
                self.X_test.append(np.copy(self.ee_pos))
                self.X_STT.append(np.copy(rerouted_target))
            
            self.count += 1
            if self.follow_done: 
                self.get_logger().info("\nFollowed Trajectory Successfully. Ready for new command.")

            # --- Publish Command ---
            # Create a Pose message and publish the final desired position
            cmd = Pose()
            cmd.position.x = self.desired_ee_pos[0]
            cmd.position.y = self.desired_ee_pos[1]
            cmd.position.z = self.desired_ee_pos[2]
            cmd.orientation.w = 0.0
            cmd.orientation.x = 0.7071068
            cmd.orientation.y = 0.7071068
            cmd.orientation.z = 0.0
            self.cmd_pub.publish(cmd)
                    

#######################################################################################
#######################################################################################


# Dictionary to map single-letter keys to LASA dataset shape names
dataset_dict = {'S': 'Sshape', 'C': 'CShape', 'A': 'Angle', 'L':'Leaf_1'}

def main():
    rclpy.init()
    # Instantiate the MotionPlanner node with specified controller parameters
    MP = MotionPlanner(DMP_alpha=50., DMP_n_features=25, STT_gain=7., STT_width=0.1, dt=1/200.)
    
    try:
        # Spin the node, allowing its timers and callbacks to execute
        rclpy.spin(MP)

    except KeyboardInterrupt:
        # On shutdown (Ctrl+C), plot the collected trajectory data for analysis
        MP.get_logger().info("Shutdown signal received. Plotting trajectories...")
        MP.X_DMP = np.array(MP.X_DMP)[:, 1::-1]
        MP.X_STT = np.array(MP.X_STT)[:, 1::-1]
        MP.X_test = np.array(MP.X_test)[:, 1::-1]
        MP.X_train = np.array(MP.X_train)[:, 1::-1].squeeze()
        
        t_steps = np.linspace(0., 1., MP.X_train.shape[0], True)
        t_steps_max = np.linspace(0., 1., MP.X_DMP.shape[0], True)
        MP.X_train = np.column_stack([np.interp(t_steps_max, t_steps, x) for x in MP.X_train.T])

        plot_trajectories(MP.X_DMP, MP.X_STT, MP.X_test, MP.X_train, MP.S.del_gamma)


#######################################################################################
#######################################################################################