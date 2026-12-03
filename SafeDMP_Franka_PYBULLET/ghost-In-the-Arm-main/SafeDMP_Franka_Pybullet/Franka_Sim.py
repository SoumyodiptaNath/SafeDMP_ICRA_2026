'''
pybullet: The main library that provides access to the physics engine, robot control APIs, rendering, collision detection, and simulation stepping.

pybullet_data: Includes common 3D models, such as ground planes and robot URDFs (Universal Robot Description Format), used in many simulations.

bullet_client: A wrapper that allows you to manage multiple simulation instances or separate physics clients (useful for parallel simulations or isolating environments).
'''

import os
import pybullet
import numpy as np
import pybullet_data
from time import sleep
from pybullet_utils import bullet_client


#######################################################################################
#######################################################################################


class FrankaPandaArm(bullet_client.BulletClient):
    '''
    A class to control a Franka robotic arm in Pybullet.

    Inherits from:
        bullet_client.BulletClient: A wrapper to manage individual physics clients.

    Attributes:
        X_offest (float): X-axis offset for the arm's initial position for 2D input data.
        dt (float): Simulation timestep.
        botID (int): ID of the loaded robot.
        ee_idx (int): Index of the end effector joint.
        ee_pos (np.array): End effector current position.
    '''
    
    def __init__(self, X_offset=0.35, dt=5e-3):
        """
        Initializes the simulation environment and loads the robot model.

        Args:
            X_offset (float): Offset in the X direction for the robot base.
            dt (float): Simulation timestep in seconds.
        """
        print("\n--- Initializing PyBullet Simulation Environment ---")
        
        # Initialize the BulletClient with a GUI connection
        super().__init__(connection_mode=pybullet.GUI)

        self.dt = dt              # Time quantizer for each simulation step
        self.X_offset = X_offset  # Offset for converting 2D data to 3D space
        
        ## --- Simulation Setup ---
        # Set the gravity for the simulation
        self.setGravity(0, 0, -9.81)
        # Disable PyBullet's default real-time simulation to step manually
        self.setRealTimeSimulation(0)
        
        ## --- Visualizer Settings ---
        # Set a dark background color for the GUI window
        self.configureDebugVisualizer(rgbBackground=[0., 0., 0.])
        # Disable the default GUI elements (like sliders and buttons)
        self.configureDebugVisualizer(self.COV_ENABLE_GUI, 0)
        # Disable rendering initially to speed up loading
        self.configureDebugVisualizer(self.COV_ENABLE_RENDERING, 0)
    
        # Add the path for pybullet_data to find default URDFs
        self.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load a transparent ground plane
        self.loadURDF("plane_transparent.urdf")
        print("Loaded transparent ground plane.")

        # Load the Franka Panda robot arm URDF
        # useFixedBase=1 ensures the robot's base is static
        self.botID = self.loadURDF(os.path.join("franka_panda", "panda.urdf"), useFixedBase=1)
        print(f"Loaded Franka Panda arm with botID: {self.botID}")
        
        # Initialize the sphere_id to None, as no obstacle is present initially
        self.sphere_id = None
        
        # The end effector is the last link in the robot's kinematic chain
        self.ee_idx = self.getNumJoints(self.botID) - 1
        # Get the initial position of the end effector
        # getLinkState returns a tuple; the 4th element is the world position of the link's center of mass
        self.ee_pos = np.array(self.getLinkState(self.botID, self.ee_idx)[4])
        print(f"End effector index: {self.ee_idx}")
        print(f"Initial end effector position: {self.ee_pos}")

        # Set the camera position and orientation for a better view
        self.resetDebugVisualizerCamera(1.75, 270, -140, [0., 0., 0.])
        # Re-enable rendering now that setup is complete
        self.configureDebugVisualizer(self.COV_ENABLE_RENDERING, 1)
        

    def retrieve_ee_pos(self, draw_flag=False):
        """
        Updates the current end effector position. Optionally draws a debug line.

        Args:
            draw_flag (bool): If True, draw a line from previous to current EE position.
        """
        # getLinkState returns info about the link; the 0th element is the world position
        curr_ee_pos = np.array(self.getLinkState(self.botID, self.ee_idx)[0])
        
        # If flagged, draw a green line to trace the end effector's path
        if draw_flag==1: 
            self.addUserDebugLine(self.ee_pos, curr_ee_pos, [0, 1, 0], 2)
            
        # Update the stored end effector position
        self.ee_pos = curr_ee_pos
        
    
    def add_obst(self, position, radius):
        '''
        Adding a spherical obstacle of desired radius at the desired position.
        
        Args:
            position (np.ndarray): 3D coordinates of the center of the spherical obstacle.
            radius (float): radius of the spherical obstacle.
        '''
        if position is not None:
            print(f"Adding spherical obstacle at {position} with radius {radius}.")
            # First, create the visual properties of the sphere
            self.sphereID = self.createVisualShape(self.GEOM_SPHERE, radius=radius, rgbaColor=[0.2, 0.6, 1.0, 1.0])

            # Then, create the actual physical body in the simulation
            # A baseMass of 0 makes the object static
            self.sphere_id = self.createMultiBody(
                baseMass=0.,
                baseVisualShapeIndex=self.sphereID,
                basePosition=position
            )
        
            
    def process_coord(self, ee_pos, offset_flag=1):
        '''
        Converts 2D coordinates (from datasets like LASA) to 3D simulation coordinates.
        
        Args:
            ee_pos: End Effector Position (or any coordinate to be converted).
            offset_flag: If true, add the X-axis offset (for positions). If false, use 0 (for velocities).
        '''
        # Check if the input is a 2D coordinate array
        if ee_pos.shape[0] == 2:
            # Create a copy to avoid modifying the original array
            processed_pos = np.copy(ee_pos)
            # Determine the offset value based on the flag
            offset = self.X_offset if offset_flag else 0.
            # Prepend the offset to create a 3D coordinate
            processed_pos = np.array([offset, processed_pos[0], processed_pos[1]])
            return processed_pos
        return ee_pos
    
        
    def control_arm(self, desired_ee_pos):
        """
        Moves the robotic arm to a desired end effector position using inverse kinematics.

        Args:
            desired_ee_pos (np.ndarray): Desired position as a 2D (Y,Z) or 3D (X,Y,Z) vector.
        """
        # Calculate the required joint angles to reach the desired end-effector position
        target_joint_angles = self.calculateInverseKinematics(self.botID, self.ee_idx, desired_ee_pos)
        
        # Send a command to the robot's joint motors
        # This sets the target position for each joint
        self.setJointMotorControlArray(
            bodyUniqueId=self.botID, 
            jointIndices=range(len(target_joint_angles)), 
            controlMode=self.POSITION_CONTROL, 
            targetPositions=target_joint_angles
        )

    
    def draw_path(self, X, step=25):
        """
        Visualizes a 2D path in the YZ-plane with red debug lines.

        Args:
            X (np.ndarray): Sequence of (Y, Z) points along the desired path (trajectory).
            step (int): Number of points to skip between line segments for faster rendering.
        """
        print(f"Drawing desired path in red with {X.shape[0]} points...")
        # Iterate through the trajectory points, skipping by 'step' to reduce the number of lines
        for i in range(0, X.shape[0]-step, step):
            # Define the start and end points of a small line segment in 3D space
            start_point = [self.X_offset, X[i, 0], X[i, 1]]
            end_point = [self.X_offset, X[i+step, 0], X[i+step, 1]]
            # Draw the line segment in the simulation window
            self.addUserDebugLine(start_point, end_point, [1, 0, 0], lineWidth = 2, lifeTime = 25)
        
    def remove_obst(self):
        '''
        Removes the obstacle from the simulation if it exists.
        '''
        if self.sphere_id is not None:
            print(f"Removing obstacle with ID: {self.sphere_id}")
            # Use the PyBullet API to remove the specified body
            self.removeBody(self.sphere_id)
            # Reset the ID to None to indicate no obstacle is present
            self.sphere_id = None

    def step_sim(self):
        """
        Advances the simulation by one timestep and pauses to approximate real-time.
        """
        # Tells the physics engine to advance by one time step (self.dt)
        self.stepSimulation()
        # Pauses the Python script to make the simulation viewable
        sleep(self.dt)


#######################################################################################
#######################################################################################
