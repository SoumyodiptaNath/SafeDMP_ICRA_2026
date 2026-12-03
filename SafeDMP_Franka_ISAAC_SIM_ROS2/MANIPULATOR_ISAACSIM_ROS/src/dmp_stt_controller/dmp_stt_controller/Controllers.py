import numpy as np


#######################################################################################
#######################################################################################


def derivative(x, dt=None):
    """
    Compute the numerical derivative of a trajectory using the finite difference method.

    Args:
        x (np.ndarray): Input trajectory of shape (n_steps, n_dims), where n_dims is typically 2 or 3.
        dt (float): Time step between trajectory samples. If None, it's calculated assuming a total duration of 1.0.

    Returns:
        np.ndarray: Derivative of the trajectory with the same shape as input.
                    The first derivative is initialized to zero.
    """
    _, ndims = x.shape
    # If dt is not provided, assume the trajectory spans 1 second.
    dt = 1./(x.shape[0]-1) if dt is None else dt
    # Calculate the difference between consecutive points and divide by dt.
    # The first row is set to zeros as the derivative is undefined at the start.
    return np.vstack((np.zeros((1, ndims)), np.diff(x, axis=0) / dt))


#######################################################################################
#######################################################################################


class DMP():
    """
    Class for Dynamic Movement Primitives (DMPs), a trajectory representation and 
    generation method used in robot learning from demonstration.

    Attributes:
        alpha (float): Gain for acceleration term, defining stiffness.
        beta (float): Gain related to system damping (typically alpha / 4).
        alpha_z (float): Decay rate of canonical system (typically alpha / 6).
        n_features (int): Number of Gaussian basis functions used in the forcing term.
    """
    
    def __init__(self,alpha,n_features):
        """
        Initialize DMP parameters and basis function count.

        Args:
            alpha (float): Primary gain parameter affecting system dynamics.
            n_features (int): Number of Gaussian basis functions used.
        """
        # --- DMP Hyperparameters ---
        self.alpha = alpha                # Stiffness gain
        self.beta = alpha / 4.            # Damping gain, critically damped system
        self.alpha_z = alpha / 6.         # Canonical system decay rate
        self.n_features = n_features      # Number of basis functions
        
        # --- Coupling Term Hyperparameters for Obstacle Avoidance ---
        self.alpha_e = alpha / 10.        # Gain for the error coupling term
        self.k_c = alpha * 50.            # Gain for modulating speed based on deviation


    def get_features(self,z):
        '''
        Compute the normalized Gaussian basis function activation matrix (psi).
        Each basis function is activated depending on the phase variable 'z'.

        Args:
            z (np.ndarray): Phase variable values over time, shape (n_steps,).
        
        Returns:
            np.ndarray: The activation matrix of shape (n_steps, n_features).
        '''
        # Initialize the matrix to store basis function activations
        psi_matrix = np.zeros((z.shape[0], self.cz.shape[0]))
        
        # Calculate the activation for each time step
        for i in range(z.shape[0]):
            # Gaussian activation: exp(-h * (z - c)^2)
            psi_matrix[i, :] = np.exp(-self.hz * np.square(z[i] - self.cz))
            # Normalize the activations at each time step to sum to 1
            psi_matrix[i, :] /= np.sum(psi_matrix[i, :])
        
        return psi_matrix
    

    def fit(self, x, xd=None, xdd=None):
        '''
        Learn the DMP weights from a demonstrated trajectory using linear regression.
        The learned weights (self.w) shape the forcing term to reproduce the trajectory.

        Args:
            x (np.ndarray): Trajectory position data of shape (n_steps, n_dims).
            xd (np.ndarray, optional): Trajectory velocity data.
            xdd (np.ndarray, optional): Trajectory acceleration data.
        '''
        # --- Set Start and Goal States ---
        # The start point (x0) and goal point (g) are the first and last points of the demonstration.
        self.x0 = x[0, :]
        self.g = x[-1, :]
        T_train = 1.0  # Assume a normalized training duration of 1 second
        
        # --- Calculate Derivatives ---
        # If velocity (xd) or acceleration (xdd) are not provided, compute them numerically.
        if xd is None: xd = derivative(x)
        if xdd is None: xdd = derivative(xd)
        
        # --- Calculate Target Forcing Term ---
        # This is the target function f_target that the basis functions will approximate.
        # It's derived by rearranging the DMP transformation system equation:
        # f_target = xdd - alpha * (beta * (g - x) - xd)
        f_target = xdd - self.alpha * (self.beta * (self.g - x) - xd)

        # --- Set Up Basis Functions ---
        # Set the centers (cz) and widths (hz) of the Gaussian basis functions.
        # Centers are spaced evenly in time, which corresponds to an exponential spacing in the phase (z).
        self.cz = np.exp(-self.alpha_z * np.linspace(0, T_train, self.n_features))
        self.hz = self.n_features / self.cz  # Set widths to ensure overlap
        
        # --- Generate Phase and Features ---
        t = np.linspace(0, T_train, x.shape[0])
        z = np.exp(-self.alpha_z * t) # Canonical system phase variable
        feature = self.get_features(z) # Get basis function activations over the trajectory

        # --- Solve for Weights ---
        # Solve the linear system f_target = feature * w for the weights w using the pseudo-inverse.
        # The equation is scaled by (g-x0) and z to match the generation equation.
        feature_times_z = feature * z.reshape(-1, 1)
        f_target_by_g_x0 = f_target / (self.g - self.x0)
        self.w = np.linalg.pinv(feature_times_z) @ f_target_by_g_x0
        

    def setup_test(self, tau, dt, X, goal_offset=None):
        '''
        Initialize the DMP state for generating a new trajectory (a "rollout").
        
        Args:
            tau (float): Time scaling constant. A larger tau slows down the movement.
            dt (float): Time step of the simulation.
            X (np.ndarray): Initial state (position) of the system.
            goal_offset (np.ndarray, optional): Offset to apply to the original goal.
        '''
        self.dt = dt        # Simulation time step
        self.tau = tau      # Temporal scaling factor
        
        # --- Reset Internal State Variables ---
        self.z = 1.                         # Reset canonical system to its start value
        self.X = np.copy(X)                 # Set current DMP position
        self.e = np.zeros_like(X)           # Reset deviation error for coupling term
        self.X_dot = np.zeros_like(X)       # Reset DMP velocity
        
        # --- Apply Spatial Scaling (Goal Offset) ---
        if goal_offset is not None:
            self.g += goal_offset
        
        
    def step_sim(self, X, thresh=1e-2):
        '''
        Execute one time step of the DMP to generate the next desired position.
        
        Args:
            X (np.ndarray): The current actual state of the robot (used for coupling).
            thresh (float): Threshold distance to the goal to consider it reached.
            
        Returns:
            tuple: A tuple containing:
                - (int): 1 if the goal is reached, 0 otherwise.
                - (np.ndarray): The next desired position from the DMP.
        '''
        # --- Calculate Forcing Term ---
        # Get the activation of basis functions at the current phase 'z'.
        psi_matrix = np.exp(-self.hz * np.square(self.z - self.cz))
        psi_matrix /= np.sum(psi_matrix)
        # Calculate the forcing term using the learned weights.
        f_ext = (self.g - self.x0) * self.z * (psi_matrix @ self.w)
        
        # --- Adaptive Temporal Scaling (Coupling) ---
        # Slow down the DMP's evolution if the actual robot deviates from the DMP's reference path.
        tau = self.tau + self.k_c * np.linalg.norm(self.e)
        deviation = X - self.X
        
        # --- Euler Integration of the System ---
        # Update the error coupling term 'e'.
        self.e += self.alpha_e * (deviation - self.e) * self.dt
        # Update the canonical system phase 'z'.
        self.z += -self.alpha_z * self.z * self.dt / tau
        # Calculate the acceleration of the transformation system.
        X_dot_dot = (1/np.square(tau)) * ((self.alpha * (self.beta * (self.g - self.X) - tau * self.X_dot)) + f_ext)
        # Update the DMP's position and velocity.
        self.X += self.X_dot * self.dt + 0.5 * np.square(self.dt) * X_dot_dot
        self.X_dot += X_dot_dot * self.dt
        
        # --- Check for Goal Reaching ---
        if np.linalg.norm(self.X - self.g) < thresh:
            return 1, np.copy(self.X) # Return 1 for "done"
        return 0, np.copy(self.X) # Return 0 for "not done"


#######################################################################################
#######################################################################################


class STT():
    """
    Class for Spatio Temporal Tubes (STT), for designing controllers that provide
    a formal guarantee of ensuring safety and following spatio temporal specifications.
    The controller generates a repulsive velocity to keep the system inside a "tube"
    of a certain width around a reference trajectory.

    Attributes:
        controller_gain (float): Tunable gain (K) for the controller.
        tube_width (float): Width of the Spatio Temporal Tube (del_gamma).
    """
    
    def __init__(self, controller_gain, tube_width):
        '''
        Initialising the STT parameters.
        
        Args:
            controller_gain (float): Tunable gain for the controller.
            tube_width (float): Width of the Spatio Temporal Tube.
        '''
        self.obst_flag = 0            # Flag indicating if an obstacle is active
        self.K = controller_gain      # Controller gain (K)
        self.del_gamma = tube_width   # Full width of the tube

    
    def setup_test(self, X, dt):
        '''Initializes the STT state for a new run.'''
        self.rerouted_target = np.copy(X) # The target point, which may be modified by obstacles
        self.dt = dt                      # Simulation time step
        
    
    def add_obst(self, obst_coord=None, obst_rad=None):
        '''
        For adding a new spherical obstacle to the controller.
        
        Args:
            obst_coord (np.ndarray, optional): 3D coordinates of the obstacle's center.
            obst_rad (float, optional): Radius of the spherical obstacle.
        '''
        self.obst_coord = obst_coord
        self.obst_rad = obst_rad
        # Set the flag to true if obstacle data is valid
        if obst_coord is not None and obst_rad is not None: self.obst_flag = 1
        else: self.obst_flag = 0
        
        
    def get_ctrl_input(self, state, target):
        '''
        Generate a control input (corrective velocity) to keep the state within the tube.
        
        Args:
            state (np.ndarray): Current state of the robot.
            target (np.ndarray): Desired state (center of the tube) from the nominal planner (e.g., DMP).
        
        Returns:
            tuple: A tuple containing:
                - (np.ndarray): The control input (corrective velocity).
                - (np.ndarray): The final (potentially rerouted) target point.
        '''
        rerouted_target = np.copy(target)

        # --- Obstacle Avoidance Logic ---
        if self.obst_flag:
            obst_to_target_vec = target - self.obst_coord
            obst_to_target_mag = np.linalg.norm(obst_to_target_vec)
            # The clearance is the obstacle radius plus half the tube width (safety margin).
            clearance = self.obst_rad + self.del_gamma * 0.5

            # If the target is inside the safety clearance zone of the obstacle...
            if obst_to_target_mag <= clearance:
                # ...reroute the target to be on the boundary of this clearance zone.
                rerouted_target = (self.obst_coord + (obst_to_target_vec / obst_to_target_mag) * clearance)
        
        # Smooth the transition to the new rerouted target using a low-pass filter.
        self.rerouted_target += 5e1 * (rerouted_target - self.rerouted_target) * self.dt

        # --- STT Control Law ---
        # Calculate the normalized error: how far the state is from the tube center, scaled by the tube's half-width.
        error = (state - self.rerouted_target) / (0.5 * self.del_gamma)
        error = np.clip(error, -0.99, 0.99) # Clip error to avoid infinities in the next step
        
        # Apply a logarithmic transformation. This creates a potential field that is shallow
        # near the center and grows infinitely steep at the tube boundaries.
        error_transformed = np.log((1 + error) / (1 - error))
        
        # Calculate the state-dependent multiplier 'zi'. This term also grows as the state approaches the boundary.
        zi = 4 / (self.del_gamma * (1 - np.square(error)))
        
        # The final control input is a velocity that pushes the state back towards the center.
        # Its magnitude is proportional to the gain K, the transformed error, and the zi term.
        ctrl_input = -(self.K * zi * error_transformed)
        
        return ctrl_input, self.rerouted_target