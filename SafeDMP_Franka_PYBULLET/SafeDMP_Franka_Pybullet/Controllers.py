import numpy as np


#######################################################################################
#######################################################################################


def derivative(x, dt):
    """
    Compute the numerical derivative of a trajectory using the finite difference method.

    Args:
        x (np.ndarray): Input trajectory of shape (n_steps, n_dims), where n_dims is typically 2 or 3.
        dt (float): Time step between trajectory samples.

    Returns:
        np.ndarray: Derivative of the trajectory with the same shape as input.
                    The first derivative is initialized to zero.
    """
    # Get the number of dimensions from the input trajectory shape
    _, ndims = x.shape
    
    print(f"Calculating derivative for trajectory of shape {x.shape} with dt={dt}")

    # Calculate the difference between consecutive elements along the time axis (axis=0)
    # This approximates the derivative: dx/dt ≈ Δx / Δt
    diff_x = np.diff(x, axis=0) / dt
    
    # The first element of the derivative is undefined by this method, so we prepend a zero vector
    # This ensures the output array has the same shape as the input array
    dxdt = np.vstack((np.zeros((1, ndims)), diff_x))
    
    print(f"--> Shape of the resulting derivative: {dxdt.shape}")
    return dxdt


#######################################################################################
#######################################################################################


class DMP():
    """
    Class for Dynamic Movement Primitives (DMPs), a trajectory representation and 
    generation method used in robot learning from demonstration.

    Attributes:
        alpha (float): Gain for acceleration term.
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
        print("\n--- Initializing DMP ---")
        # Set the primary gain for the transformation system
        self.alpha = alpha
        # Set the damping gain, typically a quarter of the primary gain for critical damping
        self.beta = alpha/4.
        # Set the decay rate for the canonical system
        self.alpha_z = alpha/6.
        # Set the number of basis functions for the forcing term
        self.n_features = n_features
        
        # Additional gains for trajectory adaptation
        self.alpha_e = alpha/10.  # Gain for error dynamics
        self.k_c = alpha * 2.   # Gain for temporal scaling based on deviation

        print(f"DMP Parameters: alpha={self.alpha}, beta={self.beta}, alpha_z={self.alpha_z}")
        print(f"Number of basis functions: {self.n_features}")


    def get_features(self,z):
        '''
        Compute the normalized Gaussian basis function matrix (psi).

        input:
            z : Phase variable values (n_steps,).
            cz: Centers of gaussian in phase domain, array of shape(n_features,).
            hz: Scaling factor for each of the gaussian, array of shape (n_features,).
        returns:
            features: array of shape (n_steps,n_features)
        '''
        # Initialize a matrix to store the activation of each basis function at each time step
        psi_matrix = np.zeros((z.shape[0], self.cz.shape[0]))
        
        print("Generating Gaussian features...")
        # For each time step, calculate the activation of all basis functions
        for i in range(z.shape[0]):
            # Calculate Gaussian activation based on the distance between the phase variable 'z' and the centers 'cz'
            psi_matrix[i, :] = np.exp(-self.hz * np.square(z[i] - self.cz))
            # Normalize the activations at each time step to sum to 1
            psi_matrix[i, :] /= np.sum(psi_matrix[i, :])
        
        print(f"--> Feature matrix shape: {psi_matrix.shape}")
        return psi_matrix
    

    def fit(self, x, xd=None, xdd=None):
        '''
        Learn the weight vector from a demonstrated trajectory using Locally Weighted Regression.

        input:
            x: trajectory data (n_steps, n_dims).

        '''
        print("\n--- Fitting DMP to demonstrated trajectory ---")
        
        # Set the start (x0) and goal (g) points from the demonstration
        self.x0 = x[0, :]
        self.g = x[-1, :]
        print(f"Trajectory Start (x0): {self.x0}, Goal (g): {self.g}")
        
        # Define the duration and time step of the training trajectory
        T_train = 1.0
        dt = T_train/(x.shape[0]-1)
        
        # Calculate velocity and acceleration if not provided
        if xd is None: xd = derivative(x, dt)
        if xdd is None: xdd = derivative(xd, dt)
        
        # Calculate the target for the forcing function (f_target)
        # This is derived by rearranging the DMP transformation system equation
        f_target = xdd - self.alpha * (self.beta * (self.g - x) - xd)
        print(f"Calculated f_target with shape: {f_target.shape}")

        # Set the centers (cz) and scaling factors (hz) for the Gaussian basis functions
        # Centers are spaced exponentially in the phase domain, corresponding to equal spacing in time
        self.cz = np.exp(-self.alpha_z * np.linspace(0, T_train, self.n_features))
        self.hz = self.n_features / self.cz
        
        # Generate the phase variable 'z' for the canonical system over the training duration
        t = np.linspace(0,T_train,x.shape[0])
        z = np.exp(-self.alpha_z*t)
        
        # Compute the feature activation matrix using the phase variable 'z'
        feature = self.get_features(z)

        # Solve for the weights 'w' using the pseudo-inverse for linear regression
        # This finds the weights that best map the features to the target forcing function
        # A spatial scaling term (g - x0) and a temporal term (z) are included
        feature_times_z = feature * z.reshape(-1, 1)
        f_target_by_g_x0 = f_target / (self.g - self.x0)
        self.w = np.linalg.pinv(feature_times_z) @ f_target_by_g_x0
        
        print(f"Successfully learned DMP weights of shape: {self.w.shape}")
        

    def setup_test(self, tau, dt, X, goal_offset=None):
        '''
        Initialize the simulation parameters for trajectory generation.
        
        input:
            tau: (float) Time scaling constant. A larger tau means a slower movement.
            dt: (float) Time step of the simulation.
            X: (np.ndarray) Initial state of the system.
            goal_offset: (np.ndarray) Optional offset to apply to the learned goal.
        '''
        print("\n--- Setting up DMP for simulation ---")
        self.dt = dt      # Simulation time step
        self.tau = tau    # DMP temporal scaling factor
        
        # Initialize the canonical system phase variable to its start value (1.0)
        self.z = 1.
        # Set the initial state of the DMP transformation system
        self.X = np.copy(X)
        # Initialize the deviation error between the DMP reference and the actual trajectory
        self.e = np.zeros_like(X)
        # Initialize the velocity of the DMP state vector
        self.X_dot = np.zeros_like(X)
        
        # Apply an offset to the goal if provided, allowing for spatial generalization
        if goal_offset is not None:
            self.g += goal_offset
            print(f"Applied goal offset. New goal: {self.g}")
        else:
             print(f"Using original goal: {self.g}")
        
    
    def step_sim(self, X, thresh=1e-2):
        '''
        Execute one step of the DMP simulation to generate the next state.
        
        Args:
            X: (np.ndarray) The current actual state of the system being controlled.
            thresh: (float) Threshold distance to the goal to consider it reached.
            
        Returns:
            (int): 1 if the goal is reached, 0 otherwise.
            (np.ndarray): The next state of the DMP reference trajectory.
        '''
        
        # Calculate the activation of Gaussian basis functions at the current phase 'z'
        psi_matrix = np.exp(-self.hz * np.square(self.z - self.cz))
        psi_matrix /= np.sum(psi_matrix)
        
        # Calculate the external forcing term 'f_ext' using the learned weights 'w'
        f_ext = (self.g - self.x0) * self.z * (psi_matrix @ self.w)
        
        # Adaptively scale the temporal factor 'tau' based on the deviation from the reference
        # A larger deviation slows down the DMP's evolution, allowing the system to catch up
        tau = self.tau + self.k_c * np.linalg.norm(self.e)
        deviation = X - self.X
        
        # --- Perform one step of Euler integration ---
        # Update the deviation error 'e'
        self.e += self.alpha_e * (deviation - self.e) * self.dt
        # Update the canonical system phase 'z'
        self.z += - self.alpha_z * self.z * self.dt / tau
        # Calculate the acceleration of the transformation system
        X_dot_dot = (1/np.square(tau))*((self.alpha * (self.beta * (self.g - self.X) - tau * self.X_dot)) + f_ext)
        # Update the position and velocity of the DMP state
        self.X += self.X_dot * self.dt + 0.5 * np.square(self.dt) * X_dot_dot
        self.X_dot += X_dot_dot*self.dt
        
        # Check if the goal has been reached within the specified threshold
        if np.linalg.norm(self.X - self.g) < thresh: 
            return 1, np.copy(self.X) # Return 1 for "goal reached"
        return 0, np.copy(self.X) # Return 0 for "in progress"


#######################################################################################
#######################################################################################


class STT():
    """
    Class for Spatio Temporal Tubes (STT), for designing controllers that provide
    a formal guarantee of ensuring safety and following spatio temporal specifications.

    Attributes:
        controller_gain (float): Tunable gain for the controller.
        tube_width (float): Width of the Spatio-Temporal Tube.
    """
    
    def __init__(self, controller_gain, tube_width):
        '''
        Initialize the STT parameters.
        
        Args:
            controller_gain (float): Tunable gain for controller.
            tube_width (float): Width of the Spatio-Temporal Tube.
        '''
        print("\n--- Initializing Spatio-Temporal Tube (STT) Controller ---")
        self.K = controller_gain
        self.del_gamma = tube_width
        self.obst_flag = 0 # Initialize obstacle flag to false
        print(f"Controller Gain (K): {self.K}, Tube Width (del_gamma): {self.del_gamma}")
        
    
    def add_obst(self, obst_coord, obst_rad):
        '''
        Add a spherical obstacle to the environment.
        
        Args:
            obst_coord (np.ndarray): 3D coordinates of the obstacle's center.
            obst_rad (float): Radius of the spherical obstacle.
        '''
        self.obst_coord = obst_coord
        self.obst_rad = obst_rad
        # Set a flag to indicate the presence of an obstacle
        if obst_coord is not None: 
            self.obst_flag = 1
            print(f"Obstacle added at {self.obst_coord} with radius {self.obst_rad}")
        else: 
            self.obst_flag = 0
            print("No obstacles present.")
            
            
    def get_ctrl_input(self, state, target):
        '''
        Generate a control input to keep the system within the tube and avoid obstacles.
        
        Args:
            state (np.ndarray): Current state of the robot.
            target (np.ndarray): Desired state (center of the tube) from the DMP.
        
        Returns:
            ctrl_input (np.ndarray): Control input to be applied to the robot.
            rerouted_target (np.ndarray): The (potentially modified) target point.
        '''
        # Create a copy of the target, which may be modified if an obstacle is nearby
        rerouted_target = np.copy(target)

        # Check if an obstacle is present and if the target is inside its safety margin
        if self.obst_flag:
            obst_to_target_vec = target - self.obst_coord
            obst_to_target_mag = np.linalg.norm(obst_to_target_vec)
            
            # The clearance is the obstacle radius plus half the tube width
            clearance = self.obst_rad + self.del_gamma * 0.5

            # If the target is too close to the obstacle, reroute it to the edge of the clearance zone
            if obst_to_target_mag <= clearance:
                rerouted_target = (self.obst_coord + (obst_to_target_vec / obst_to_target_mag) * clearance)

        # Calculate the normalized error between the current state and the (rerouted) target
        error = (state - rerouted_target)/(0.5*self.del_gamma)
        error = np.clip(error, -0.99, 0.99)  # Clip to avoid division by zero
        
        # Apply a logarithmic transformation (barrier function) to the error.
        # This creates a strong restoring force as the state approaches the tube boundary.
        transformed_error = np.log((1 + error)/(1 - error))
        
        # Calculate a state-dependent gain 'zi' that increases as the error approaches the boundary
        zi = 4/(self.del_gamma*(1-np.square(error)))
        
        # Calculate the final control input
        ctrl_input = -(self.K * zi * transformed_error)
        
        return ctrl_input, rerouted_target
    

#######################################################################################
#######################################################################################