import numpy as np
from Motion_Planner import MotionPlanner
from utlities import extract_lasa_data, plot_trajectories


#######################################################################################
#######################################################################################


if __name__ == "__main__":
    
    print("========= Motion Planner Execution Started =========")
    
    # --- Initialization ---
    
    # The 'key' variable controls which LASA dataset to load. It's updated by user input during the simulation.
    key = 'S' 
    
    # Dictionaries to store the full history of trajectories for final plotting
    X_STT_hist = []      # History of the safety-modified STT target
    X_DMP_hist = []      # History of the raw DMP reference trajectory
    X_test_hist = []     # History of the actual robot end-effector path
    X_train_hist = []    # History of the original demonstrated trajectory (downsampled for plotting)
    
    # A dictionary to map single-letter keys to their corresponding LASA dataset names
    dataset_dict = {'S': 'Sshape', 'C': 'CShape', 'A': 'Angle', 'L':'Leaf_1'}
    
    # Initialize the main MotionPlanner class with hyperparameters for DMP and STT controllers
    print("Initializing the Motion Planner with DMP, STT, and PyBullet Simulator...")
    MP = MotionPlanner(DMP_alpha=50., DMP_n_features=20, STT_gain=0.25, STT_width=0.1)
    
    # The main loop continues as long as a valid key is provided (not None).
    # This allows for chaining multiple trajectory demonstrations in a single run.
    while key is not None:
        print(f"\n--- Loading '{dataset_dict[key]}' Trajectory ---")
        # Extract the trajectory data (positions, velocities, accelerations) from the specified LASA dataset file
        X, X_dot, X_dot_dot, dt = extract_lasa_data(dataset_dict[key])
        
        # Visualize the reference trajectory in the simulation window with red lines
        MP.F.draw_path(X)
        
        # --- 1. Reaching Phase ---
        # Before tracking the main trajectory, move the robot arm to the starting point of that trajectory.
        print("Executing: Move to the start of the demonstrated path.")
        start_position = np.array([MP.F.X_offset, X[0, 0], X[0, 1]])
        X_train, X_test, X_DMP, X_STT = MP.reach_target(start_position)
        
        # Append the trajectory data from this "reaching" phase to the history lists
        X_DMP_hist.extend(X_DMP)
        X_STT_hist.extend(X_STT)
        X_test_hist.extend(X_test)
        # Downsample the training data to match the length of the generated DMP data for consistent plotting
        X_train_hist.extend(X_train[np.linspace(0, X_train.shape[0], len(X_DMP), endpoint=False, dtype="int")])
        print("Move to start complete.")
        
        # --- 2. Following Phase ---
        # Now, execute the main demonstrated trajectory.
        # The `follow_traj` function returns the key of any keyboard press that interrupts it.
        print("Executing: Follow the demonstrated path.")
        X_test, X_DMP, X_STT, key = MP.follow_traj(X, X_dot, X_dot_dot, dt, obstacle_size=2e-2)
        
        # Append the trajectory data from this "following" phase to the history lists
        X_DMP_hist.extend(X_DMP)
        X_STT_hist.extend(X_STT)
        X_test_hist.extend(X_test)
        # Downsample the training data again for this phase
        X_train_hist.extend(X[np.linspace(0, X.shape[0], len(X_DMP), endpoint=False, dtype="int")])
        print("Path following complete.")

    # --- Cleanup and Plotting ---
    
    # Properly disconnect from the PyBullet simulation
    MP.quit()
    
    # Convert all history lists into NumPy arrays for easier manipulation
    print("\nSimulation finished. Aggregating data for plotting...")
    X_DMP_hist = np.squeeze(np.array(X_DMP_hist))
    X_STT_hist = np.squeeze(np.array(X_STT_hist))
    X_test_hist = np.squeeze(np.array(X_test_hist))
    X_train_hist = np.squeeze(np.array(X_train_hist))
    
    # Call the plotting function to visualize the results
    print("Plotting trajectories...")
    plot_trajectories(X_DMP_hist, X_STT_hist, X_test_hist, X_train_hist, MP.S.del_gamma)
    
    print("========= Execution Finished =========")
    
#######################################################################################
#######################################################################################