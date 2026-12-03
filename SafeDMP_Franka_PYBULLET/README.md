
-----

# Robotic Motion Planning with SafeDMP in PyBullet

This project demonstrates a sophisticated approach to robot arm control, combining trajectory learning with real-time safety guarantees. The system learns complex, human-like movements from a single demonstration and ensures the robot executes them safely, even with dynamic obstacles.

The core of this project is the integration of **Dynamic Movement Primitives (DMPs)** for trajectory generalization and **Spatio-Temporal Tubes (STTs)** for enforcing safety constraints, all visualized in the **PyBullet** physics simulator. A glimpse of the expected simulation result is shown below and the link to the entire video is available [here!](https://youtu.be/BwlsczsXxHs)

<br>
<img width="5060" height="2031" alt="Franka_S_Obst_SafeDMP_Combo" src="https://github.com/user-attachments/assets/537158ce-37a6-4927-9306-7b16e6dc30c3" />



-----

## Core Concepts 🧠

  - **Dynamic Movement Primitives (DMP):** A powerful mathematical framework for learning, representing, and generalizing trajectories from demonstrations. Think of it as teaching the robot "muscle memory" for a specific motion, which can then be adapted to new start and end points.

  - **Spatio-Temporal Tubes (STT):** A control method that creates a virtual "safety corridor" or tube around the desired trajectory. The controller ensures the robot's end-effector always stays within this tube. If the robot deviates or an obstacle appears, the STT calculates a corrective force to guide it back to safety.

-----

## Getting Started 🚀

Follow these steps to get the simulation up and running on your local machine.

### Prerequisites

You'll need Python 3 and `pip` installed. You will also need to download the URDF files for the Franka Panda arm.

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/Tiwari-Pranav/ghost-In-the-Arm.git
    cd ghost-In-the-Arm-main
    ```

2.  **Create a virtual environment (Recommended):**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**

    ```bash
    pip install numpy pybullet pyLasaDataset matplotlib
    ```

### How to Run

The main entry point of the project is `main.py`.

1.  **Execute the main script:**
    ```bash
    python3 SafeDMP_Franka_Pybullet/main.py # On Windows, use simply python
    ```
    
2.  The simulation window will open, and the robot will first move to the start of the 'S'-shaped trajectory and then begin to follow it.

### Interacting with the Simulation

You can interact with the simulation in real-time using your keyboard:

  - **Press `O`:** This will dynamically place a new obstacle on the path ahead of the robot. The STT controller will immediately react to ensure the robot moves around it safely.
  - **Press `C`, `A`, or `S`:** Pressing one of these keys will interrupt the current trajectory and load the next one from the LASA dataset (`CShape`, `Angle`, or `SShape`, respectively).
  - **Press any other key:** This will interrupt the current trajectory and gracefully exit the simulation loop.

-----

## Project Structure & File Descriptions 📂

Here's a breakdown of each file and the role it plays in the project.

### `main.py`

This is the main executable script that ties everything together.

  - **`if __name__ == "__main__":`**: The primary execution block.
      - Initializes the `MotionPlanner` with hyperparameters for the DMP and STT controllers.
      - Runs the main `while` loop, which loads a trajectory from the LASA dataset (`Sshape` by default).
      - Calls the `reach_target` method to move the arm to the starting position.
      - Calls the `follow_traj` method to execute the main trajectory.
      - Collects trajectory data throughout the simulation for final plotting.
      - Gracefully quits the simulation and calls `plot_trajectories` to generate the final animated output.

### `Motion_Planner.py`

This file contains the high-level class that orchestrates the simulation, learning, and control.

  - **`MotionPlanner` class**: A central hub that connects the simulator (`FrankaPandaArm`), the trajectory learner (`DMP`), and the safety controller (`STT`).
      - **`__init__`**: Initializes instances of the DMP, STT, and FrankaPandaArm classes.
      - **`reach_target`**: A utility function to move the robot arm in a straight line from its current position to a desired target.
      - **`follow_traj`**: The core control method. It fits the DMP to a given trajectory, then enters a simulation loop where it gets the desired state from the DMP, calculates a safety correction from the STT, commands the robot, and steps the simulation. It also handles the keyboard input for dynamic interaction.
      - **`quit`**: A simple method to safely disconnect from the PyBullet server.

### `Controllers.py`

This file implements the core algorithms for trajectory learning and safety control.

  - **`derivative` function**: A utility function to compute the numerical derivative of a trajectory using finite differences, necessary for calculating velocity and acceleration from position data.

  - **`DMP` class**: Implements the Dynamic Movement Primitive algorithm.

      - **`__init__`**: Sets up the DMP hyperparameters (`alpha`, `beta`, etc.).
      - **`get_features`**: Computes the activation of Gaussian basis functions, which form the building blocks of the learned trajectory.
      - **`fit`**: The "learning" step. It takes a demonstrated trajectory and calculates the optimal weights for the basis functions to replicate it.
      - **`setup_test`**: Initializes the DMP system for a new trajectory generation task.
      - **`step_sim`**: Executes one time step of the DMP, generating the next desired point on the trajectory.

  - **`STT` class**: Implements the Spatio-Temporal Tube safety controller.

      - **`__init__`**: Sets up the STT parameters (controller gain and tube width).
      - **`add_obst`**: Informs the controller about the position and size of an obstacle.
      - **`get_ctrl_input`**: The core safety function. It calculates a corrective velocity vector to push the robot away from tube boundaries and obstacles, ensuring safety.

### `Franka_Sim.py`

This file encapsulates all interactions with the PyBullet physics engine.

  - **`FrankaPandaArm` class**: Manages the simulation environment.
      - **`__init__`**: Sets up the PyBullet client, configures the GUI, sets gravity, and loads the ground plane and the Franka Panda robot's URDF model.
      - **`retrieve_ee_pos`**: Gets the current 3D position of the robot's end-effector.
      - **`add_obst` / `remove_obst`**: Adds or removes a visual sphere in the simulation to represent an obstacle.
      - **`process_coord`**: A helper function to convert 2D coordinates from the LASA dataset into 3D coordinates for the simulation.
      - **`control_arm`**: Moves the robot arm by calculating the necessary joint angles using inverse kinematics (`calculateInverseKinematics`) and sending the command to the robot's motors.
      - **`draw_path`**: Visualizes a desired trajectory in the simulation using debug lines.
      - **`step_sim`**: Advances the physics simulation by one time step.

### `utlities.py`

This file contains helper functions for data handling and visualization. (Note: The filename contains a typo, "utlities" instead of "utilities").

  - **`extract_lasa_data`**: A function to load a specific trajectory from the `pyLasaDataset` library. It handles scaling and offsetting to map the handwriting data into the robot's workspace.
  - **`plot_trajectories`**: A sophisticated plotting function using `matplotlib` to create the final animated, multi-panel visualization seen in `Output.png`. It dynamically updates the plot frame-by-frame to show the progression of the different trajectories over time.
