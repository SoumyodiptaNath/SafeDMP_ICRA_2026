# Robotic Motion Planning with SafeDMP in IsaacSim using ROS2

This project demonstrates a robust motion planning framework for a Franka Emika Panda robotic arm. The system learns complex trajectories from human demonstrations and ensures the robot follows them safely, avoiding obstacles in real-time.

The core of this project combines two powerful control techniques:
1.  **Dynamic Movement Primitives (DMP):** The robot learns a *nominal* (ideal) trajectory from the [LASA Handwriting Dataset](https://khansari.github.io/LASA-project/) (e.g., 'S', 'C', 'L' shapes).
2.  **Spatio-Temporal Tubes (STT):** A real-time safety layer that generates a "tube" around the desired path. If the robot deviates or an obstacle appears, the STT controller calculates a corrective velocity to push the robot back to safety.

The entire system is orchestrated using **ROS2** and simulated in **NVIDIA IsaacSim**. A glimpse of the expected simulation result is shown below and the link to the entire video is available [here!](https://youtu.be/BwlsczsXxHs)

<br>
<img width="8085" height="2850" alt="IsaacSim_Franka_S_Obstacle_Combo" src="https://github.com/user-attachments/assets/a45dadbd-2102-42d5-a500-1743d5ec2949" />

---

## 🚀 System Architecture

This project is not a single program but a decoupled system of three independent ROS2 nodes that communicate with each other.

1.  **NVIDIA IsaacSim (The Simulator):**
    * Runs the 3D physics simulation and renders the Franka Emika Panda Manipulator.
    * **Publishes:** `/ee_pose`, `/joint_states`, and `/obstacle_pose`.
    * **Subscribes:** `/joint_command` (to move the robot's joints).

2.  **`Motion_Planner.py` (The Brain):**
    * **Subscribes:** `/ee_pose` and `/obstacle_pose` from IsaacSim.
    * **Logic:**
        1.  Runs the **DMP** to get the next *ideal* target point.
        2.  Feeds this point into the **STT** controller.
        3.  The STT checks for obstacles and safety limits, then provides a *corrected* target.
    * **Publishes:** The final, safe `/goal_pose` (as an end-effector position).

3.  **`Franka_Sim.py` (The IK Solver):**
    * This node acts as a "headless" inverse kinematics service.
    * **Subscribes:** `/goal_pose` (from the Motion Planner) and `/joint_states` (from IsaacSim).
    * **Logic:** Uses `PyBullet` in the background to instantly calculate the joint angles needed to reach the desired `/goal_pose` from the current robot state.
    * **Publishes:** The final `/joint_command` (a list of joint angles) to IsaacSim.

This decoupled design is powerful: you could swap IsaacSim for a real robot, or swap the PyBullet IK solver for another, without changing the core motion planning logic.

---

## 🛠️ Installation

1.  **Install ROS2:** This project is built on ROS2 (e.g., Humble). Follow the official [ROS2 Installation Guide](https://docs.ros.org/en/humble/Installation.html).

2.  **Install NVIDIA IsaacSim:**
    * Download and install [NVIDIA IsaacSim 4.5](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html).

3.  **Clone the Repository:**
    Clone this repository into your ROS2 workspace's `src` folder (e.g., `~/ros2_ws/src/`).

4.  **Install Python Dependencies:**
    This project requires several Python packages. A `requirements.txt` file should look like this:

    ```text
    # requirements.txt
    numpy
    matplotlib
    pyLasaDataset
    pybullet
    # rclpy, geometry_msgs, etc., are part of your ROS2 installation
    ```
    Install them using:
    ```bash
    pip install -r requirements.txt
    ```

5.  **Build the ROS2 Workspace:**
    Navigate to the root of your workspace (e.g., `~/ros2_ws`) and run:
    ```bash
    colcon build --symlink-install
    ```

## 🏃 How to Run

1.  **Step 1: Launch IsaacSim**
    * Open IsaacSim using `./isaac-sim.sh`.
    * Load the provided `.usd` scene file (e.g., `franka_scene.usd`). This scene should contain the Franka robot, the obstacle, and the necessary ROS2 bridge components.
    * Press the **"Play"** button at the top of the IsaacSim interface to start the physics simulation and activate the ROS2 bridges.

2.  **Step 2: Source your ROS2 Workspace**
    Open a new terminal and source your workspace.
    ```bash
    # Navigate to your ROS2 workspace
    cd ~/ros2_ws
    # Source the setup file
    source install/setup.bash
    ```

3.  **Step 3: Launch the IK Solver Node**
    In the same terminal, launch the `Franka_Sim.py` node:
    ```bash
    ros2 run dmp_stt_control Franka_Sim
    ```
    You should see a log message: "Franka IK Solver Node has started."

4.  **Step 4: Launch the Motion Planner**
    Open a *second* terminal and source your workspace again (as in Step 2). Then, launch the `Motion_Planner.py` node:
    ```bash
    ros2 run dmp_stt_control Motion_Planner
    ```

At this point, you should see the robot in IsaacSim start to move, following the default 'S' trajectory.

---

## 🎮 Live Interaction: Changing Trajectories & Avoiding Obstacles

A key feature of this system is its real-time adaptability. You can interact with the simulation *while it is running* in two major ways:

### 1\. Dynamic Obstacle Avoidance

The red ball in the IsaacSim scene is a **live obstacle**.

You can **click and drag the red ball** within the IsaacSim viewport while the simulation is running. The robot will instantly react to its new position.

**How it works:**

  * IsaacSim publishes the obstacle's 3D coordinates to the `/obstacle_pose` topic.
  * Our `Motion_Planner` node subscribes to this topic.
  * The **STT (Spatio-Temporal Tube)** controller (our "Safe DMP" layer) receives these updates and recalculates the safe "tube" in real-time, rerouting the robot's target to avoid the obstacle.

### 2. Changing the Target Trajectory

You can change the trajectory the robot is following *without stopping the code*. The `Motion_Planner` node "listens" for parameter changes.

Open a *third* terminal, source your workspace, and use the `ros2 param` command:

```bash
# To switch to a "C" shape:
ros2 param set /Motion_Planner key "C"

# To switch to an "Angle" shape:
ros2 param set /Motion_Planner key "A"

# To switch to a "Leaf" shape:
ros2 param set /Motion_Planner key "L"

# To switch back to the "S" shape:
ros2 param set /Motion_Planner key "S"
````

The robot will complete its current run and then immediately start the new trajectory you selected.

When you are finished, press `Ctrl+C` in the `Motion_Planner` terminal. This will automatically trigger `plot_trajectories` to open a window showing the performance of the final run.

---

## 📁 File Breakdown

Here is what each file does:

### `Motion_Planner.py`
This is the main control node and the "brain" of the operation.

* `MotionPlanner(Node)`: The main ROS2 node class.
* `__init__(...)`: Initializes the ROS2 publishers, subscribers, and timers. It also creates instances of the `DMP` and `STT` controllers.
* `param_callback(...)`: A ROS2 parameter callback that lets you dynamically change the trajectory (e.g., from 'S' to 'C') *while the code is running*.
* `retrieve_ee_pos(...)`: Callback to get the robot's current position from the simulator.
* `update_obstacle_pose(...)`: Callback to update the STT controller with the obstacle's current location.
* `run_sequence(...)`: Loads the demonstration data from the LASA dataset and prepares the controllers for a new run.
* `step_follow_traj(...)`: **This is the main control loop.** It runs at 200 Hz. In each step, it:
    1.  Gets the ideal path point from `DMP.step_sim()`.
    2.  Gets a corrective velocity from `STT.get_ctrl_input()`.
    3.  Calculates the final, safe target position.
    4.  Publishes this position to the `/goal_pose` topic.
* `main()`: Starts the ROS2 `MotionPlanner` node. When you press `Ctrl+C`, it calls `plot_trajectories` to show you the results.

-----

### `Franka_Sim.py`
This node is a dedicated inverse kinematics (IK) solver service. It uses `PyBullet` in `DIRECT` mode (no GUI) for its fast and reliable IK calculations.

* `FrankaPandaArm(Node)`: The ROS2 node for the IK solver.
* `__init__(...)`: Connects to PyBullet in headless mode and loads the Franka `panda.urdf` file to build a kinematic model.
* `update_joint_state(...)`: A critical callback that subscribes to `/joint_states`. It forces the PyBullet model to "snap" to the real robot's current joint angles before every IK calculation. This ensures the IK solution is always accurate.
* `control_arm(...)`: The main callback. It receives a `/goal_pose` from the planner, runs `pb.calculateInverseKinematics()`, and publishes the resulting joint angles to the `/joint_command` topic.

-----

### `Controllers.py`
This file contains all the core mathematics for trajectory generation and safety.

* `derivative(...)`: A simple helper function to numerically calculate the derivative of a trajectory.
* `DMP` class:
    * `fit(...)`: Learns the DMP `weights` by "fitting" them to a demonstration trajectory.
    * `step_sim(...)`: Runs one time-step of the DMP simulation to get the next desired point on the path.
* `STT` class:
    * `add_obst(...)`: Updates the controller with obstacle information.
    * `get_ctrl_input(...)`: **The core safety logic.** It calculates a corrective velocity based on the robot's distance from the center of the "safe tube" and any obstacles. It uses a logarithmic potential field that "pushes" the robot back to safety with increasing force as it nears a boundary.

----- 
 
### `utilities.py`
Helper functions for loading data and visualization.

* `extract_lasa_data(...)`: Loads a specific shape from the `pyLasaDataset` library, scales it, and formats it for the controllers.
* `plot_trajectories(...)`: A sophisticated `matplotlib` function that creates the final multi-panel animated plot, comparing the original demonstration, the DMP's ideal path, the STT's corrected path, and the robot's actual path.

---
