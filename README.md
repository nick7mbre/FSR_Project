# Map-Independent Adaptive Locomotion for a Quadruped Robot on Unknown Slopes

This repository runs a terrain-adaptive trot on a simulated Unitree A1 in MuJoCo. The Python controller estimates the local slope from the last touchdown of each foot and uses that estimate to adjust trunk posture, walking speed and foot placement. Use MuJoCo to run the articulated robot and MATLAB to run the Homework 4 prototype or plot recorded trials.

Final Technical Project of Exam "Field and Service Robotics" - Nicola Settembre

## 0. Set up the Python environment

Open PowerShell in the folder FSR_Project. The project was run on Windows with 64-bit Python 3.15.0. Create the environment once and install the versions used for the experiments.

```powershell
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\python.exe -m pip install mujoco==3.15.0 numpy==2.5.4 scipy==1.18.1 osqp==1.1.3
```

For video recording, make sure `ffmpeg` is available on your PATH. 
The A1 model, meshes and terrain scenes are included in [models/unitree_a1](models/unitree_a1/).

## 1. Run MuJoCo

From the same PowerShell window, start the demo with seed 42. To do this, do:

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --seed 42
```

This opens the MuJoCo viewer and runs the adaptive controller on the seed-42 course for 95 seconds of simulated walking. By default, the script saves an MP4 video and a timestamped CSV in MuJoCo/results. To keep the viewer open and save only the CSV, pass --no-record as shown below.

Specify the demo settings explicitly when adding this flag:
```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain random_course --speed-profile finale --end-after 95 --seed 42 --no-record
```

To try the second course mentioned in the report, change `--seed 42` to `--seed 21`.
To generate a random sequence of slopes with the default demo settings, run the script without arguments. The terminal prints the seed used for that run. Pass it back with --seed to reproduce the same terrain.


## 2. Compare adaptive and baseline control
The run in Section 1 is the adaptive trial. To run the baseline on the same course, use the same seed, controller profile and duration, and add --no-terrain-adaptation. The robot then uses level-ground references throughout the course.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain random_course --seed 42 --speed-profile finale --end-after 95 --no-terrain-adaptation
```

Each run saves a separate CSV in MuJoCo/results.


In the recorded comparison, both robots initially advance at a similar rate. The difference appears first in trunk height. The baseline loses clearance and falls after 1.94 m, while the adaptive robot continues onto the next section.

## 3. Run an isolated ramp

Use the same controller on the 13° ramp to examine the transition from level ground to sustained ascent and back to level ground.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain paper_ramp --slope-deg 13 --speed-profile finale --end-after 26 --headless
```
With --headless, the simulation runs without a viewer or video recording and saves the trial data to CSV. Remove --headless to watch the robot climb the ramp.

## 4. Run the controller tests (optional)

Run the tests from the project root.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\tests.py
```

The tests cover the touchdown-plane estimate, diagonal trot, force constraints, joint torques and command-line settings. To follow the implementation, start with the simulation loop. It reads foot contacts, updates the stance-force QP every 20 ms and applies the combined stance and swing torques.

## 5. Run the MATLAB prototype

In MATLAB, set Current Folder to the repository’s MATLAB directory. Run the following command in the Command Window.

```matlab
main
```

This starts a four-second adaptive trial on a 13° slope using the single-rigid-body model and finite-horizon force MPC from Homework 4. The prototype uses qpSWIFT. The supplied MEX binary runs on 64-bit Windows; other platforms require a compatible build. The six-second trials used in the report are already available in [MATLAB/results](MATLAB/results/).

### Plot the saved experiments

To compare the baseline and adaptive prototypes on each constant slope, run the following commands one at a time. Save or copy any figure you want to keep before the next call, since the plotting function closes existing figure windows.

```matlab
summary13 = compare_results("matlab");
summary20 = compare_results("matlab", "20deg_050ms_6s");
```

To plot the seed-42 comparison from the report, pass the adaptive CSV first and the baseline CSV second. The function finds both files in `MuJoCo/results`. Use `true` for plots and a summary table, or `false` for the table alone.

```matlab
adaptive = "mujoco_visual_random_course_adaptive_speed_tracking_20261105_085851_077350.csv";
baseline = "mujoco_visual_random_course_baseline_speed_tracking_20261105_085852_548242.csv";
summary42 = compare_results("mujoco", {adaptive, baseline}, true);
```

To inspect the individual run shown in the video, select its recording log. This also produces the OSQP residual, iteration and timing plots.

```matlab
demo = "mujoco_visual_random_course_adaptive_finale_20261105_094818_738990.csv";
compare_results("diagnosi", demo, true);
```