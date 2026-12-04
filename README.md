# Map-Independent Adaptive Locomotion for a Quadruped Robot on Unknown Slopes


This repository runs a terrain-adaptive trot on a simulated Unitree A1 in MuJoCo. The Python controller estimates the local slope from the last touchdown of each foot and uses that estimate to adjust trunk posture, walking speed and foot placement. Use MuJoCo to run the articulated robot and MATLAB to run the Homework 4 prototype or plot recorded trials.

Field and Service Robotics · University of Naples Federico II · Nicola Settembre · 2025/2026

[Watch the recorded demo](Report/Video_seed42_demo.mp4) · [Read the technical report](Report/Technical_Report_NS.docx) · [View the figures](Report/figures/)

## Set up the Python environment

Open PowerShell in the folder containing this README. The project was run on Windows with 64-bit Python 3.15.0. Create the environment once and install the versions used for the experiments.

```powershell
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\python.exe -m pip install mujoco==3.15.0 numpy==2.5.4 scipy==1.18.1 osqp==1.1.3
```

For video recording, make sure `ffmpeg` is available on your PATH. The A1 model, meshes and terrain scenes are included in [models/unitree_a1](models/unitree_a1/).

## Run the recorded course

From the same PowerShell window, start the demo with seed 42.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --seed 42
```

This opens the MuJoCo viewer, selects the final controller profile and runs the eight-section course for 95 seconds of simulated walking. Each run writes a timestamped MP4 and CSV to [MuJoCo/results](MuJoCo/results/). In the supplied recording, the A1 reaches the final level section at 81.10 s and covers 45.02 m. [Measurements from the recording](Report/seed42.csv)

To try the second course discussed in the report, change `--seed 42` to `--seed 21`. Supplying only the seed keeps the same demo settings.

## Compare adaptive and baseline control

To repeat the experiment without the viewer or video recording, run the following command. When adding options to the demo, specify the terrain, profile and duration explicitly.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain random_course --seed 42 --speed-profile finale --end-after 95 --headless
```

Run it again with terrain adaptation disabled. Both runs use the same terrain and write a separate CSV. The baseline uses level-ground references as the feet move onto the first incline.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain random_course --seed 42 --speed-profile finale --end-after 95 --headless --no-terrain-adaptation
```

In the recorded comparison, both robots initially advance at a similar rate. The difference appears first in trunk height. The baseline loses clearance and falls after 1.94 m, while the adaptive robot continues onto the next section.

![Forward displacement and trunk clearance for the adaptive A1 and the baseline on seed 42](Report/figures/fig10_seed42_comparison.png)

## Run an isolated ramp

Use the same controller on the 13° ramp to examine the transition from level ground to sustained ascent and back to level ground.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\view_h4_trot_slope_adaptive.py --terrain paper_ramp --slope-deg 13 --speed-profile finale --end-after 26 --headless
```

For the steeper trial, set `--slope-deg 18 --end-after 28`. On the constant-grade portions of the recorded trials, the estimated inclinations averaged 12.98° and 17.98°. [Ramp tracking plots](Report/figures/fig08_ramps.pdf)

## Check the controller

Run the tests from the project root.

```powershell
.\.venv-mujoco\Scripts\python.exe .\MuJoCo\tests.py
```

The tests cover the touchdown-plane estimate, diagonal trot, force constraints, joint torques and command-line settings. To follow the implementation, start with the simulation loop. It reads foot contacts, updates the stance-force QP every 20 ms and applies the combined stance and swing torques. [Simulation loop](MuJoCo/view_h4_trot_slope_adaptive.py) · [Controller](MuJoCo/controller.py) · [Robot and terrain interface](MuJoCo/robot_io.py)

## Run the MATLAB prototype

In MATLAB, set **Current Folder** to the repository’s [MATLAB](MATLAB/) directory. Run the following command in the Command Window.

```matlab
main
```

This starts a four-second adaptive trial on a 13° slope using the single-rigid-body model and finite-horizon force MPC from Homework 4. The prototype uses qpSWIFT. The supplied MEX binary runs on 64-bit Windows; other platforms require a compatible build. The six-second trials used in the report are already available in [MATLAB/results](MATLAB/results/).

## Plot the saved experiments

Keep **Current Folder** set to `MATLAB`. To compare the baseline and adaptive prototypes on each constant slope, run the following commands one at a time. Save or copy any figure you want to keep before the next call, since the plotting function closes existing figure windows.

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

The final report figures are available as PDFs for the [MATLAB prototype](Report/figures/fig07_srb.pdf), [seed-42 speed tracking](Report/figures/fig09_seed42_demo.pdf), [baseline comparison](Report/figures/fig10_seed42_comparison.pdf) and [solver diagnostics](Report/figures/fig11_seed42_qp.pdf).

## References

The terrain adaptation follows the contact-based approach of Li et al. The MATLAB force MPC builds on the formulation of Ding et al. [Li et al.](https://doi.org/10.1016/j.jer.2024.05.018) · [Ding et al.](https://arxiv.org/abs/2012.10002)

The Unitree A1 model includes its original documentation and licence. [Model description](models/unitree_a1/README.md) · [Model licence](models/unitree_a1/LICENSE)
