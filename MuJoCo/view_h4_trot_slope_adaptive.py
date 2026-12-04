"""Visualise the paper-inspired, map-independent adaptive trot on a slope."""

import argparse
from contextlib import nullcontext
import secrets
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from controller import (
    FootPlaneEstimator, HomeworkTrot, StanceMPC, TimedTrotStop,
    speed_reference_from_terrain,
)
from robot_io import (
    SLOPE_10_DEG_SCENE,
    TRANSITION_10_DEG_SCENE,
    SMOOTH_TRANSITION_10_DEG_SCENE,
    LATERAL_SLOPE_10_DEG_SCENE,
    CLIMB_TRANSITION_SCENE,
    configure_climb_transition,
    configure_paper_ramp,
    configure_random_slope_course,
    configure_smooth_transition,
    joint_pd_torque,
    joint_tracking_torque,
    load_a1_torque_model,
    read_robot_state,
    stance_forces_to_joint_torque,
    swing_foot_position_torque,
    swing_joint_targets_from_foot_targets,
)


SETTLE_TIME_S = 0.5
STANCE_POSTURE_KP = 8.0
FLAT_STANCE_POSTURE_KP = 18.0
SLOPE_BLEND_START_DEG = 5.0
SLOPE_BLEND_END_DEG = 10.0
DESIRED_FORWARD_VELOCITY_M_S = 0.30
MINIMUM_FORWARD_VELOCITY_M_S = 0.21
DOWNHILL_MINIMUM_FORWARD_VELOCITY_M_S = 0.12
SPEED_SLOPE_LIMIT_DEG = 13.0
# With a stable 13-degree trot, the cadence-only experiment did not increase
# measured forward speed.  Increase the stance-force velocity feedback instead
# so the MPC requests more tangential ground reaction force.
FORWARD_VELOCITY_GAIN = 22.0
# One controlled speed-up step: increase the forward touchdown distance while
# retaining the stable H4 trot timing.  The pure Eq. (73)--(74) foothold is
# kept available below for comparison, but was slower in the 13-degree trial.
FOOTHOLD_VELOCITY_GAIN = 1.25
SWING_CARTESIAN_KP = 30.0
SWING_CLEARANCE_M = 0.10
# A small local contact reflex for a foot that touches while it is still in
# the scheduled swing phase.  It is deliberately small: it is a clearance
# correction, not a terrain-map-dependent re-planning step.
EARLY_CONTACT_REFLEX_LIFT_M = 0.012
# A short, local velocity cue complements the position lift when a foot is
# still reported in contact during its scheduled swing.  It is deliberately
# modest and is enabled only after a debounce period in the dedicated profile.
EARLY_CONTACT_REFLEX_VELOCITY_M_S = 0.10
# When a foot should already support the body but has not touched down, ask
# only that foot for a small additional local-normal descent.
LATE_TOUCHDOWN_DESCENT_M = 0.0
TERRAIN_ADAPTATION_ENABLED = True
# Reference-paper Eq. (69): adapt the height command from the locally fitted
# terrain normal.  The simulator terrain itself is never supplied here.
PAPER_ADAPTIVE_HEIGHT = True
# Reference-paper Eq. (73)--(74): place a swing foot below its hip along the
# world vertical, then add the local velocity-based foot-placement correction.
# This remains map-independent: it uses only body state and the local estimate.
PAPER_TELESCOPIC_FOOTHOLD = False
# The cadence-only experiment did not improve speed; keep the stable gait
# timing while testing the MPC's longitudinal force feedback separately.
GAIT_PROFILE = "trot"
GAIT_TIMINGS_S = {
    "trot": (0.30, 0.15),
    "trot_fast": (0.26, 0.14),
    "trot_run": (0.12, 0.20),
}

# Retained validated profile and one separately tested speed candidate.
# Terrain geometry is never part of the controller configuration.
SPEED_PROFILES = {
    "osqp_stance_fast": {
        "speed": 0.5,
        "slope_speed": 0.4,
        "speed_slope_limit_deg": 13,
        "foothold_gain": 0.5,
        "swing_kp": 300,
        "swing_clearance": 0.12,
        "late_descent_clearance_fraction": 0.5,
        "late_touchdown_descent": 0.006,
        "early_contact_confirmation_s": 0.03,
        "forward_gain": 24,
        "yaw_wrench_weight": 3,
        "roll_pitch_wrench_weight": 5,
        "mpc_iterations": 2000,
        "lateral_position_gain": 6,
        "slope_stance_posture_kp": 0,
        "gait_profile": "trot",
        "qp_solver": "osqp",
        "swing_kd": 10,
        "swing_joint_kp": 60,
        "stance_damping_compensation": 1
    }
}
SPEED_PROFILES["speed_tracking"] = {
    **SPEED_PROFILES["osqp_stance_fast"],
    "flat_stance_posture_kp": 0.0,
    "roll_pitch_wrench_weight": 3.0,
    "speed": 0.60,
    "slope_speed": 0.50,
}
# Give roll and pitch more weight at changes of grade.
SPEED_PROFILES["finale"] = {
    **SPEED_PROFILES["speed_tracking"],
    "roll_pitch_wrench_weight": 5.0,
}

# Configurazione della demo. Il seed si puo scegliere dal terminale.
DEMO_ARGS = [
    "--speed-profile", "finale",
    "--terrain", "random_course",
    "--end-after", "95",
]

# Valori predefiniti per le prove avviate con argomenti espliciti.
DEFAULT_TERRAIN = "paper_ramp"
DEFAULT_SLOPE_DEG = 13.0
END_AFTER_S = 20.0
RECORD_VIDEO = True
# The project ramp scene allocates this offscreen framebuffer explicitly.
VIDEO_WIDTH_PX = 1280
VIDEO_HEIGHT_PX = 720
VIDEO_FPS = 30


# Regola quanto richiamare i giunti di appoggio verso la posa nominale al variare della pendenza stimata.
def stance_posture_gain(
    estimated_slope_deg: float, terrain_adaptation_enabled: bool,
    slope_gain: float = STANCE_POSTURE_KP,
    flat_gain: float = FLAT_STANCE_POSTURE_KP,
) -> float:
    """Use the same smooth terrain-estimate-based gain schedule as the test."""
    if not terrain_adaptation_enabled:
        return flat_gain
    blend = np.clip(
        (estimated_slope_deg - SLOPE_BLEND_START_DEG)
        / (SLOPE_BLEND_END_DEG - SLOPE_BLEND_START_DEG),
        0.0,
        1.0,
    )
    blend = blend * blend * (3.0 - 2.0 * blend)
    return (
        (1.0 - blend) * flat_gain
        + blend * slope_gain
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--terrain", choices=("paper_ramp", "smooth_transition", "climb_transition", "random_course", "transition", "constant", "lateral"),
        default=DEFAULT_TERRAIN, help="simulator scene",
    )
    parser.add_argument("--slope-deg", type=float, default=DEFAULT_SLOPE_DEG,
                        help="simulator-only angle for constant or smooth-transition terrain")
    parser.add_argument("--stop-after", type=float, default=0.0,
                        help="walking time in seconds; 0 keeps walking")
    parser.add_argument("--end-after", type=float, default=END_AFTER_S,
                        help="end the trial after this simulated time without entering hold mode")
    parser.add_argument("--seed", type=int,
                        help="seed for random_course; omit it for a new random course")
    parser.add_argument("--speed", type=float, default=DESIRED_FORWARD_VELOCITY_M_S,
                        help="level-ground forward-speed command in m/s")
    parser.add_argument("--slope-speed", type=float, default=MINIMUM_FORWARD_VELOCITY_M_S,
                        help="minimum forward-speed command at the slope limit in m/s")
    parser.add_argument("--speed-slope-limit-deg", type=float,
                        default=SPEED_SLOPE_LIMIT_DEG,
                        help="local estimated grade where --slope-speed is reached")
    parser.add_argument("--speed-reference-slew-m-s2", type=float, default=0.0,
                        help="maximum rate for locally estimated speed-reference changes; 0 disables filtering")
    parser.add_argument("--foothold-gain", type=float, default=FOOTHOLD_VELOCITY_GAIN,
                        help="stride-length gain multiplying stance_time * desired speed")
    parser.add_argument("--swing-kp", type=float, default=SWING_CARTESIAN_KP,
                        help="Cartesian position gain for swing-foot tracking")
    parser.add_argument("--swing-kd", type=float, default=0.8,
                        help="Cartesian swing velocity gain in N s/m")
    parser.add_argument("--swing-joint-kp", type=float, default=12.0,
                        help="IK swing joint-position gain in Nm/rad")
    parser.add_argument("--stance-damping-compensation", type=float, default=0.0,
                        help="fraction of known stance joint viscous damping to compensate")
    parser.add_argument("--slope-stance-posture-kp", type=float,
                        default=STANCE_POSTURE_KP,
                        help="joint-posture gain reached on locally estimated slopes")
    parser.add_argument("--flat-stance-posture-kp", type=float,
                        default=FLAT_STANCE_POSTURE_KP,
                        help="nominal joint-posture spring during stance on level ground")
    parser.add_argument("--swing-clearance", type=float, default=SWING_CLEARANCE_M,
                        help="normal-direction swing-foot clearance in metres")
    parser.add_argument("--early-lift-clearance-fraction", type=float, default=0.0,
                        help="fraction of clearance reached earlier in the swing arc")
    parser.add_argument("--late-descent-clearance-fraction", type=float,
                        default=0.0,
                        help="fraction of swing clearance retained just before touchdown")
    parser.add_argument("--early-contact-confirmation-s", type=float, default=0.0,
                        help="persistent swing-contact time required to confirm local touchdown")
    parser.add_argument(
        "--early-contact-reflex", action=argparse.BooleanOptionalAction,
        default=False,
        help="briefly lift a foot that reports contact during its planned swing",
    )
    parser.add_argument(
        "--early-contact-reflex-delay-s", type=float, default=0.0,
        help="persistent planned-swing contact required before the lift reflex",
    )
    parser.add_argument("--late-touchdown-descent", type=float,
                        default=LATE_TOUCHDOWN_DESCENT_M,
                        help="extra local-normal descent for a late stance touchdown in metres")
    parser.add_argument(
        "--paper-telescopic-foothold", action=argparse.BooleanOptionalAction,
        default=PAPER_TELESCOPIC_FOOTHOLD,
        help="Eq. 74: static hip-to-foot offset along world vertical, expressed in trunk coordinates",
    )
    parser.add_argument(
        "--accept-early-contact", action=argparse.BooleanOptionalAction,
        default=False,
        help="treat a measured swing-foot contact as an early local touchdown",
    )
    parser.add_argument("--forward-gain", type=float, default=FORWARD_VELOCITY_GAIN,
                        help="stance-MPC forward-velocity feedback gain")
    parser.add_argument("--yaw-wrench-weight", type=float, default=0.30,
                        help="QP priority for the already-defined heading moment")
    parser.add_argument("--roll-pitch-wrench-weight", type=float, default=0.20,
                        help="QP priority shared by roll and pitch moments")
    parser.add_argument("--mpc-iterations", type=int, default=80,
                        help="projected-gradient iterations after the QP warm start")
    parser.add_argument("--qp-solver", choices=("projected_gradient", "osqp"),
                        default="projected_gradient", help="stance-force QP solver")
    parser.add_argument("--lateral-position-gain", type=float, default=0.0,
                        help="local lateral-position recovery gain in the stance MPC")
    parser.add_argument("--gait-profile", choices=tuple(GAIT_TIMINGS_S),
                        default=GAIT_PROFILE,
                        help="Homework-4 gait timing profile")
    parser.add_argument(
        "--speed-profile", choices=tuple(SPEED_PROFILES),
        default="osqp_stance_fast",
        help="control parameters for a selected experiment",
    )
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=RECORD_VIDEO,
                        help="save the MuJoCo camera view as an MP4 in results")
    parser.add_argument(
        "--terrain-adaptation", action=argparse.BooleanOptionalAction,
        default=TERRAIN_ADAPTATION_ENABLED,
        help=("enable local-plane posture, foothold and speed adaptation; "
              "use --no-terrain-adaptation for the flat-controller baseline"),
    )
    parser.add_argument("--headless", action="store_true",
                        help="run the same control loop without viewer or video; requires a finite --end-after")
    # Carichiamo prima il profilo come insieme di valori predefiniti. Gli argomenti espliciti del terminale hanno la precedenza.
    selected, _ = parser.parse_known_args(argv)
    parser.set_defaults(**SPEED_PROFILES[selected.speed_profile])
    args = parser.parse_args(argv)
    if args.headless:
        if args.end_after <= 0.0:
            parser.error("--headless requires --end-after greater than zero")
        args.record = False
    controller_mode = "adaptive" if args.terrain_adaptation else "baseline"
    run_label = f"{controller_mode}_{args.speed_profile}"
    terrain_scenario = args.terrain
    maximum_angle = 43.0 if terrain_scenario in ("climb_transition", "paper_ramp") else 25.0
    if not 0.0 <= args.slope_deg <= maximum_angle:
        parser.error(f"--slope-deg must be between 0 and {maximum_angle:.0f} degrees")
    if args.stop_after < 0.0:
        parser.error("--stop-after cannot be negative")
    if args.end_after < 0.0:
        parser.error("--end-after cannot be negative")
    if not 0.0 < args.slope_speed <= args.speed <= 0.80:
        parser.error("speed values must satisfy 0 < --slope-speed <= --speed <= 0.80")
    if not 1.0 <= args.speed_slope_limit_deg <= 43.0:
        parser.error("--speed-slope-limit-deg must be between 1 and 43")
    if not 0.0 <= args.speed_reference_slew_m_s2 <= 1.0:
        parser.error("--speed-reference-slew-m-s2 must be between 0 and 1 m/s^2")
    if not 0.3 <= args.foothold_gain <= 1.5:
        parser.error("--foothold-gain must be between 0.3 and 1.5")
    if not 10.0 <= args.swing_kp <= 600.0:
        parser.error("--swing-kp must be between 10 and 600 N/m")
    if not 0.0 <= args.swing_kd <= 30.0:
        parser.error("--swing-kd must be between 0 and 30 N s/m")
    if not 1.0 <= args.swing_joint_kp <= 100.0:
        parser.error("--swing-joint-kp must be between 1 and 100 Nm/rad")
    if not 0.0 <= args.stance_damping_compensation <= 1.0:
        parser.error("--stance-damping-compensation must be between 0 and 1")
    if not 0.0 <= args.slope_stance_posture_kp <= 18.0:
        parser.error("--slope-stance-posture-kp must be between 0 and 18")
    if not 0.0 <= args.flat_stance_posture_kp <= 18.0:
        parser.error("--flat-stance-posture-kp must be between 0 and 18")
    if not 0.04 <= args.swing_clearance <= 0.15:
        parser.error("--swing-clearance must be between 0.04 and 0.15 m")
    if not 0.0 <= args.early_lift_clearance_fraction <= 1.0:
        parser.error("--early-lift-clearance-fraction must be between 0 and 1")
    if not 0.0 <= args.late_descent_clearance_fraction <= 1.0:
        parser.error("--late-descent-clearance-fraction must be between 0 and 1")
    if not 0.0 <= args.early_contact_confirmation_s <= 0.10:
        parser.error("--early-contact-confirmation-s must be between 0 and 0.10 s")
    if not 0.0 <= args.early_contact_reflex_delay_s <= 0.10:
        parser.error("--early-contact-reflex-delay-s must be between 0 and 0.10 s")
    if not 0.0 <= args.late_touchdown_descent <= 0.03:
        parser.error("--late-touchdown-descent must be between 0 and 0.03 m")
    if not 4.0 <= args.forward_gain <= 30.0:
        parser.error("--forward-gain must be between 4 and 30")
    if not 0.05 <= args.yaw_wrench_weight <= 3.0:
        parser.error("--yaw-wrench-weight must be between 0.05 and 3.0")
    if not 0.05 <= args.roll_pitch_wrench_weight <= 5.0:
        parser.error("--roll-pitch-wrench-weight must be between 0.05 and 5.0")
    if not 1 <= args.mpc_iterations <= 5000:
        parser.error("--mpc-iterations must be between 1 and 5000")
    if not 0.0 <= args.lateral_position_gain <= 20.0:
        parser.error("--lateral-position-gain must be between 0 and 20")
    course_angles_deg = None
    if terrain_scenario in ("transition", "smooth_transition", "climb_transition", "paper_ramp", "random_course"):
        scene = (
            CLIMB_TRANSITION_SCENE if terrain_scenario in ("climb_transition", "paper_ramp", "random_course") else SMOOTH_TRANSITION_10_DEG_SCENE
            if terrain_scenario == "smooth_transition"
            else TRANSITION_10_DEG_SCENE
        )
        model, data = load_a1_torque_model(scene)
        if terrain_scenario == "smooth_transition":
            configure_smooth_transition(model, data, args.slope_deg)
        elif terrain_scenario == "climb_transition":
            configure_climb_transition(model, data, args.slope_deg)
        elif terrain_scenario == "paper_ramp":
            configure_paper_ramp(model, data, args.slope_deg)
        elif terrain_scenario == "random_course":
            if args.seed is None:
                args.seed = secrets.randbits(32)
            # Gli angoli generati servono a costruire e descrivere la scena.
            # Nel ciclo di controllo la pendenza viene invece stimata dai piedi.
            course_angles_deg = configure_random_slope_course(model, data, seed=args.seed)
        data.qpos[0] = 0.80
    elif terrain_scenario == "lateral":
        model, data = load_a1_torque_model(LATERAL_SLOPE_10_DEG_SCENE)
        slope_half_angle = np.deg2rad(5.0)
        data.qpos[3:7] = [np.cos(slope_half_angle), np.sin(slope_half_angle), 0.0, 0.0]
    else:
        model, data = load_a1_torque_model(SLOPE_10_DEG_SCENE)
        slope_half_angle = np.deg2rad(args.slope_deg / 2.0)
        slope_rotation = [np.cos(slope_half_angle), 0.0, -np.sin(slope_half_angle), 0.0]
        # Simulator setup only; the controller receives no terrain angle.
        model.geom_quat[model.geom("sloped_floor").id] = slope_rotation
        data.qpos[3:7] = slope_rotation
    mujoco.mj_forward(model, data)

    controller = StanceMPC(
        robot_mass_kg=float(model.body_mass.sum()),
        reference_height_m=0.25,
        desired_forward_velocity_m_s=args.speed,
        forward_velocity_gain=args.forward_gain,
        adaptive_height=PAPER_ADAPTIVE_HEIGHT,
        solver_backend=args.qp_solver,
    )
    controller.wrench_weight[3, 3] = args.roll_pitch_wrench_weight
    controller.wrench_weight[4, 4] = args.roll_pitch_wrench_weight
    controller.wrench_weight[5, 5] = args.yaw_wrench_weight
    controller.iterations = args.mpc_iterations
    controller.lateral_position_gain = args.lateral_position_gain
    stance_time_s, swing_time_s = GAIT_TIMINGS_S[args.gait_profile]
    gait = HomeworkTrot(
        stance_time_s=stance_time_s,
        swing_time_s=swing_time_s,
        desired_forward_velocity_m_s=args.speed,
        touchdown_blend_time_s=0.005,
        foothold_velocity_gain=args.foothold_gain,
        swing_clearance_m=args.swing_clearance,
        early_lift_clearance_fraction=args.early_lift_clearance_fraction,
        late_descent_clearance_fraction=args.late_descent_clearance_fraction,
        early_contact_confirmation_s=args.early_contact_confirmation_s,
        paper_foothold=args.paper_telescopic_foothold,
    )
    stop = TimedTrotStop(args.speed, args.stop_after or None)
    estimator = FootPlaneEstimator(normal_filter_gain=0.15)
    next_mpc_update_s = SETTLE_TIME_S
    held_stance_forces = np.zeros((4, 3))
    held_desired_wrench = np.zeros(6)
    held_achieved_wrench = np.zeros(6)
    held_qp_diagnostics = np.array([0.0, np.nan, np.nan, np.nan, 0.0])
    swing_contact_start_s = np.full(4, np.nan)
    estimate = None
    filtered_speed_reference_m_s = args.speed
    previous_speed_reference_time_s = None
    visual_log = []
    next_log_time = SETTLE_TIME_S
    fall_start_s = None
    failure_reason = None
    commanded_stance_mask = np.zeros(4, dtype=bool)
    video_process = None
    video_renderer = None
    video_camera = None
    next_video_frame_s = 0.0
    video_path = None
    if args.record:
        result_directory = Path(__file__).resolve().parent / "results"
        result_directory.mkdir(parents=True, exist_ok=True)
        video_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        video_path = result_directory / (
            f"mujoco_video_{terrain_scenario}_{args.slope_deg:.2f}deg_"
            f"{run_label}_{video_timestamp}.mp4"
        )
        video_renderer = mujoco.Renderer(
            model, height=VIDEO_HEIGHT_PX, width=VIDEO_WIDTH_PX,
        )
        # A body-following oblique camera makes the diagonal trot and trunk
        # posture readable in the saved video; the live MuJoCo window remains
        # fully user-controlled.
        video_camera = mujoco.MjvCamera()
        video_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        video_camera.azimuth = 135.0
        video_camera.elevation = -18.0
        video_camera.distance = 2.2
        video_camera.lookat[:] = data.qpos[:3]
        video_process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{VIDEO_WIDTH_PX}x{VIDEO_HEIGHT_PX}",
                "-framerate", str(VIDEO_FPS), "-i", "-",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(video_path),
            ],
            stdin=subprocess.PIPE,
        )

    print(f"Adaptive H4 trot on hidden {terrain_scenario} terrain.")
    if course_angles_deg is not None:
        print(f"Simulator-only random course seed: {args.seed}")
        print("Simulator-only segment angles [deg]: " + ", ".join(
            f"{angle:.1f}" for angle in course_angles_deg
        ))
    print(f"Level-ground forward-speed command: {args.speed:.2f} m/s")
    print(f"Speed profile: {args.speed_profile}")
    print(
        "Terrain-adaptive speed: "
        f"{args.slope_speed:.2f}--{args.speed:.2f} m/s "
        f"over 0--{args.speed_slope_limit_deg:.0f} deg "
        f"(downhill floor {DOWNHILL_MINIMUM_FORWARD_VELOCITY_M_S:.2f} m/s)"
    )
    # Se configurato, il limite di variazione rende graduale il cambio del comando tra due aggiornamenti.
    if args.speed_reference_slew_m_s2 > 0.0:
        print("Speed-reference slew limit: "
              f"{args.speed_reference_slew_m_s2:.2f} m/s^2")
    print(f"Forward-velocity feedback gain: {args.forward_gain:.1f}")
    print("Roll/pitch QP weight: "
          f"{args.roll_pitch_wrench_weight:.2f} | yaw: {args.yaw_wrench_weight:.2f}")
    print(f"QP solver: {args.qp_solver}")
    if args.qp_solver == "projected_gradient":
        print(f"QP projected-gradient iterations: {args.mpc_iterations}")
    print(f"Lateral-position recovery gain: {args.lateral_position_gain:.1f}")
    print(f"Foothold velocity gain: {args.foothold_gain:.2f}")
    print(f"Swing Cartesian tracking gains: Kp={args.swing_kp:.1f} N/m, "
          f"Kd={args.swing_kd:.1f} N s/m")
    print(f"Swing IK joint-position gain: {args.swing_joint_kp:.1f} Nm/rad")
    print(f"Stance viscous-damping compensation: {args.stance_damping_compensation:.2f}")
    print("Swing trajectory velocity feed-forward: enabled")
    print(f"Slope trunk-posture gain: {args.slope_stance_posture_kp:.1f}")
    print(f"Level-ground stance posture gain: {args.flat_stance_posture_kp:.1f}")
    print(f"Swing-foot clearance: {args.swing_clearance:.3f} m")
    print("Early-lift clearance fraction: "
          f"{args.early_lift_clearance_fraction:.2f}")
    print("Late-descent clearance fraction: "
          f"{args.late_descent_clearance_fraction:.2f}")
    print("Early-contact confirmation: "
          f"{args.early_contact_confirmation_s:.3f} s")
    print(f"Early-contact swing reflex: {args.early_contact_reflex}")
    print(f"Late-touchdown recovery descent: {args.late_touchdown_descent:.3f} m")
    print(f"Early-contact accepted as support: {args.accept_early_contact}")
    print(
        f"Gait profile: {args.gait_profile} "
        f"(stance {stance_time_s:.2f} s, swing {swing_time_s:.2f} s)"
    )
    print("The controller receives only robot state, contacts and foot positions.")
    print(f"Controller mode: {controller_mode}")
    print(f"Terrain adaptation enabled: {args.terrain_adaptation}")
    print(f"Paper-style adaptive height (Eq. 69): {PAPER_ADAPTIVE_HEIGHT}")
    print(f"Paper-style telescopic foothold (Eq. 73--74): {args.paper_telescopic_foothold}")
    if args.stop_after:
        print(f"After {args.stop_after:.0f} s the robot slows down and holds four-foot stance.")
    else:
        print("The robot keeps walking until the window is closed.")
    if args.headless:
        print("Headless simulation: the same controller runs without viewer or video.")
    else:
        print("The window stays open: close it when you are done.")
    if video_path is not None:
        print(f"Recording MP4 at {VIDEO_FPS} fps: {video_path}")
    # Anche in modalità headless si esegue lo stesso ciclo fisico; cambia solo la presenza della finestra interattiva.
    viewer_context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, data)
    with viewer_context as viewer:
        while args.headless or viewer.is_running():
            step_start = time.perf_counter()
            state = read_robot_state(model, data)
            if args.end_after and state.time_s - SETTLE_TIME_S >= args.end_after:
                print(f"Trial ended after {args.end_after:.1f} simulated seconds.")
                break
            # Rileviamo la caduta usando altezza e orientamento del tronco rispetto al piano stimato.
            # Interrompere qui la prova evita di includere nel CSV i campioni successivi alla caduta.
            if estimate is not None:
                normal_height = estimate.height_above_plane(state.base_position_world)
                normal_alignment = np.degrees(np.arccos(np.clip(
                    state.base_rotation_world[:, 2] @ estimate.normal_world, -1.0, 1.0,
                )))
                # Una violazione isolata delle soglie può essere transitoria: il timer sottostante richiede che persista per oltre 0,15 s.
                fallen = normal_height < 0.11 or normal_alignment > 55.0
                if fallen:
                    fall_start_s = state.time_s if fall_start_s is None else fall_start_s
                    if state.time_s - fall_start_s > 0.15:
                        failure_reason = (
                            f"fall detected at t={state.time_s - SETTLE_TIME_S:.2f} s "
                            f"(height={normal_height:.3f} m, alignment={normal_alignment:.1f} deg)"
                        )
                        print(failure_reason)
                        break
                else:
                    fall_start_s = None
            # Durante l’assestamento o in assenza di contatti si mantiene la posa articolare; il QP richiede almeno un appoggio.
            if state.time_s < SETTLE_TIME_S or not state.foot_contact.any():
                torque = joint_pd_torque(state)
                commanded_stance_mask[:] = False
            else:
                estimate = estimator.update(state)
                estimated_slope_deg = np.degrees(np.arctan2(
                    abs(estimate.normal_world[0]), estimate.normal_world[2],
                ))
                # Anche nel baseline stimiamo il piano per registrare le stesse metriche.
                # Solo il profilo adattivo passa questa stima al controllo di locomozione.
                adaptation_terrain = estimate if args.terrain_adaptation else None
                target_speed_reference_m_s = speed_reference_from_terrain(
                    adaptation_terrain,
                    args.speed,
                    args.slope_speed,
                    args.speed_slope_limit_deg,
                    DOWNHILL_MINIMUM_FORWARD_VELOCITY_M_S,
                )
                if previous_speed_reference_time_s is None:
                    previous_speed_reference_time_s = state.time_s
                elapsed_speed_reference_s = state.time_s - previous_speed_reference_time_s
                previous_speed_reference_time_s = state.time_s
                # Se configurato, il limite di variazione rende graduale il cambio del comando tra due aggiornamenti.
                if args.speed_reference_slew_m_s2 > 0.0:
                    maximum_change = args.speed_reference_slew_m_s2 * elapsed_speed_reference_s
                    filtered_speed_reference_m_s += np.clip(
                        target_speed_reference_m_s - filtered_speed_reference_m_s,
                        -maximum_change,
                        maximum_change,
                    )
                else:
                    filtered_speed_reference_m_s = target_speed_reference_m_s
                stop.cruise_speed_m_s = filtered_speed_reference_m_s
                command = stop.command(
                    gait, controller, state, state.time_s - SETTLE_TIME_S,
                    terrain=adaptation_terrain,
                )
                # Se il tempo di swing è finito ma manca il contatto, manteniamo il bersaglio di atterraggio.
                late_touchdown_mask = command.stance_mask & ~state.foot_contact
                early_contact_mask = command.swing_mask & state.foot_contact
                effective_stance_mask = command.stance_mask.copy()
                if args.accept_early_contact:
                    effective_stance_mask |= early_contact_mask
                # Quando il contatto anticipato viene accettato come appoggio, il comando di sollevamento deve cessare.
                foot_tracking_mask = (
                    command.swing_mask & ~(args.accept_early_contact & early_contact_mask)
                ) | late_touchdown_mask
                effective_stance_force_scale = command.stance_force_scale.copy()
                if args.accept_early_contact:
                    effective_stance_force_scale[early_contact_mask] = 1.0
                commanded_stance_mask = effective_stance_mask.copy()
                foot_target_world = command.target_foot_position_world.copy()
                foot_target_velocity_world = command.target_foot_velocity_world.copy()
                if args.late_touchdown_descent > 0.0:
                    # Abbassiamo solo il piede che ha mancato il contatto, lungo la normale stimata.
                    foot_target_world[late_touchdown_mask] -= (
                        args.late_touchdown_descent * estimate.normal_world
                    )
                    foot_target_velocity_world[late_touchdown_mask] = 0.0
                if args.early_contact_reflex:
                    early_contact_mask = command.swing_mask & state.foot_contact
                    swing_contact_start_s[~early_contact_mask] = np.nan
                    new_swing_contact = (
                        early_contact_mask & np.isnan(swing_contact_start_s)
                    )
                    swing_contact_start_s[new_swing_contact] = state.time_s
                    early_contact_mask &= (
                        state.time_s - swing_contact_start_s
                        >= args.early_contact_reflex_delay_s
                    )
                    # Se il piede in swing tocca ancora terra, il riflesso lo solleva lungo la normale locale.
                    foot_target_world[early_contact_mask] += (
                        EARLY_CONTACT_REFLEX_LIFT_M * estimate.normal_world
                    )
                    foot_target_velocity_world[early_contact_mask] += (
                        EARLY_CONTACT_REFLEX_VELOCITY_M_S * estimate.normal_world
                    )
                # Il QP aggiorna le forze ogni 20 ms. Nei passi intermedi si usano
                # le ultime forze calcolate, trasformandole con il Jacobiano corrente.
                if state.time_s >= next_mpc_update_s:
                    support_mask = effective_stance_mask & state.foot_contact
                    # Se nessun appoggio previsto coincide con un contatto reale,
                    # consideriamo tutti i piedi che il simulatore rileva a terra.
                    if not support_mask.any():
                        support_mask = state.foot_contact
                    result = controller.solve(
                        state, terrain=adaptation_terrain, stance_mask=support_mask,
                    )
                    held_stance_forces = result.foot_forces_world
                    held_desired_wrench = result.desired_wrench_world
                    held_achieved_wrench = result.achieved_wrench_world
                    held_qp_diagnostics = np.array([
                        result.solver_status_val, result.primal_residual,
                        result.dual_residual, 1000.0 * result.solve_time_s,
                        result.iterations,
                    ])
                    next_mpc_update_s += 0.02

                stance_posture_kp = stance_posture_gain(
                    estimated_slope_deg, args.terrain_adaptation,
                    args.slope_stance_posture_kp, args.flat_stance_posture_kp,
                )
                torque = joint_pd_torque(state, kp=stance_posture_kp, kd=0.6)
                swing_target = swing_joint_targets_from_foot_targets(
                    state, foot_tracking_mask, foot_target_world,
                )
                swing_torque = joint_tracking_torque(
                    state, swing_target, kp=args.swing_joint_kp, kd=0.8,
                )
                # Per le gambe che inseguono un bersaglio sostituiamo il comando
                # posturale con quello dell'IK. Sotto si aggiungono le coppie
                # dovute alle forze di stance e al PD cartesiano di swing.
                torque.reshape(4, 3)[foot_tracking_mask] = (
                    swing_torque.reshape(4, 3)[foot_tracking_mask]
                )
                torque += stance_forces_to_joint_torque(
                    model,
                    data,
                    held_stance_forces * effective_stance_force_scale[:, None],
                    viscous_compensation_gain=args.stance_damping_compensation,
                )
                torque += swing_foot_position_torque(
                    model,
                    data,
                    state,
                    foot_tracking_mask,
                    foot_target_world,
                    foot_target_velocity_world,
                    kp=args.swing_kp,
                    kd=args.swing_kd,
                )
            if estimate is not None and state.time_s >= next_log_time:
                normal = estimate.normal_world
                slope = np.degrees(np.arctan2(-normal[0], normal[2]))
                pitch = np.degrees(np.arctan2(
                    -state.base_rotation_world[2, 0],
                    np.hypot(state.base_rotation_world[0, 0], state.base_rotation_world[1, 0]),
                ))
                alignment = np.degrees(np.arccos(np.clip(
                    state.base_rotation_world[:, 2] @ normal, -1.0, 1.0,
                )))
                yaw = np.degrees(np.arctan2(
                    state.base_rotation_world[1, 0], state.base_rotation_world[0, 0],
                ))
                # Nel CSV il tempo parte dopo l'assestamento. La velocità in avanti
                # è proiettata sulla tangente locale, così è confrontabile con il riferimento.
                visual_log.append([
                    state.time_s - SETTLE_TIME_S, pitch,
                    state.base_linear_velocity_world @ estimate.tangent_forward_world,
                    estimate.height_above_plane(state.base_position_world), slope,
                    alignment, int(state.foot_contact.sum()),
                    state.base_position_world[0], state.base_position_world[1], yaw,
                    stop.cruise_speed_m_s,
                    int(state.foot_contact @ np.array([1, 2, 4, 8])),
                    int(commanded_stance_mask @ np.array([1, 2, 4, 8])),
                    int(command.early_touchdown_mask @ np.array([1, 2, 4, 8])),
                    *[estimate.height_above_plane(foot)
                      for foot in state.foot_position_world],
                    *[estimate.height_above_plane(foot)
                      for foot in foot_target_world],
                    *held_desired_wrench,
                    *held_achieved_wrench,
                    *held_qp_diagnostics,
                    float(args.qp_solver == "osqp"),
                    args.roll_pitch_wrench_weight, args.yaw_wrench_weight,
                    float(np.max(np.abs(torque))),
                    int(np.sum(np.abs(torque) > 33.5)),
                    args.swing_kp, args.swing_kd,
                    args.swing_joint_kp,
                    args.stance_damping_compensation,
                    float(args.paper_telescopic_foothold),
                    args.flat_stance_posture_kp,
                    args.slope_stance_posture_kp,
                    args.forward_gain,
                ])
                next_log_time = state.time_s + 0.02
            # Applichiamo il limite alle coppie complessive prima di avanzare la dinamica di un passo.
            data.ctrl[:] = np.clip(torque, -33.5, 33.5)
            mujoco.mj_step(model, data)
            if video_process is not None and data.time >= next_video_frame_s:
                video_camera.lookat[:] = data.qpos[:3]
                video_camera.lookat[2] -= 0.08
                video_renderer.update_scene(data, camera=video_camera)
                video_process.stdin.write(video_renderer.render().tobytes())
                next_video_frame_s += 1.0 / VIDEO_FPS
            if viewer is not None:
                viewer.sync()
            remaining = model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0.0 and not args.headless:
                time.sleep(remaining)
    if video_process is not None:
        video_process.stdin.close()
        video_process.wait()
        video_renderer.close()
        print(f"Video MP4 salvato in: {video_path}")
    # Una riga del CSV corrisponde a un campione registrato. Il timestamp nel nome distingue prove ripetute con gli stessi parametri.
    if visual_log:
        log_dir = Path(__file__).resolve().parent / "results"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        angle_label = f"_{args.slope_deg:.2f}deg" if terrain_scenario in ("constant", "smooth_transition", "paper_ramp") else ""
        log_path = log_dir / (
            f"mujoco_visual_{terrain_scenario}{angle_label}_{run_label}_{timestamp}.csv"
        )
        np.savetxt(log_path, np.asarray(visual_log), delimiter=",", comments="", header=(
            "time_s,pitch_deg,tangent_velocity_m_s,normal_height_m,estimated_slope_deg,"
            "normal_alignment_error_deg,contact_count,base_x_m,base_y_m,yaw_deg,"
            "speed_reference_m_s,foot_contact_mask,commanded_stance_mask,"
            "early_touchdown_mask,"
            "actual_foot_height_fr_m,actual_foot_height_fl_m,"
            "actual_foot_height_rr_m,actual_foot_height_rl_m,"
            "target_foot_height_fr_m,target_foot_height_fl_m,"
            "target_foot_height_rr_m,target_foot_height_rl_m,"
            "desired_force_x_n,desired_force_y_n,desired_force_z_n,"
            "desired_moment_x_nm,desired_moment_y_nm,desired_moment_z_nm,"
            "achieved_force_x_n,achieved_force_y_n,achieved_force_z_n,"
            "achieved_moment_x_nm,achieved_moment_y_nm,achieved_moment_z_nm,"
            "qp_status_val,qp_primal_residual,qp_dual_residual,qp_solve_time_ms,"
            "qp_iterations,qp_backend_osqp,qp_roll_pitch_weight,qp_yaw_weight,"
            "maximum_requested_torque_nm,saturated_actuator_count,swing_kp,swing_kd,"
            "swing_joint_kp,stance_damping_compensation,paper_telescopic_foothold,"
            "flat_stance_posture_kp,slope_stance_posture_kp,forward_velocity_gain"
        ))
        print(f"Dati della prova visiva salvati in: {log_path}")
        if failure_reason is not None:
            print("Trial classified as FAILED; the CSV ends at the fall event.")
if __name__ == "__main__":
    argomenti = sys.argv[1:]
    solo_seed = (
        (len(argomenti) == 2 and argomenti[0] == "--seed")
        or (len(argomenti) == 1 and argomenti[0].startswith("--seed="))
    )
    if not argomenti or solo_seed:
        argomenti = DEMO_ARGS + argomenti
    main(argomenti)
