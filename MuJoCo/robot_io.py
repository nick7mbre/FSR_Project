"""MuJoCo interface for the A1 MPC project.

This module is the only place that reads MuJoCo state or configures its
actuators.  The MPC will receive the returned state, never the terrain map.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLAT_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "scene.xml"
SLOPE_10_DEG_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "slope_10deg.xml"
TRANSITION_10_DEG_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "transition_10deg.xml"
SMOOTH_TRANSITION_10_DEG_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "transition_smooth_10deg.xml"
CLIMB_TRANSITION_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "transition_climb.xml"
LATERAL_SLOPE_10_DEG_SCENE = PROJECT_ROOT / "models" / "unitree_a1" / "slope_lateral_10deg.xml"
LEG_NAMES = ("FR", "FL", "RR", "RL")
CALF_BODY_NAMES = tuple(f"{leg}_calf" for leg in LEG_NAMES)
FOOT_OFFSET_IN_CALF = np.array([0.0, 0.0, -0.2])
TORQUE_LIMIT_NM = 33.5
HIP_BODY_LATERAL_OFFSET_M = 0.047
HIP_JOINT_LATERAL_OFFSET_M = 0.08505
HIP_LONGITUDINAL_OFFSET_M = 0.183
UPPER_LEG_LENGTH_M = 0.2
LOWER_LEG_LENGTH_M = 0.2


@dataclass(frozen=True)
class RobotState:
    """Proprioceptive state exposed to the estimator and MPC."""

    time_s: float
    base_position_world: np.ndarray
    base_linear_velocity_world: np.ndarray
    base_rotation_world: np.ndarray
    base_angular_velocity_world: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    foot_position_world: np.ndarray
    foot_contact: np.ndarray


def load_a1_torque_model(
    scene_path: Path = FLAT_SCENE,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load A1 and convert its 12 original position drives to torque motors.

    The XML model is left untouched.  Reconfiguring the actuator model at
    runtime changes ``data.ctrl`` from joint-angle targets to joint torques.
    """
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    # Il modello A1 nasce con comandi di posizione. Guadagno unitario e bias nullo
    # permettono di scrivere direttamente una coppia in N·m per ciascun giunto.
    model.actuator_gaintype[:] = int(mujoco.mjtGain.mjGAIN_FIXED)
    model.actuator_biastype[:] = int(mujoco.mjtBias.mjBIAS_NONE)
    model.actuator_gainprm[:, :] = 0.0
    model.actuator_gainprm[:, 0] = 1.0
    model.actuator_ctrlrange[:, 0] = -TORQUE_LIMIT_NM
    model.actuator_ctrlrange[:, 1] = TORQUE_LIMIT_NM
    model.actuator_ctrllimited[:] = 1

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def configure_smooth_transition(model, data, angle_deg: float) -> None:
    """Set simulator geometry only; no terrain parameters reach the controller."""
    if not 0.0 <= angle_deg <= 20.0:
        raise ValueError("Transition slope must be between 0 and 20 degrees.")
    height = 0.0
    for name, start_x, width, fraction in (
        ("ramp_3deg", 1.0, 0.6, 0.3),
        ("ramp_6deg", 1.6, 0.6, 0.6),
        ("ramp_10deg", 2.2, 0.8, 1.0),
    ):
        angle = np.deg2rad(angle_deg * fraction)
        geom_id = model.geom(name).id
        thickness = model.geom_size[geom_id, 2]
        rise = width * np.tan(angle)
        model.geom_size[geom_id, 0] = width / (2 * np.cos(angle))
        model.geom_pos[geom_id] = [
            start_x + width / 2 + thickness * np.sin(angle),
            0.0,
            height + rise / 2 - thickness * np.cos(angle),
        ]
        model.geom_quat[geom_id] = [np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0]
        height += rise
    end_id = model.geom("flat_end").id
    model.geom_pos[end_id, 2] = height - model.geom_size[end_id, 2]
    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)


def configure_climb_transition(model, data, angle_deg: float) -> None:
    """Create flat -> curved entry -> constant-slope terrain in the simulator.

    This is a height field generated before the robot is stepped.  It is never
    exposed through ``RobotState`` or passed to the estimator/controller.
    """
    if not 0.0 <= angle_deg <= 43.0:
        raise ValueError("Climb slope must be between 0 and 43 degrees.")
    hfield_id = model.hfield("climb_surface").id
    rows = int(model.hfield_nrow[hfield_id])
    cols = int(model.hfield_ncol[hfield_id])
    radius_x, _, elevation_z, _ = model.hfield_size[hfield_id]
    terrain_x_center = model.geom_pos[model.geom("climb_terrain").id, 0]
    world_x = np.linspace(terrain_x_center - radius_x, terrain_x_center + radius_x, cols)
    ramp_start_x = 1.0
    ramp_end_x = 3.0
    slope = np.deg2rad(angle_deg)
    profile = np.zeros(cols)
    transition = (world_x > ramp_start_x) & (world_x < ramp_end_x)
    transition_x = world_x[transition] - ramp_start_x
    # Integrate a cosine-ramped local slope so the entry tangent is flat and
    # becomes the requested constant slope at x = ramp_end_x.
    samples = 400
    integration_x = np.linspace(0.0, 2.0, samples)
    local_angle = slope * 0.5 * (1.0 - np.cos(np.pi * integration_x / 2.0))
    entry_height = np.trapezoid(np.tan(local_angle), integration_x)
    for point, x in zip(np.flatnonzero(transition), transition_x):
        local_grid = np.linspace(0.0, x, max(2, int(samples * x / 2.0)))
        local_profile = slope * 0.5 * (1.0 - np.cos(np.pi * local_grid / 2.0))
        profile[point] = np.trapezoid(np.tan(local_profile), local_grid)
    plateau = world_x >= ramp_end_x
    profile[plateau] = entry_height + (world_x[plateau] - ramp_end_x) * np.tan(slope)
    if profile.max() > elevation_z:
        raise ValueError("Height-field elevation range is too small for this slope.")
    normalized = profile / elevation_z
    address = int(model.hfield_adr[hfield_id])
    model.hfield_data[address:address + rows * cols] = np.tile(normalized, rows)
    mujoco.mj_forward(model, data)


def configure_paper_ramp(model, data, angle_deg: float) -> None:
    """Create the finite curved ramp used for the visual project trials.

    The height field contains flat ground, a curved entry, a constant-grade
    section, a curved exit, and an elevated flat final platform.  As with the
    other terrain builders, this function runs only during simulator setup:
    neither the angle nor the height-field profile is exposed to the control
    stack.
    """
    if not 0.0 <= angle_deg <= 43.0:
        raise ValueError("Paper-ramp slope must be between 0 and 43 degrees.")
    hfield_id = model.hfield("climb_surface").id
    rows = int(model.hfield_nrow[hfield_id])
    cols = int(model.hfield_ncol[hfield_id])
    radius_x, _, elevation_z, _ = model.hfield_size[hfield_id]
    terrain_x_center = model.geom_pos[model.geom("climb_terrain").id, 0]
    world_x = np.linspace(terrain_x_center - radius_x, terrain_x_center + radius_x, cols)

    entry_start_x, entry_end_x = 1.0, 3.0
    slope_end_x, exit_end_x = 6.5, 8.5
    slope = np.deg2rad(angle_deg)
    local_angle = np.zeros_like(world_x)
    entry = (world_x >= entry_start_x) & (world_x < entry_end_x)
    # La fase va da 0 a 1 lungo il raccordo. L’interpolazione agisce sull’angolo locale della rampa.
    entry_phase = (world_x[entry] - entry_start_x) / (entry_end_x - entry_start_x)
    entry_blend = entry_phase * entry_phase * (3.0 - 2.0 * entry_phase)
    local_angle[entry] = slope * entry_blend
    plateau = (world_x >= entry_end_x) & (world_x < slope_end_x)
    local_angle[plateau] = slope
    exit_mask = (world_x >= slope_end_x) & (world_x < exit_end_x)
    exit_phase = (world_x[exit_mask] - slope_end_x) / (exit_end_x - slope_end_x)
    exit_blend = exit_phase * exit_phase * (3.0 - 2.0 * exit_phase)
    local_angle[exit_mask] = slope * (1.0 - exit_blend)

    dx = np.diff(world_x, prepend=world_x[0])
    # La pendenza è dz/dx = tan(angolo). Sommando i dislivelli si ottiene la quota da assegnare alla griglia.
    profile = np.cumsum(np.tan(local_angle) * dx)
    if profile.max() > elevation_z:
        raise ValueError("Height-field elevation range is too small for this ramp.")
    address = int(model.hfield_adr[hfield_id])
    model.hfield_data[address:address + rows * cols] = np.tile(profile / elevation_z, rows)
    mujoco.mj_forward(model, data)


def configure_random_slope_course(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    seed: int = 42,
    number_of_segments: int = 8,
    minimum_angle_deg: float = 3.0,
    maximum_angle_deg: float = 10.0,
) -> np.ndarray:
    """Create a seeded, smooth mixed-slope course for validation.

    The random angle sequence is known only while constructing the MuJoCo
    height field.  The returned values are for experiment reporting; they are
    never placed in ``RobotState`` and never passed to the controller.
    """
    if not 1 <= number_of_segments <= 9:
        raise ValueError("number_of_segments must be between 1 and 9.")
    if not 0.0 <= minimum_angle_deg <= maximum_angle_deg <= 30.0:
        raise ValueError("Course angles must satisfy 0 <= min <= max <= 30 deg.")

    hfield_id = model.hfield("climb_surface").id
    rows = int(model.hfield_nrow[hfield_id])
    cols = int(model.hfield_ncol[hfield_id])
    radius_x, _, elevation_z, _ = model.hfield_size[hfield_id]
    terrain_x_center = model.geom_pos[model.geom("climb_terrain").id, 0]
    world_x = np.linspace(terrain_x_center - radius_x, terrain_x_center + radius_x, cols)
    # Dopo il piano iniziale, ogni tratto misura 4,5 m. Un raccordo a coseno rialzato introduce la nuova pendenza.
    lead_in_m = 1.0
    segment_length_m = 4.5
    transition_length_m = 1.50
    rng = np.random.default_rng(seed)
    angles_deg = np.zeros(number_of_segments)
    height_reserve_m = 0.0
    for segment_index in range(number_of_segments):
        # Le prime salite creano un margine di quota. Prima della prima discesa inseriamo un tratto piano
        # per separare le transizioni e dare tempo alla stima di stabilizzarsi.
        mode = 1 if segment_index == 0 else rng.choice((0, 1, -1), p=(0.25, 0.45, 0.30))
        angle = mode * rng.uniform(minimum_angle_deg, maximum_angle_deg)
        if angle < 0.0 and not np.any(angles_deg[:segment_index] == 0.0):
            angle = 0.0
        # Downhill walking is the difficult case identified in the reference
        # paper.  The validation course therefore starts with recoverable
        # descents, rather than treating an abrupt +/- 10 degree reversal as
        # a meaningful first demonstration of the controller.
        if angle < 0.0:
            angle = max(angle, -min(4.0, maximum_angle_deg))
        projected_height = height_reserve_m + segment_length_m * np.tan(np.deg2rad(angle))
        if projected_height < 0.10:
            angle = 0.0
            projected_height = height_reserve_m
        angles_deg[segment_index] = angle
        height_reserve_m = projected_height

    # Se manca un tratto piano, lo inseriamo in una posizione scelta dallo stesso generatore pseudocasuale.
    if number_of_segments > 1 and not np.any(angles_deg == 0.0):
        angles_deg[rng.integers(1, number_of_segments)] = 0.0

    local_angle = np.zeros_like(world_x)
    previous_angle = 0.0
    # Il seed determina le pendenze della scena. Nel raccordo iniziale di ogni
    # tratto si passa dall'angolo precedente al nuovo prima di calcolare le quote.
    for segment_index, next_angle in enumerate(np.deg2rad(angles_deg)):
        start_x = lead_in_m + segment_index * segment_length_m
        end_x = start_x + segment_length_m
        inside = (world_x >= start_x) & (world_x < end_x)
        phase = np.clip((world_x[inside] - start_x) / transition_length_m, 0.0, 1.0)
        phase = phase * phase * (3.0 - 2.0 * phase)
        local_angle[inside] = previous_angle + (next_angle - previous_angle) * phase
        previous_angle = next_angle

    # Return smoothly to level terrain after the final segment.
    course_end_x = lead_in_m + number_of_segments * segment_length_m
    exit_mask = (world_x >= course_end_x) & (world_x < course_end_x + transition_length_m)
    exit_phase = np.clip((world_x[exit_mask] - course_end_x) / transition_length_m, 0.0, 1.0)
    exit_phase = exit_phase * exit_phase * (3.0 - 2.0 * exit_phase)
    local_angle[exit_mask] = previous_angle * (1.0 - exit_phase)

    dx = np.diff(world_x, prepend=world_x[0])
    # La pendenza è dz/dx = tan(angolo). Sommando i dislivelli si ottiene la quota da assegnare alla griglia.
    profile = np.cumsum(np.tan(local_angle) * dx)
    if profile.max() > elevation_z:
        raise ValueError("Height-field elevation range is too small for this course.")
    address = int(model.hfield_adr[hfield_id])
    model.hfield_data[address:address + rows * cols] = np.tile(profile / elevation_z, rows)
    mujoco.mj_forward(model, data)
    return angles_deg


def nominal_joint_position() -> np.ndarray:
    """Nominal A1 standing configuration in actuator order."""
    return np.tile(np.array([0.0, 0.9, -1.8]), 4)


# I contatti di MuJoCo identificano le geometrie della scena: qui associamo ogni sfera del piede alla sua zampa.
def _foot_geom_ids(model: mujoco.MjModel) -> tuple[int, int, int, int]:
    sphere_type = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    foot_ids = []
    for body_name in CALF_BODY_NAMES:
        body_id = model.body(body_name).id
        candidates = np.flatnonzero(
            (model.geom_bodyid == body_id) & (model.geom_type == sphere_type)
        )
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one foot geometry for {body_name}.")
        foot_ids.append(int(candidates[0]))
    return tuple(foot_ids)


def read_robot_state(model: mujoco.MjModel, data: mujoco.MjData) -> RobotState:
    """Read body/joint/foot measurements available to the controller."""
    trunk_id = model.body("trunk").id
    # L'offset del piede è espresso nel riferimento della gamba. Lo ruotiamo
    # nel mondo prima di sommarlo alla posizione del segmento.
    foot_positions = []
    for body_name in CALF_BODY_NAMES:
        body_id = model.body(body_name).id
        rotation = data.xmat[body_id].reshape(3, 3)
        foot_positions.append(data.xpos[body_id] + rotation @ FOOT_OFFSET_IN_CALF)

    contacts = np.zeros(4, dtype=bool)
    # MuJoCo fornisce coppie di geometrie in contatto. Cerchiamo il piede
    # in entrambe le posizioni della coppia per ricavare un flag per gamba.
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        for leg_index, foot_id in enumerate(_foot_geom_ids(model)):
            if contact.geom1 == foot_id or contact.geom2 == foot_id:
                contacts[leg_index] = True

    return RobotState(
        time_s=float(data.time),
        base_position_world=data.qpos[:3].copy(),
        base_linear_velocity_world=data.qvel[:3].copy(),
        base_rotation_world=data.xmat[trunk_id].reshape(3, 3).copy(),
        base_angular_velocity_world=data.qvel[3:6].copy(),
        joint_position=data.qpos[7:].copy(),
        joint_velocity=data.qvel[6:].copy(),
        foot_position_world=np.asarray(foot_positions),
        foot_contact=contacts,
    )


def joint_pd_torque(state: RobotState, kp: float = 100.0, kd: float = 2.0) -> np.ndarray:
    """Temporary low-level hold controller; replaced by MPC + swing control."""
    return joint_tracking_torque(state, nominal_joint_position(), kp, kd)


# Il termine proporzionale richiama i giunti verso il bersaglio; quello viscoso ne smorza la velocità.
def joint_tracking_torque(
    state: RobotState,
    target_joint_position: np.ndarray,
    kp: float = 100.0,
    kd: float = 2.0,
) -> np.ndarray:
    """Low-level torque tracking for a supplied 12-joint target."""
    target_joint_position = np.asarray(target_joint_position, dtype=float)
    if target_joint_position.shape != (12,):
        raise ValueError("target_joint_position must have shape (12,).")
    torque = kp * (target_joint_position - state.joint_position) - kd * state.joint_velocity
    return np.clip(torque, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)


def _rotation_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rotation_y(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def a1_foot_position_body(leg_index: int, joint_angles: np.ndarray) -> np.ndarray:
    """A1 forward kinematics in trunk coordinates, used only for swing IK."""
    q1, q2, q3 = joint_angles
    side = -1.0 if leg_index in (0, 2) else 1.0
    front = 1.0 if leg_index in (0, 1) else -1.0
    hip_root = np.array([
        front * HIP_LONGITUDINAL_OFFSET_M,
        side * HIP_BODY_LATERAL_OFFSET_M,
        0.0,
    ])
    leg_plane = np.array([0.0, side * HIP_JOINT_LATERAL_OFFSET_M, 0.0])
    leg_plane += _rotation_y(q2) @ np.array([0.0, 0.0, -UPPER_LEG_LENGTH_M])
    leg_plane += _rotation_y(q2 + q3) @ np.array([0.0, 0.0, -LOWER_LEG_LENGTH_M])
    return hip_root + _rotation_x(q1) @ leg_plane


def a1_inverse_kinematics(
    leg_index: int,
    target_foot_position_body: np.ndarray,
    initial_joint_angles: np.ndarray,
) -> np.ndarray:
    """Damped numerical inverse kinematics for one A1 leg swing target."""
    target = np.asarray(target_foot_position_body, dtype=float)
    joint_angles = np.asarray(initial_joint_angles, dtype=float).copy()
    lower_limits = np.array([-0.80, -1.05, -2.69])
    upper_limits = np.array([0.80, 4.18, -0.92])
    finite_difference = 1e-5
    for _ in range(12):
        position = a1_foot_position_body(leg_index, joint_angles)
        error = target - position
        if np.linalg.norm(error) < 1e-4:
            break
        jacobian = np.zeros((3, 3))
        for column in range(3):
            perturbed = joint_angles.copy()
            perturbed[column] += finite_difference
            jacobian[:, column] = (
                a1_foot_position_body(leg_index, perturbed) - position
            ) / finite_difference
        # La correzione articolare è smorzata per contenere il passo dell'IK
        # anche quando il Jacobiano è vicino a una configurazione singolare.
        joint_angles += 0.55 * np.linalg.solve(
            jacobian.T @ jacobian + 1e-4 * np.eye(3), jacobian.T @ error,
        )
        joint_angles = np.clip(joint_angles, lower_limits, upper_limits)
    return joint_angles


# I bersagli arrivano in coordinate mondo; la cinematica inversa della singola zampa lavora nel riferimento del tronco.
def swing_joint_targets_from_foot_targets(
    state: RobotState,
    swing_mask: np.ndarray,
    target_foot_position_world: np.ndarray,
) -> np.ndarray:
    """Convert planned swing footholds into a full 12-joint target vector."""
    targets = nominal_joint_position()
    for leg_index in np.flatnonzero(swing_mask):
        target_body = state.base_rotation_world.T @ (
            target_foot_position_world[leg_index] - state.base_position_world
        )
        current = state.joint_position[3 * leg_index:3 * (leg_index + 1)]
        targets[3 * leg_index:3 * (leg_index + 1)] = a1_inverse_kinematics(
            leg_index, target_body, current,
        )
    return targets


def stance_forces_to_joint_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_forces_world: np.ndarray,
    viscous_compensation_gain: float = 0.0,
) -> np.ndarray:
    """Map four world-frame ground-reaction forces to 12 joint torques.

    The MPC force is the desired ground reaction *on the robot*. The motor
    must exert the equal-and-opposite action through the foot, hence the
    commanded torque is ``tau_leg = -J_foot^T F_foot``. Optional feed-forward
    adds D*qdot on commanded stance legs to compensate known viscous losses.
    It uses robot parameters and joint velocities, not terrain geometry.
    """
    forces = np.asarray(foot_forces_world, dtype=float)
    if forces.shape != (4, 3):
        raise ValueError("foot_forces_world must have shape (4, 3).")
    if not 0.0 <= viscous_compensation_gain <= 1.0:
        raise ValueError("viscous_compensation_gain must be between 0 and 1.")

    torque = np.zeros(12)
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    for leg_index, body_name in enumerate(CALF_BODY_NAMES):
        body_id = model.body(body_name).id
        rotation = data.xmat[body_id].reshape(3, 3)
        foot_point = data.xpos[body_id] + rotation @ FOOT_OFFSET_IN_CALF
        mujoco.mj_jac(model, data, jacobian_position, jacobian_rotation, foot_point, body_id)

        velocity_columns = slice(6 + 3 * leg_index, 6 + 3 * (leg_index + 1))
        torque[3 * leg_index:3 * (leg_index + 1)] = -(
            jacobian_position[:, velocity_columns].T @ forces[leg_index]
        )
    torque = np.clip(torque, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
    if viscous_compensation_gain > 0.0:
        active_joints = np.repeat(np.linalg.norm(forces, axis=1) > 1e-8, 3)
        torque += (
            viscous_compensation_gain * active_joints
            * model.dof_damping[6:] * data.qvel[6:]
        )
    return np.clip(torque, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)


def swing_foot_position_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state: RobotState,
    swing_mask: np.ndarray,
    target_position_world: np.ndarray,
    target_velocity_world: np.ndarray,
    kp: float = 30.0,
    kd: float = 0.8,
    force_sign: float = 1.0,
) -> np.ndarray:
    """Track Cartesian swing-foot trajectories with a local PD law.

    This uses only measured foot position and velocity.  The desired force is
    converted to the three motors of each swinging leg through its Jacobian.
    """
    swing_mask = np.asarray(swing_mask, dtype=bool)
    target_position_world = np.asarray(target_position_world, dtype=float)
    target_velocity_world = np.asarray(target_velocity_world, dtype=float)
    if swing_mask.shape != (4,):
        raise ValueError("swing_mask must have shape (4,).")
    if target_position_world.shape != (4, 3):
        raise ValueError("target_position_world must have shape (4, 3).")
    if target_velocity_world.shape != (4, 3):
        raise ValueError("target_velocity_world must have shape (4, 3).")

    torque = np.zeros(12)
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    for leg_index, body_name in enumerate(CALF_BODY_NAMES):
        if not swing_mask[leg_index]:
            continue
        body_id = model.body(body_name).id
        rotation = data.xmat[body_id].reshape(3, 3)
        foot_point = data.xpos[body_id] + rotation @ FOOT_OFFSET_IN_CALF
        mujoco.mj_jac(model, data, jacobian_position, jacobian_rotation, foot_point, body_id)
        foot_velocity = jacobian_position @ data.qvel
        desired_force = (
            kp * (target_position_world[leg_index] - foot_point)
            + kd * (target_velocity_world[leg_index] - foot_velocity)
        )
        columns = slice(6 + 3 * leg_index, 6 + 3 * (leg_index + 1))
        # In swing il PD comanda la forza che muove il piede: si usa +JᵀF.
        # In stance il QP restituisce la reazione del terreno sul robot:
        # per esercitare la forza opposta sul terreno si usa −JᵀF.
        leg_jacobian = jacobian_position[:, columns]
        torque[3 * leg_index:3 * (leg_index + 1)] = force_sign * (leg_jacobian.T @ desired_force)
    return np.clip(torque, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
