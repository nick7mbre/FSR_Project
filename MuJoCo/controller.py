"""Map-independent quadruped controller: local terrain, trot and stance QP.

The control laws are retained from the validated osqp_stance_fast implementation.
The stance optimizer is a single-step constrained force QP, not a finite-horizon MPC.
"""

from dataclasses import dataclass
from math import comb
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from robot_io import RobotState


# Stima del piano locale dagli ultimi appoggi misurati

@dataclass(frozen=True)
class TerrainEstimate:
    """Local ground frame reconstructed without querying the MuJoCo terrain."""

    normal_world: np.ndarray
    tangent_forward_world: np.ndarray
    tangent_lateral_world: np.ndarray
    plane_offset: float
    touchdown_positions_world: np.ndarray

    def height_above_plane(self, point_world: np.ndarray) -> float:
        return float(self.normal_world @ point_world - self.plane_offset)


class FootPlaneEstimator:
    """Keeps the most recent touchdown of every leg and fits their plane.

    During swing the last contact point remains in the fit, exactly as in
    Eq. (58)-(61) of the reference paper.  The simulator's terrain geometry
    is never accessed here.
    """

    def __init__(self, normal_filter_gain: float = 1.0) -> None:
        if not 0.0 < normal_filter_gain <= 1.0:
            raise ValueError("normal_filter_gain must be in (0, 1].")
        self.normal_filter_gain = normal_filter_gain
        self._touchdown_positions: np.ndarray | None = None
        self._filtered_normal: np.ndarray | None = None
        self._previous_contact: np.ndarray | None = None

    def update(self, state: RobotState) -> TerrainEstimate:
        if self._touchdown_positions is None:
            self._touchdown_positions = state.foot_position_world.copy()
        if self._previous_contact is None:
            # All'avvio usiamo le quattro posizioni misurate. In seguito si aggiorna
            # solo il piede che riprende contatto: durante lo swing resta memorizzato
            # il suo ultimo appoggio, così anche nel trotto abbiamo quattro punti.
            new_touchdown = state.foot_contact.copy()
        else:
            new_touchdown = state.foot_contact & ~self._previous_contact
        self._touchdown_positions[new_touchdown] = state.foot_position_world[
            new_touchdown
        ]
        self._previous_contact = state.foot_contact.copy()

        points = self._touchdown_positions
        centroid = points.mean(axis=0)
        # L'ultimo vettore destro della SVD è la direzione di minima dispersione:
        # è la normale che minimizza le distanze quadratiche dei piedi dal piano.
        _, _, right_singular_vectors = np.linalg.svd(points - centroid, full_matrices=False)
        normal = right_singular_vectors[-1]
        if normal[2] < 0.0:
            normal = -normal
        normal /= np.linalg.norm(normal)
        if self._filtered_normal is None:
            self._filtered_normal = normal
        else:
            self._filtered_normal = (
                (1.0 - self.normal_filter_gain) * self._filtered_normal
                + self.normal_filter_gain * normal
            )
            self._filtered_normal /= np.linalg.norm(self._filtered_normal)
        normal = self._filtered_normal
        # La normale filtrata fissa l’orientamento; l’offset fa passare il piano per il centro degli appoggi.
        plane_offset = float(normal @ centroid)

        heading = np.array([1.0, 0.0, 0.0])
        # Proiettiamo la direzione di marcia sul piano: velocità e forze useranno gli stessi assi locali.
        tangent_forward = heading - normal * (normal @ heading)
        if np.linalg.norm(tangent_forward) < 1e-6:
            tangent_forward = np.array([0.0, 1.0, 0.0])
        tangent_forward /= np.linalg.norm(tangent_forward)
        tangent_lateral = np.cross(normal, tangent_forward)
        tangent_lateral /= np.linalg.norm(tangent_lateral)
        return TerrainEstimate(
            normal_world=normal,
            tangent_forward_world=tangent_forward,
            tangent_lateral_world=tangent_lateral,
            plane_offset=plane_offset,
            touchdown_positions_world=points.copy(),
        )


# Trotto, traiettoria di swing e velocità sul piano locale

def speed_reference_from_terrain(
    terrain: TerrainEstimate | None,
    flat_speed_m_s: float,
    minimum_speed_m_s: float,
    slope_limit_deg: float = 30.0,
    downhill_minimum_speed_m_s: float | None = None,
) -> float:
    """Schedule the command from the estimated normal, never terrain geometry.

    The schedule retains the flat-ground command on level terrain and reduces
    it smoothly as the locally fitted slope approaches ``slope_limit_deg``.
    It is deliberately conservative: increasing the flat speed requires a
    separate stability sweep, rather than assuming the paper's A1 parameters
    transfer unchanged to this controller.
    """
    if terrain is None:
        return flat_speed_m_s
    slope_deg = np.degrees(np.arccos(np.clip(terrain.normal_world[2], -1.0, 1.0)))
    progress = np.clip(slope_deg / slope_limit_deg, 0.0, 1.0)
    progress = progress * progress * (3.0 - 2.0 * progress)
    reference = flat_speed_m_s - (flat_speed_m_s - minimum_speed_m_s) * progress
    # Descending is the more fragile transition in the reference paper too.
    # Use only the sign of the locally estimated tangent, never a terrain map.
    signed_slope_deg = np.degrees(np.arctan2(-terrain.normal_world[0], terrain.normal_world[2]))
    if signed_slope_deg < 0.0 and downhill_minimum_speed_m_s is not None:
        downhill_reference = flat_speed_m_s - (
            flat_speed_m_s - downhill_minimum_speed_m_s
        ) * progress
        reference = min(reference, downhill_reference)
    return float(reference)


@dataclass(frozen=True)
class HomeworkTrotCommand:
    stance_mask: np.ndarray
    swing_mask: np.ndarray
    target_foot_position_world: np.ndarray
    target_foot_velocity_world: np.ndarray
    stance_force_scale: np.ndarray
    early_touchdown_mask: np.ndarray


class TimedTrotStop:
    """Slow down on a timed mission command, then hold all four feet in stance.

    The timer is a high-level command and never reads the terrain geometry.
    Wait for the normal four-foot stance overlap before stopping the gait.
    """

    def __init__(self, cruise_speed_m_s: float, stop_after_s: float | None,
                 ramp_down_s: float = 2.0) -> None:
        self.cruise_speed_m_s = cruise_speed_m_s
        self.stop_after_s = stop_after_s
        self.ramp_down_s = ramp_down_s
        self.standing = False

    def command(self, gait, controller, state, time_s, terrain=None):
        if self.stop_after_s is None:
            speed = self.cruise_speed_m_s
        else:
            phase = np.clip((time_s - self.stop_after_s) / self.ramp_down_s, 0.0, 1.0)
            speed = self.cruise_speed_m_s * (1.0 - phase * phase * (3.0 - 2.0 * phase))
        gait.desired_forward_velocity_m_s = speed
        controller.desired_forward_velocity_m_s = speed

        # Finita la frenata, aspettiamo che tutte le zampe siano sia in stance sia in contatto prima di fermare il trotto.
        if not self.standing:
            command = gait.command(state, time_s, terrain=terrain)
            if (self.stop_after_s is not None
                    and time_s >= self.stop_after_s + self.ramp_down_s
                    and np.all(command.stance_mask)
                    and np.all(state.foot_contact)):
                self.standing = True
            else:
                return command

        return HomeworkTrotCommand(
            stance_mask=np.ones(4, dtype=bool),
            swing_mask=np.zeros(4, dtype=bool),
            target_foot_position_world=state.foot_position_world.copy(),
            target_foot_velocity_world=np.zeros((4, 3)),
            stance_force_scale=np.ones(4),
            early_touchdown_mask=np.zeros(4, dtype=bool),
        )


def bezier(control_points: np.ndarray, phase: float) -> np.ndarray:
    """Evaluate the same degree-five Bezier curve used by H4's polyval_bz."""
    phase = float(np.clip(phase, 0.0, 1.0))
    degree = len(control_points) - 1
    return sum(
        comb(degree, point) * phase**point * (1.0 - phase)**(degree - point)
        * control_points[point]
        for point in range(degree + 1)
    )


def bezier_derivative(control_points: np.ndarray, phase: float) -> np.ndarray:
    """Derivative of :func:`bezier` with respect to its unit phase."""
    degree = len(control_points) - 1
    if degree <= 0:
        return np.zeros_like(control_points[0])
    return degree * bezier(np.diff(control_points, axis=0), phase)


class HomeworkTrot:
    """H4 diagonal trot scheduler, including the faster gait=4 trot-run timing."""

    # FR, FL, RR, RL. H4 starts FR/RL stance, then FL/RR half a cycle later.
    HIP_OFFSET_BODY = np.array([
        [0.183, -0.132, 0.0],
        [0.183, 0.132, 0.0],
        [-0.183, -0.132, 0.0],
        [-0.183, 0.132, 0.0],
    ])

    def __init__(
        self,
        stance_time_s: float = 0.30,
        swing_time_s: float = 0.15,
        desired_forward_velocity_m_s: float = 0.20,
        nominal_height_m: float = 0.25,
        touchdown_blend_time_s: float = 0.025,
        foothold_velocity_gain: float = 0.8,
        swing_clearance_m: float = 0.10,
        early_lift_clearance_fraction: float = 0.0,
        late_descent_clearance_fraction: float = 0.0,
        early_contact_confirmation_s: float = 0.0,
        vertical_foothold: bool = False,
        body_aligned_foothold: bool = False,
        paper_foothold: bool = False,
    ) -> None:
        self.stance_time_s = stance_time_s
        self.swing_time_s = swing_time_s
        self.period_s = stance_time_s + swing_time_s
        self.phase_offset_s = np.array([
            0.0,
            0.5 * self.period_s,
            0.5 * self.period_s,
            0.0,
        ])
        self.desired_forward_velocity_m_s = desired_forward_velocity_m_s
        self.nominal_height_m = nominal_height_m
        self.touchdown_blend_time_s = touchdown_blend_time_s
        # Maps the locally requested forward velocity into touchdown distance.
        # Kept explicit so speed tests change the stride, not the terrain input.
        self.foothold_velocity_gain = foothold_velocity_gain
        # Keep this explicit for controlled gait-quality tests.  It defines
        # the local normal-direction lift of the Bezier swing arc only.
        self.swing_clearance_m = swing_clearance_m
        # Retain a fraction of the clearance at the second Bezier control
        # point.  This lifts the foot earlier without increasing its apex.
        self.early_lift_clearance_fraction = early_lift_clearance_fraction
        # Fraction of clearance retained in the penultimate Bezier point.
        # This reshapes only the swing timing and uses no terrain-map input.
        self.late_descent_clearance_fraction = late_descent_clearance_fraction
        # A contact during swing is accepted only after this short debounce.
        # It avoids treating ordinary liftoff contact as immediate touchdown.
        self.early_contact_confirmation_s = early_contact_confirmation_s
        self.vertical_foothold = vertical_foothold
        self.body_aligned_foothold = body_aligned_foothold
        self.paper_foothold = paper_foothold
        self._was_stance: np.ndarray | None = None
        self._swing_start = np.zeros((4, 3))
        self._swing_landing = np.zeros((4, 3))
        self._early_contact_start_s = np.full(4, np.nan)
        self._early_touchdown_latched = np.zeros(4, dtype=bool)
        self._swing_has_been_airborne = np.zeros(4, dtype=bool)

    def command(
        self,
        state: RobotState,
        time_s: float,
        terrain: TerrainEstimate | None = None,
    ) -> HomeworkTrotCommand:
        # Ogni zampa ha il proprio orologio periodico. Gli sfasamenti fanno avanzare insieme le coppie diagonali.
        local_time = (time_s - self.phase_offset_s) % self.period_s
        scheduled_stance_mask = local_time < self.stance_time_s
        swing_phase = np.clip(
            (local_time - self.stance_time_s) / self.swing_time_s, 0.0, 1.0,
        )
        stance_phase = np.clip(local_time / self.stance_time_s, 0.0, 1.0)
        if terrain is None:
            tangent_forward = np.array([1.0, 0.0, 0.0])
            tangent_lateral = np.array([0.0, 1.0, 0.0])
            normal = np.array([0.0, 0.0, 1.0])
        else:
            tangent_forward = terrain.tangent_forward_world
            tangent_lateral = terrain.tangent_lateral_world
            normal = terrain.normal_world
        if self._was_stance is None:
            self._was_stance = scheduled_stance_mask.copy()
            self._swing_start = state.foot_position_world.copy()
            self._swing_landing = state.foot_position_world.copy()

        # Al distacco fissiamo in coordinate mondo sia l’inizio sia la destinazione del passo.
        starts_swing = self._was_stance & ~scheduled_stance_mask
        for leg_index in np.flatnonzero(starts_swing):
            self._swing_start[leg_index] = state.foot_position_world[leg_index]
            self._early_contact_start_s[leg_index] = np.nan
            self._early_touchdown_latched[leg_index] = False
            self._swing_has_been_airborne[leg_index] = False
            hip_world = (
                state.base_position_world
                + state.base_rotation_world @ self.HIP_OFFSET_BODY[leg_index]
            )
            if self.paper_foothold or self.body_aligned_foothold:
                # Eq. (74): b_p_static = b_p_hip + R^T [0, 0, -h0].
                # In world coordinates this is p_hip + [0, 0, -h0],
                # NOT p_hip - h0 * R[:, 2]. The old body-aligned option is
                # retained as an explicitly separate legacy experiment.
                support_direction = (
                    np.array([0.0, 0.0, 1.0]) if self.paper_foothold
                    else state.base_rotation_world[:, 2]
                )
                # Eq. (73) in world coordinates, including hip angular motion.
                hip_offset_world = state.base_rotation_world @ self.HIP_OFFSET_BODY[leg_index]
                hip_velocity_world = (
                    state.base_linear_velocity_world
                    + np.cross(state.base_angular_velocity_world, hip_offset_world)
                )
                desired_hip_velocity_world = (
                    self.desired_forward_velocity_m_s * tangent_forward
                )
                dynamic_foothold = (
                    0.5 * self.stance_time_s * desired_hip_velocity_world
                    + np.sqrt(self.nominal_height_m / 9.81)
                    * (hip_velocity_world - desired_hip_velocity_world)
                )
                dynamic_foothold = np.clip(dynamic_foothold, -0.15, 0.15)
            elif self.vertical_foothold:
                support_direction = np.array([0.0, 0.0, 1.0])
                dynamic_foothold = np.zeros(3)
            else:
                support_direction = normal
                hip_velocity = np.array([
                    state.base_linear_velocity_world @ tangent_forward,
                    state.base_linear_velocity_world @ tangent_lateral,
                ])
                # Sul piano tangente sommiamo l'avanzamento nominale e una correzione:
                # se il tronco è troppo veloce, spostiamo l'appoggio più avanti.
                capture = (
                    self.foothold_velocity_gain * self.stance_time_s
                    * np.array([self.desired_forward_velocity_m_s, 0.0])
                    + np.sqrt(self.nominal_height_m / 9.81)
                    * (hip_velocity - [self.desired_forward_velocity_m_s, 0.0])
                )
                capture = np.clip(capture, -0.15, 0.15)
                dynamic_foothold = (
                    capture[0] * tangent_forward
                    + capture[1] * tangent_lateral
                )
            self._swing_landing[leg_index] = (
                hip_world
                - self.nominal_height_m * support_direction
                + dynamic_foothold
                - 0.002 * normal
            )

        # Prima di accettare un contatto anticipato osserviamo il distacco effettivo.
        # Il contatto residuo all’inizio dello swing non deve riattivare il sostegno.
        scheduled_swing_mask = ~scheduled_stance_mask
        self._swing_has_been_airborne |= scheduled_swing_mask & ~state.foot_contact
        liftoff_grace_s = min(0.030, 0.25 * self.swing_time_s)
        eligible_contact = (
            scheduled_swing_mask
            & state.foot_contact
            & self._swing_has_been_airborne
            & (swing_phase * self.swing_time_s >= liftoff_grace_s)
        )
        if self.early_contact_confirmation_s > 0.0:
            self._early_contact_start_s[~eligible_contact] = np.nan
            new_contact = eligible_contact & np.isnan(self._early_contact_start_s)
            self._early_contact_start_s[new_contact] = time_s
            confirmed_contact = (
                eligible_contact
                & (time_s - self._early_contact_start_s >= self.early_contact_confirmation_s)
            )
            self._early_touchdown_latched |= confirmed_contact
        else:
            self._early_contact_start_s[:] = np.nan
            self._early_touchdown_latched[:] = False
        self._early_touchdown_latched[scheduled_stance_mask] = False

        stance_mask = scheduled_stance_mask | self._early_touchdown_latched
        swing_mask = ~stance_mask
        target = state.foot_position_world.copy()
        target_velocity = np.zeros((4, 3))
        for leg_index in np.flatnonzero(swing_mask):
            start = self._swing_start[leg_index]
            landing = self._swing_landing[leg_index]
            clearance_profile = np.array([
                0.0,
                self.swing_clearance_m * self.early_lift_clearance_fraction,
                self.swing_clearance_m,
                self.swing_clearance_m,
                self.swing_clearance_m * self.late_descent_clearance_fraction,
                0.0,
            ])
            if terrain is None:
                control = np.column_stack((
                    np.linspace(start[0], landing[0], 6),
                    np.linspace(start[1], landing[1], 6),
                    start[2] + clearance_profile
                    + np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.002]),
                ))
            else:
                control = np.linspace(start, landing, 6)
                control += normal * clearance_profile[:, None]
            target[leg_index] = bezier(control, swing_phase[leg_index])
            # La derivata della Bézier fornisce la velocità di riferimento al PD cartesiano:
            # usare velocità nulla frenerebbe il piede mentre deve sollevarsi.
            target_velocity[leg_index] = (
                bezier_derivative(control, swing_phase[leg_index]) / self.swing_time_s
            )

        # Se il piede è ancora in aria quando inizia la stance prevista, continua a inseguire il punto di atterraggio.
        late_touchdown = scheduled_stance_mask & ~state.foot_contact
        target[late_touchdown] = self._swing_landing[late_touchdown]
        target_velocity[late_touchdown] = 0.0

        self._was_stance = scheduled_stance_mask.copy()
        # Aumentiamo gradualmente il carico sul piede appena entrato in appoggio.
        blend_phase = np.clip(
            self.stance_time_s * stance_phase / self.touchdown_blend_time_s,
            0.0,
            1.0,
        )
        stance_force_scale = scheduled_stance_mask * (
            3.0 * blend_phase**2 - 2.0 * blend_phase**3
        )
        stance_force_scale[self._early_touchdown_latched] = 1.0
        return HomeworkTrotCommand(
            stance_mask=stance_mask,
            swing_mask=swing_mask,
            target_foot_position_world=target,
            target_foot_velocity_world=target_velocity,
            stance_force_scale=stance_force_scale,
            early_touchdown_mask=self._early_touchdown_latched.copy(),
        )


# Distribuzione vincolata delle forze di appoggio

GRAVITY_M_S2 = 9.81


@dataclass(frozen=True)
class StanceMPCResult:
    foot_forces_world: np.ndarray
    desired_wrench_world: np.ndarray
    achieved_wrench_world: np.ndarray
    iterations: int
    solver_status_val: int = 0
    primal_residual: float = float("nan")
    dual_residual: float = float("nan")
    solve_time_s: float = float("nan")


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class StanceMPC:
    """Constrained force-distribution MPC core for stance contacts."""

    def __init__(
        self,
        robot_mass_kg: float,
        reference_height_m: float = 0.25,
        friction_coefficient: float = 0.6,
        maximum_normal_force_n: float = 80.0,
        desired_forward_velocity_m_s: float = 0.0,
        forward_velocity_gain: float = 12.0,
        adaptive_height: bool = False,
        solver_backend: str = "projected_gradient",
    ) -> None:
        if solver_backend not in ("projected_gradient", "osqp"):
            raise ValueError("Unknown stance QP backend: " + solver_backend)
        self.solver_backend = solver_backend
        self._osqp = None
        self._sparse = None
        self._osqp_dll_directory = None
        if solver_backend == "osqp":
            # Python 3.15 on this Windows setup builds OSQP with MinGW.
            # Python does not search PATH for extension-module runtime DLLs;
            # retain the handle for the lifetime of the controller.
            compiler = shutil.which("gcc") if os.name == "nt" else None
            if compiler is not None:
                self._osqp_dll_directory = os.add_dll_directory(
                    str(Path(compiler).parent),
                )
            try:
                import osqp
                from scipy import sparse
            except (ImportError, RuntimeError) as error:
                raise RuntimeError(
                    "The OSQP profile requires osqp and scipy in the project Python environment."
                ) from error
            self._osqp, self._sparse = osqp, sparse
        self.robot_mass_kg = robot_mass_kg
        self.reference_height_m = reference_height_m
        self.friction_coefficient = friction_coefficient
        self.maximum_normal_force_n = maximum_normal_force_n
        self.desired_forward_velocity_m_s = desired_forward_velocity_m_s
        self.adaptive_height = adaptive_height
        self.position_gain = np.array([25.0, 25.0, 180.0])
        self.lateral_position_gain = 0.0
        self.lateral_reference_y = None
        self.velocity_gain = np.array([forward_velocity_gain, 12.0, 28.0])
        self.orientation_gain = np.array([35.0, 35.0, 25.0])
        self.angular_velocity_gain = np.array([3.0, 3.0, 2.0])
        self.wrench_weight = np.diag([1.0, 1.0, 1.5, 0.20, 0.20, 0.30])
        self.force_regularization = 2e-3
        self.iterations = 80

    def _solve_osqp(
        self, hessian, gradient, active_legs, normal, tangent_forward,
        tangent_lateral,
    ):
        """Solve 0.5 f'Hf + g'f, with exact linear contact constraints.

        Only measured stance contacts are decision variables. Each contact has
        0 <= n'f <= f_max and +/-t'f - mu*n'f <= 0 for both tangents.
        All vectors come from the estimated local frame, never the map.
        """
        indices = np.concatenate([
            np.arange(3 * leg, 3 * (leg + 1)) for leg in active_legs
        ])
        # Per ogni piede la prima riga limita il carico normale; le quattro successive impongono
        # il limite di attrito nelle due direzioni tangenti, in entrambi i versi.
        local_rows = np.vstack((
            normal,
            tangent_forward - self.friction_coefficient * normal,
            -tangent_forward - self.friction_coefficient * normal,
            tangent_lateral - self.friction_coefficient * normal,
            -tangent_lateral - self.friction_coefficient * normal,
        ))
        count = len(active_legs)
        constraints = self._sparse.block_diag(
            [self._sparse.csc_matrix(local_rows)] * count, format="csc",
        )
        lower = np.tile([0.0, -np.inf, -np.inf, -np.inf, -np.inf], count)
        upper = np.tile([self.maximum_normal_force_n, 0.0, 0.0, 0.0, 0.0], count)
        qp = self._osqp.OSQP()
        qp.setup(
            P=self._sparse.csc_matrix(np.triu(hessian[np.ix_(indices, indices)])),
            q=gradient[indices], A=constraints, l=lower, u=upper,
            verbose=False, eps_abs=1e-6, eps_rel=1e-6,
            max_iter=10000, polishing=False,
        )
        solution = qp.solve(raise_error=False)
        info = solution.info
        # Never hide a failed QP behind an old force command or another solver.
        if info.status_val != 1 or solution.x is None or not np.all(np.isfinite(solution.x)):
            raise RuntimeError(f"OSQP stance QP failed: {info.status}")
        values = constraints @ solution.x
        violation = max(float(np.max(lower - values)), float(np.max(values - upper)), 0.0)
        if violation > 1e-3:
            raise RuntimeError(f"OSQP contact constraint violation: {violation:.3g} N")
        forces = np.zeros(12)
        forces[indices] = solution.x
        return forces.reshape(4, 3), info

    def _project_contact_forces(
        self,
        forces: np.ndarray,
        active_legs: np.ndarray,
        normal: np.ndarray,
        tangent_forward: np.ndarray,
        tangent_lateral: np.ndarray,
    ) -> np.ndarray:
        """Project forces onto unilateral, friction-limited point contacts."""
        projected = np.asarray(forces, dtype=float).reshape(4, 3).copy()
        active_mask = np.zeros(4, dtype=bool)
        active_mask[active_legs] = True
        for leg_index in range(4):
            if not active_mask[leg_index]:
                projected[leg_index] = 0.0
                continue
            normal_force = float(np.clip(
                projected[leg_index] @ normal, 0.0, self.maximum_normal_force_n,
            ))
            tangential_limit = self.friction_coefficient * normal_force
            tangent_forward_force = np.clip(
                projected[leg_index] @ tangent_forward,
                -tangential_limit,
                tangential_limit,
            )
            tangent_lateral_force = np.clip(
                projected[leg_index] @ tangent_lateral,
                -tangential_limit,
                tangential_limit,
            )
            projected[leg_index] = (
                normal_force * normal
                + tangent_forward_force * tangent_forward
                + tangent_lateral_force * tangent_lateral
            )
        return projected

    def desired_height(self, terrain: TerrainEstimate | None) -> float:
        """Paper-inspired trunk height reference from the local terrain normal.

        Eq. (69) in the reference paper projects the nominal vertical height
        on the locally estimated terrain normal.  The controller receives only
        that estimate, never the terrain geometry.
        """
        if not self.adaptive_height or terrain is None:
            return self.reference_height_m
        return self.reference_height_m * float(terrain.normal_world[2])

    def _desired_wrench(
        self,
        state: RobotState,
        terrain: TerrainEstimate | None,
    ) -> np.ndarray:
        if terrain is None:
            normal = np.array([0.0, 0.0, 1.0])
            tangent_forward = np.array([1.0, 0.0, 0.0])
            tangent_lateral = np.array([0.0, 1.0, 0.0])
            height = float(state.base_position_world[2])
        else:
            normal = terrain.normal_world
            tangent_forward = terrain.tangent_forward_world
            tangent_lateral = terrain.tangent_lateral_world
            height = terrain.height_above_plane(state.base_position_world)

        # Scomponiamo la velocità: la componente normale serve a regolare l’altezza,
        # quella longitudinale a seguire il comando e quella laterale a correggere la deriva.
        velocity_normal = state.base_linear_velocity_world @ normal
        velocity_forward = state.base_linear_velocity_world @ tangent_forward
        velocity_lateral = state.base_linear_velocity_world @ tangent_lateral
        if self.lateral_reference_y is None:
            self.lateral_reference_y = float(state.base_position_world[1])
        lateral_error = state.base_position_world[1] - self.lateral_reference_y
        acceleration = (
            self.position_gain[2] * (self.desired_height(terrain) - height) * normal
            - self.velocity_gain[2] * velocity_normal * normal
            + self.velocity_gain[0] * (
                self.desired_forward_velocity_m_s - velocity_forward
            ) * tangent_forward
            - self.velocity_gain[1] * velocity_lateral * tangent_lateral
            - self.lateral_position_gain * lateral_error * tangent_lateral
        )
        # Alla forza per accelerare il tronco aggiungiamo quella necessaria a sostenerne il peso.
        desired_force = self.robot_mass_kg * (
            acceleration + np.array([0.0, 0.0, GRAVITY_M_S2])
        )

        desired_rotation = np.column_stack((
            tangent_forward,
            tangent_lateral,
            normal,
        ))
        # Geometric orientation error.  A trunk pitched too far downhill gives
        # a moment that drives it back toward the terrain-aligned frame.
        rotation = state.base_rotation_world
        orientation_error = 0.5 * sum(
            np.cross(desired_rotation[:, axis], rotation[:, axis])
            for axis in range(3)
        )
        desired_moment = (
            -self.orientation_gain * orientation_error
            -self.angular_velocity_gain * state.base_angular_velocity_world
        )
        return np.concatenate((desired_force, desired_moment))

    def solve(
        self,
        state: RobotState,
        terrain: TerrainEstimate | None = None,
        stance_mask: np.ndarray | None = None,
    ) -> StanceMPCResult:
        """Solve a constrained wrench-tracking QP from measured contacts."""
        solve_start = perf_counter()
        if stance_mask is None:
            stance_mask = state.foot_contact
        # Una gamba ammessa al sostegno può generare forza solo se il contatto è misurato.
        stance_mask = np.asarray(stance_mask, dtype=bool) & state.foot_contact
        active_legs = np.flatnonzero(stance_mask)
        if active_legs.size == 0:
            raise RuntimeError("Stance MPC has no active foot contacts.")

        # Le prime tre righe sommano le forze; le ultime tre sommano i momenti
        # rispetto alla base. Ogni piede occupa tre colonne, una per componente.
        wrench_matrix = np.zeros((6, 12))
        for leg_index in active_legs:
            force_columns = slice(3 * leg_index, 3 * (leg_index + 1))
            lever_arm = state.foot_position_world[leg_index] - state.base_position_world
            wrench_matrix[:3, force_columns] = np.eye(3)
            wrench_matrix[3:, force_columns] = _skew(lever_arm)

        desired_wrench = self._desired_wrench(state, terrain)
        # Il QP sceglie le forze per questo istante: i pesi stabiliscono quanto
        # conta inseguire ciascuna componente di forza e momento del tronco.
        weighted_matrix = self.wrench_weight @ wrench_matrix
        weighted_target = self.wrench_weight @ desired_wrench
        hessian = weighted_matrix.T @ weighted_matrix + self.force_regularization * np.eye(12)
        gradient_offset = -weighted_matrix.T @ weighted_target

        if terrain is None:
            normal = np.array([0.0, 0.0, 1.0])
            tangent_forward = np.array([1.0, 0.0, 0.0])
            tangent_lateral = np.array([0.0, 1.0, 0.0])
        else:
            normal = terrain.normal_world
            tangent_forward = terrain.tangent_forward_world
            tangent_lateral = terrain.tangent_lateral_world
        if self.solver_backend == "osqp":
            forces, info = self._solve_osqp(
                hessian, gradient_offset, active_legs, normal,
                tangent_forward, tangent_lateral,
            )
            return StanceMPCResult(
                foot_forces_world=forces,
                desired_wrench_world=desired_wrench,
                achieved_wrench_world=wrench_matrix @ forces.reshape(-1),
                iterations=info.iter, solver_status_val=info.status_val,
                primal_residual=info.prim_res, dual_residual=info.dual_res,
                solve_time_s=perf_counter() - solve_start,
            )
        # Legacy comparison backend; its clipping is a feasibility repair,
        # not an exact Euclidean projection onto the coupled friction pyramid.
        step_size = 1.0 / np.linalg.eigvalsh(hessian).max()
        # Start projected-gradient iterations from the unconstrained weighted
        # least-squares wrench solution, rather than from equal vertical
        # forces.  This makes the pitch/roll modes converge rapidly enough to
        # assess them before changing gait or swing parameters.
        active_indices = np.concatenate([
            np.arange(3 * leg_index, 3 * (leg_index + 1))
            for leg_index in active_legs
        ])
        active_hessian = hessian[np.ix_(active_indices, active_indices)]
        active_gradient = gradient_offset[active_indices]
        try:
            active_solution = np.linalg.solve(active_hessian, -active_gradient)
        except np.linalg.LinAlgError:
            active_solution = np.linalg.lstsq(
                active_hessian, -active_gradient, rcond=None,
            )[0]
        forces = np.zeros((4, 3))
        forces.reshape(-1)[active_indices] = active_solution
        forces = self._project_contact_forces(
            forces, active_legs, normal, tangent_forward, tangent_lateral,
        )

        for _ in range(self.iterations):
            flat_forces = forces.reshape(-1)
            flat_forces -= step_size * (hessian @ flat_forces + gradient_offset)
            forces = self._project_contact_forces(
                flat_forces.reshape(4, 3), active_legs, normal,
                tangent_forward, tangent_lateral,
            )

        achieved_wrench = wrench_matrix @ forces.reshape(-1)
        return StanceMPCResult(
            foot_forces_world=forces,
            desired_wrench_world=desired_wrench,
            achieved_wrench_world=achieved_wrench,
            iterations=self.iterations,
            solve_time_s=perf_counter() - solve_start,
        )
