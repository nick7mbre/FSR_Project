"""Regression checks for the retained controller, estimator, gait and torque mapping."""

from dataclasses import replace
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from controller import FootPlaneEstimator, HomeworkTrot, StanceMPC, TerrainEstimate, _skew
from robot_io import RobotState, load_a1_torque_model, stance_forces_to_joint_torque


def test_paper_foothold_frames() -> None:
    """Eq. 69 and 74 must place a stationary hip on its support plane.

    Check independent body/world expressions also with yaw and hip rotation.
    A trunk-normal offset passes on level ground but fails these slope cases.
    """
    for slope_deg in (0.0, 20.0, 25.0):
        for yaw in (0.0, 0.4):
            pitch = -np.radians(slope_deg)
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pitch), np.sin(pitch)
            rotation = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([
                [cy, -sy, 0], [sy, cy, 0], [0, 0, 1],
            ])
            normal = rotation[:, 2]
            height = 0.25
            position = normal * (height * normal[2])
            feet = (
                position + HomeworkTrot.HIP_OFFSET_BODY @ rotation.T
                - [0.0, 0.0, height]
            )
            robot = replace(state(), base_rotation_world=rotation,
                            base_position_world=position, foot_position_world=feet)
            terrain = TerrainEstimate(normal, rotation[:, 0], rotation[:, 1],
                                      0.0, robot.foot_position_world.copy())
            # Lo stesso bersaglio viene verificato a robot fermo e in moto, così si controlla anche il contributo della velocità dell’anca.
            for moving in (False, True):
                speed = 0.05 if moving else 0.0
                robot = replace(robot,
                    base_linear_velocity_world=np.array([0.03, -0.01, 0.02]) * moving,
                    base_angular_velocity_world=np.array([0.02, -0.03, 0.01]) * moving)
                gait = HomeworkTrot(desired_forward_velocity_m_s=speed, paper_foothold=True)
                gait.command(robot, 0.10, terrain)
                gait.command(robot, 0.35, terrain)
                command = gait.command(robot, gait.period_s - 1e-10, terrain)
                for leg in (0, 3):
                    hip = HomeworkTrot.HIP_OFFSET_BODY[leg]
                    velocity_body = rotation.T @ robot.base_linear_velocity_world + np.cross(
                        rotation.T @ robot.base_angular_velocity_world, hip,
                    )
                    desired_body = rotation.T @ (speed * terrain.tangent_forward_world)
                    expected_body = hip + rotation.T @ [0.0, 0.0, -height]
                    expected_body += 0.5 * gait.stance_time_s * desired_body
                    expected_body += np.sqrt(height / 9.81) * (velocity_body - desired_body)
                    # Il valore atteso è ricavato nel riferimento del tronco e riportato nel mondo:
                    # un errore nel verso di una rotazione cambia la posizione confrontata dal test.
                    expected_world = robot.base_position_world + rotation @ expected_body - 0.002 * normal
                    np.testing.assert_allclose(command.target_foot_position_world[leg],
                                               expected_world, atol=1e-8)
                    if not moving:
                        np.testing.assert_allclose(normal @ expected_world, -0.002, atol=1e-10)


def state() -> RobotState:
    feet = np.array([
        [0.183, -0.132, 0.01], [0.183, 0.132, 0.01],
        [-0.183, -0.132, 0.01], [-0.183, 0.132, 0.01],
    ])
    return RobotState(0.0, np.array([0.0, 0.0, 0.25]), np.zeros(3), np.eye(3),
                      np.zeros(3), np.tile([0.0, 0.9, -1.8], 4), np.zeros(12),
                      feet, np.ones(4, dtype=bool))


def check_gait() -> None:
    test_paper_foothold_frames()
    gait = HomeworkTrot(early_contact_confirmation_s=0.03)
    first = gait.command(state(), 0.10)
    second = gait.command(state(), 0.35)
    assert np.array_equal(first.stance_mask, [True, False, False, True])
    assert np.array_equal(second.stance_mask, [False, True, True, False])
    assert second.target_foot_position_world[0, 2] > 0.01
    assert second.target_foot_velocity_world.shape == (4, 3)
    assert np.isfinite(second.target_foot_velocity_world).all()
    # Simuliamo prima il distacco, poi il ritorno del contatto durante lo swing:
    # il controllo deve riconoscere l'atterraggio anticipato dopo la conferma.
    airborne = state()
    airborne.foot_contact[0] = False
    gait.command(airborne, 0.37)
    gait.command(state(), 0.39)
    confirmed = gait.command(state(), 0.425)
    assert confirmed.early_touchdown_mask[0]
    assert confirmed.stance_mask[0]
    print("PASS: Homework 4 diagonal gait and Bezier swing port validated.")




def make_state(feet: np.ndarray, contacts: np.ndarray) -> RobotState:
    return RobotState(
        time_s=0.0,
        base_position_world=np.array([0.0, 0.0, 0.3]),
        base_linear_velocity_world=np.zeros(3),
        base_rotation_world=np.eye(3),
        base_angular_velocity_world=np.zeros(3),
        joint_position=np.zeros(12),
        joint_velocity=np.zeros(12),
        foot_position_world=feet,
        foot_contact=contacts,
    )


def check_estimator() -> None:
    # Al test è nota l'equazione z = 0.20 x − 0.10 y + 0.03. Lo stimatore
    # riceve solo i piedi: confrontiamo la normale ricostruita con quella analitica.
    xy = np.array([[0.2, -0.1], [0.2, 0.1], [-0.2, -0.1], [-0.2, 0.1]])
    feet = np.column_stack((xy, 0.20 * xy[:, 0] - 0.10 * xy[:, 1] + 0.03))
    estimator = FootPlaneEstimator()
    estimate = estimator.update(make_state(feet, np.ones(4, dtype=bool)))
    expected_normal = np.array([-0.20, 0.10, 1.0])
    expected_normal /= np.linalg.norm(expected_normal)
    error_deg = np.degrees(np.arccos(np.clip(
        estimate.normal_world @ expected_normal, -1.0, 1.0,
    )))
    print(f"Estimated normal: {estimate.normal_world}")
    print(f"Normal error: {error_deg:.6f} deg")
    assert error_deg < 1e-6, "Plane estimator did not recover the slope normal."
    print("PASS: local terrain estimate uses only touchdown positions.")




# Crea una posa e un piano con inclinazione nota. Variando solo i contatti si isola l’effetto degli appoggi sul QP.
def fixture(angle_deg, contacts):
    angle = np.deg2rad(angle_deg)
    frame = np.array([[np.cos(angle), 0, -np.sin(angle)],
                      [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
    feet = np.array([[.19, -.13, 0], [.19, .13, 0],
                     [-.19, -.13, 0], [-.19, .13, 0]]) @ frame.T
    state = RobotState(
        time_s=0, base_position_world=frame[:, 2] * .25,
        base_linear_velocity_world=np.zeros(3), base_rotation_world=frame,
        base_angular_velocity_world=np.zeros(3), joint_position=np.zeros(12),
        joint_velocity=np.zeros(12), foot_position_world=feet,
        foot_contact=np.array(contacts, dtype=bool),
    )
    terrain = TerrainEstimate(frame[:, 2], frame[:, 0], frame[:, 1], 0., feet)
    return state, terrain


class StanceOSQPTests(unittest.TestCase):
    def test_constraints_and_independent_optimum(self):
        # Includes both diagonals, one foot, uphill/downhill and friction/force saturation.
        for angle in (0, 13, -8):
            for contacts in ([1, 1, 1, 1], [1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]):
                with self.subTest(angle=angle, contacts=contacts):
                    state, terrain = fixture(angle, contacts)
                    qp = StanceMPC(12., desired_forward_velocity_m_s=.8,
                                   solver_backend="osqp")
                    qp.wrench_weight = np.diag([1, 1, 1.5, 5, 5, 3])
                    # Explicit stance exclusion as well as missing measured contact.
                    result = qp.solve(state, terrain, np.ones(4, dtype=bool))
                    self.assertEqual(result.solver_status_val, 1)
                    self.assertLess(result.primal_residual, 1e-3)
                    self.assertLess(result.dual_residual, 1e-2)
                    f = result.foot_forces_world
                    np.testing.assert_array_equal(f[~state.foot_contact], 0)
                    n, tx, ty = terrain.normal_world, terrain.tangent_forward_world, terrain.tangent_lateral_world
                    fn = f @ n
                    self.assertGreaterEqual(fn.min(), -1e-3)
                    self.assertLessEqual(fn.max(), 80.001)
                    self.assertTrue(np.all(abs(f @ tx) <= .6 * fn + 1e-3))
                    self.assertTrue(np.all(abs(f @ ty) <= .6 * fn + 1e-3))
                    ids = np.flatnonzero(state.foot_contact)
                    mapping = np.hstack([
                        np.vstack([np.eye(3), _skew(state.foot_position_world[i] - state.base_position_world)])
                        for i in ids
                    ])
                    wf = qp.wrench_weight @ mapping
                    target = qp.wrench_weight @ result.desired_wrench_world
                    h = wf.T @ wf + qp.force_regularization * np.eye(3 * len(ids))
                    g = -wf.T @ target
                    # Risolviamo lo stesso problema con SLSQP nel riferimento del
                    # terreno. Il confronto dei costi verifica anche l'ottimalità
                    # delle forze di OSQP, oltre al rispetto dei vincoli.
                    transform = np.kron(np.eye(len(ids)), np.column_stack([tx, ty, n]))
                    h = transform.T @ h @ transform
                    g = transform.T @ g
                    rows = np.array([[0, 0, 1], [1, 0, -.6], [-1, 0, -.6],
                                     [0, 1, -.6], [0, -1, -.6]])
                    a = np.kron(np.eye(len(ids)), rows)
                    lo = np.tile([0, -np.inf, -np.inf, -np.inf, -np.inf], len(ids))
                    hi = np.tile([80, 0, 0, 0, 0], len(ids))
                    objective = lambda x: .5 * x @ h @ x + g @ x
                    ref = minimize(objective, np.zeros(len(g)), jac=lambda x: h @ x + g,
                                   constraints=LinearConstraint(a, lo, hi), method="SLSQP",
                                   options={"maxiter": 1000, "ftol": 1e-8})
                    self.assertTrue(ref.success, ref.message)
                    candidate = transform.T @ f[ids].reshape(-1)
                    self.assertAlmostEqual(objective(candidate), objective(ref.x),
                                           delta=1e-5 * max(1., abs(objective(ref.x))))

    # Verifica che il risolutore aggiorni le forze quando cambia l’insieme delle zampe ammesse al sostegno.
    def test_contact_changes_and_excluded_stance(self):
        state, terrain = fixture(13, [1, 1, 1, 1])
        qp = StanceMPC(12, solver_backend="osqp")
        for mask in ([1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1]):
            result = qp.solve(state, terrain, np.array(mask, dtype=bool))
            np.testing.assert_array_equal(result.foot_forces_world[~np.array(mask, dtype=bool)], 0)
        with self.assertRaisesRegex(RuntimeError, "no active foot"):
            qp.solve(state, terrain, np.zeros(4, dtype=bool))

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            StanceMPC(12, solver_backend="unknown")

    def test_osqp_objective_not_worse_than_legacy(self):
        state, terrain = fixture(13, [1, 0, 0, 1])
        costs = []
        for backend in ("projected_gradient", "osqp"):
            qp = StanceMPC(12, desired_forward_velocity_m_s=.4,
                           solver_backend=backend)
            qp.wrench_weight = np.diag([1, 1, 1.5, 5, 5, .9])
            qp.iterations = 2000
            result = qp.solve(state, terrain)
            error = qp.wrench_weight @ (result.achieved_wrench_world - result.desired_wrench_world)
            costs.append(.5 * (error @ error + qp.force_regularization *
                               np.sum(result.foot_forces_world ** 2)))
        self.assertLessEqual(costs[1], costs[0] + 1e-5)


class StanceActuationTests(unittest.TestCase):
    def test_damping_compensation_sign_and_contact_mask(self):
        model, data = load_a1_torque_model()
        data.qvel[6:] = np.linspace(-.2, .2, 12)
        forces = np.zeros((4, 3))
        forces[0, 2] = 30.
        base = stance_forces_to_joint_torque(model, data, forces)
        compensated = stance_forces_to_joint_torque(model, data, forces, 1.)
        expected = np.zeros(12)
        # Solo il primo piede è caricato: la compensazione deve comparire esclusivamente sui suoi tre giunti.
        expected[:3] = model.dof_damping[6:9] * data.qvel[6:9]
        np.testing.assert_allclose(compensated - base, expected, atol=1e-12)
        np.testing.assert_array_equal(
            stance_forces_to_joint_torque(model, data, np.zeros((4, 3)), 1.), 0,
        )

    def test_compensation_torque_limit_and_gain_validation(self):
        model, data = load_a1_torque_model()
        # La velocità volutamente elevata mette alla prova il limite di coppia anche con la compensazione attiva.
        data.qvel[6:] = 100.
        forces = np.tile([0., 0., 30.], (4, 1))
        torque = stance_forces_to_joint_torque(model, data, forces, 1.)
        self.assertLessEqual(np.max(abs(torque)), 33.5)
        for gain in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                stance_forces_to_joint_torque(model, data, forces, gain)




class GaitEstimatorTests(unittest.TestCase):
    def test_gait_and_paper_coordinate_frames(self):
        check_gait()

    def test_local_terrain_plane(self):
        check_estimator()


class RunnerConfigurationTests(unittest.TestCase):
    def test_explicit_options_override_profile_defaults(self):
        import view_h4_trot_slope_adaptive as runner

        # Interrompiamo la demo quando costruisce il controllore: possiamo leggere
        # i parametri effettivi e verificare la precedenza delle opzioni da terminale.
        class ConfigurationCaptured(Exception):
            pass

        cases = [([], .50, 24),
                 (["--speed-profile", "speed_tracking"], .60, 24),
                 (["--speed", ".55", "--forward-gain", "29"], .55, 29)]
        for options, speed, gain in cases:
            with self.subTest(options=options):
                with patch.object(runner, "StanceMPC",
                                  side_effect=ConfigurationCaptured) as factory:
                    with self.assertRaises(ConfigurationCaptured):
                        runner.main(["--headless", *options])
                self.assertEqual(factory.call_args.kwargs[
                    "desired_forward_velocity_m_s"], speed)
                self.assertEqual(factory.call_args.kwargs[
                    "forward_velocity_gain"], gain)

    # Un valore esplicito fuori intervallo deve far fallire la validazione anche se il profilo propone un valore valido.
    def test_invalid_explicit_gain_is_not_hidden_by_profile(self):
        import view_h4_trot_slope_adaptive as runner

        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                runner.main(["--forward-gain", "0", "--headless"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
