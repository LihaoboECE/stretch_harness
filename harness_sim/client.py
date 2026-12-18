"""Connect the existing harness controller to the local kitchen simulator."""

import os
from time import monotonic, sleep
from threading import local

import numpy as np
import zmq

from stretch3_harness.client import RobotClient
from stretch3_harness.robot import Robot

from .gripper import FINGER
from .protocol import CLIENT_PORTS, wait_for_kitchen


class SimRobotClient(RobotClient):
    """Keep simulator disconnects from trapping the sender or shutdown."""

    command_scope = local()

    def _create_recv_socket(self, *args, **kwargs):
        sock = super()._create_recv_socket(*args, **kwargs)
        sock.rcvtimeo = 250
        return sock

    def _receive(self, spin, *args, **kwargs):
        # Upstream stop() joins receivers before it closes their sockets.
        while not self._finish:
            try:
                return spin(*args, **kwargs)
            except zmq.Again:
                continue

    def blocking_spin(self, *args, **kwargs):
        self._receive(super().blocking_spin, *args, **kwargs)

    def blocking_spin_state(self, *args, **kwargs):
        self._receive(super().blocking_spin_state, *args, **kwargs)

    def blocking_spin_servo(self, *args, **kwargs):
        self._receive(super().blocking_spin_servo, *args, **kwargs)

    def send_action(self, next_action, timeout=5., verbose=False, reliable=True):
        # The upstream reliable loop accepts timeout but never checks it.
        # Resend only the same step: the simulator ignores duplicate step IDs.
        with self._act_lock:
            cancel = getattr(self.command_scope, "cancel", None)
            if cancel and cancel.is_set():
                raise InterruptedError("Motion cancelled")
            step = max(self._iter, self._last_step + 1)
            action = dict(next_action, step=step)
            self._iter = step + 1
            deadline = monotonic() + timeout
            self.send_message(action)
            while (reliable or cancel is not None) and self._last_step < step:
                if cancel and cancel.is_set():
                    raise InterruptedError("Motion cancelled")
                remaining = deadline - monotonic()
                if remaining <= 0 or self._finish:
                    raise TimeoutError(f"Simulator did not acknowledge step {step} within {timeout:g}s "
                                       f"(last acknowledged: {self._last_step})")
                sleep(min(.01, remaining))
                if self._last_step < step and monotonic() < deadline:
                    self.send_message(action)
            return action


class SimRobot(Robot):
    gripper_max_rad = FINGER[1]

    def _wait(self, *args, **kwargs):
        cancel = getattr(self.client.command_scope, "cancel", None)
        if cancel:
            kwargs.update(cancel=cancel, watched=self.client.command_scope.watched)
            if getattr(self.client.command_scope, "track_motion", False):
                kwargs["track_driving"] = True
        return super()._wait(*args, **kwargs)

    def __init__(self, check_simulation=None):
        self.check_simulation = check_simulation
        wait_for_kitchen()
        self.client = SimRobotClient(**CLIENT_PORTS, urdf_path=os.getenv("ROBOT_URDF_DIR", ""),
                                     start_immediately=False, enable_rerun_server=False)
        if not self.client.start():
            self.client.stop()
            raise SystemExit("Kitchen streams unavailable. Start the server first.")
        self.model = self.client.get_robot_model()
        self.motion_timeout = 120.
        self.pending_standstill = None

    def prepare_navigation(self):
        """Ramp the simulated arm and wrist setpoints on the MuJoCo clock."""
        from stretch.motion.constants import STRETCH_NAVIGATION_Q
        from stretch.motion.conversions import config_to_manip_command

        if not self.client.in_manipulation_mode():
            self.client.switch_to_manipulation_mode()
        with self.client._state_lock:
            start = np.asarray(self.client._state["joint_positions"]).copy()
        target = STRETCH_NAVIGATION_Q.copy()
        target[0] = start[0]
        # A single full stow setpoint can throw a side-held load as the wrist
        # folds. Ramp only the manipulator joints, leaving finger preload intact.
        begin = np.array(config_to_manip_command(start))
        delta = np.asarray(config_to_manip_command(target)) - begin
        period = 0.05
        # Smoothstep's peak slope is 1.5. Limit lift/arm to 0.15 m/s and
        # wrist yaw/pitch/roll to 0.75 rad/s during navigation preparation.
        duration = 1.5 * np.max(np.abs(delta[1:]) / [0.15, 0.15, 0.75, 0.75, 0.75])
        count = max(1, int(np.ceil(duration / period)))
        last_sample = -float("inf")
        deadline = monotonic() + self.motion_timeout
        for i in range(1, count + 1):
            while True:
                with self.client._state_lock:
                    state = self.client._state
                clock = state["simulation_time_s"]
                if clock - last_sample >= period - 1e-9:
                    break
                if monotonic() >= deadline:
                    raise TimeoutError("Navigation stow stalled before the base started")
                sleep(0.01)
            u = i / count
            joint = begin + delta * (u * u * (3 - 2 * u))
            self.client.send_action({"joint": joint.tolist()}, reliable=False)
            last_sample = clock
        indices = [0, 3, 4, 6, 7, 8]
        # The loaded MuJoCo lift settles about 14 mm below its motor target.
        tolerance = np.array([0.01, 0.02, 0.01, 0.03, 0.03, 0.03])
        result = self._wait(
            lambda state: np.all(
                np.abs(np.asarray(state["joint_positions"])[indices] - target[indices])
                < tolerance
            )
        )
        if result["target_reached"]:
            self.client.switch_to_navigation_mode()
        return result
