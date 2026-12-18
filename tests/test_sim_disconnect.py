"""Exercise lost acknowledgements and camera failures without a live robot."""

from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import unittest
from unittest.mock import Mock, patch

import numpy as np
import zmq

from harness_sim import bridge
from harness_sim.client import SimRobotClient
from stretch_benchmark import episode
from stretch3_harness.controller import Controller


class SimDisconnectTest(unittest.TestCase):
    def client(self):
        client = SimRobotClient.__new__(SimRobotClient)
        client.stop = Mock()
        client._act_lock = Lock()
        client._iter, client._last_step, client._finish = 17, 16, False
        return client

    def test_mode_ack_timeout_does_not_dispatch_arm_or_allocate_extra_steps(self):
        client = self.client()
        client.send_message = Mock()
        with patch("harness_sim.client.monotonic", side_effect=[0., 1., 2., 6.]):
            with self.assertRaisesRegex(TimeoutError, "step 17"):
                client.switch_to_manipulation_mode()
        self.assertEqual(client._iter, 18)
        self.assertEqual(client.send_message.call_count, 2)
        for call in client.send_message.call_args_list:
            self.assertEqual(call.args[0], {"step": 17, "control_mode": "manipulation"})

        def ack(action):
            client._last_step = action["step"]

        client.send_message.side_effect = ack
        self.assertEqual(client.send_action({"control_mode": "navigation"})["step"], 18)

    def test_silent_receivers_exit_even_when_no_more_frames_arrive(self):
        client = self.client()
        client.context = zmq.Context()
        clients = []
        try:
            for name, spin in [("recv_socket", client.blocking_spin),
                               ("recv_state_socket", client.blocking_spin_state),
                               ("recv_servo_socket", client.blocking_spin_servo)]:
                sock = client._create_recv_socket(1, "127.0.0.1", True)
                self.assertGreater(sock.rcvtimeo, 0)
                setattr(client, name, sock)
                thread = Thread(target=spin, daemon=True)
                clients.append((sock, thread))
                thread.start()
            Event().wait(.35)
            self.assertTrue(all(t.is_alive() for _, t in clients))
        finally:
            client._finish = True
            for sock, thread in clients:
                thread.join(2)
                self.assertFalse(thread.is_alive())
                sock.close(0)
            client.context.term()

    def test_camera_drops_bad_frame_then_publishes_one_pair(self):
        stop, obs, servo = Event(), Mock(), Mock()
        servo.send_pyobj.side_effect = lambda _: stop.set()
        with (patch.object(bridge, "socket", side_effect=[obs, servo]),
              patch.object(bridge.mujoco, "MjData"),
              patch.object(bridge.mujoco, "Renderer", side_effect=lambda *a, **k: nullcontext(Mock())),
              patch.object(bridge, "camera_frame", side_effect=[ValueError("bad frame"), ("head", "wrist")])):
            bridge.cameras(Mock(), None, Lock(), stop)
        obs.send_pyobj.assert_called_once_with("head")
        servo.send_pyobj.assert_called_once_with("wrist")

    def test_dead_camera_propagates_original_error_and_leaves_traceback(self):
        robot = Mock()
        robot.model.opt.timestep = .002
        robot.data.time = 1.
        robot.state.return_value = {"base_pose": np.zeros(3)}
        actions = Mock()
        actions.poll.return_value = False
        trigger = Event()

        def fail(*args):
            trigger.wait(2)
            raise ValueError("render failure")

        with (TemporaryDirectory() as tmp,
              (Path(tmp)/"base_path.jsonl").open("w") as path,
              patch.object(episode, "socket", side_effect=[Mock(), actions]),
              patch.object(episode, "wait_for_kitchen"),
              patch.object(episode, "cameras", side_effect=fail)):
            with self.assertRaisesRegex(ValueError, "render failure"):
                with episode.simulate(robot, Mock(start=0.), Lock(), False, path) as worker:
                    trigger.set()
                    self.assertIsInstance(worker.exception(timeout=3), ValueError)
                    with self.assertRaisesRegex(RuntimeError, "Simulation stopped"):
                        episode.check_simulation(worker)
            self.assertIn("ValueError: render failure", (Path(tmp)/"simulation.log").read_text())

    def test_dead_worker_breaks_snapshot_retry_after_map_timeout(self):
        worker = Future()
        robot, maps = Mock(), Mock()
        robot.check_simulation = lambda: episode.check_simulation(worker)
        maps.call.return_value = {"target": None}

        def lose_camera(**kwargs):
            worker.set_exception(TimeoutError("camera stopped"))
            raise TimeoutError("snapshot timed out")

        maps.snapshot.side_effect = lose_camera
        with self.assertRaisesRegex(RuntimeError, "Simulation stopped"):
            Controller(robot, maps).snapshot()
        maps.snapshot.assert_called_once()
