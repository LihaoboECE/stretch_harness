import unittest
from threading import Condition, Event, Thread, current_thread
from unittest.mock import Mock, patch

import zmq

from stretch3_harness.capture import MapReceiver
from stretch3_harness.gpu import MapService


class MapRecoveryTest(unittest.TestCase):
    def test_background_fusion_resumes_without_a_snapshot(self):
        receiver = MapReceiver.__new__(MapReceiver)
        receiver.stop = Mock()  # No robot client sockets were opened by this fixture.
        receiver._thread = receiver._servo_thread = receiver._state_thread = current_thread()
        receiver.frames = Condition()
        receiver.head_count = receiver.servo_count = receiver.state_count = 1
        receiver.head_time = receiver.servo_time = receiver.state_time = 100
        receiver.wrist_rgb_time = 100
        receiver._state = {}
        world = Mock()
        world.query_object.return_value = {"names": ["cup"]}
        saved = Event()
        world.save.side_effect = saved.set
        service = MapService(receiver, world, None, geometry_hz=1)
        capture = receiver.capture
        # Exercise the normal capture timeout without a 30-second wait.
        with patch.object(receiver, "capture", side_effect=lambda **kw: capture(timeout=0, **kw)), \
             patch.object(receiver, "get_observation", return_value="new head"), \
             patch.object(receiver, "get_servo_observation", return_value="new wrist"):
            context = zmq.Context()
            with context.socket(zmq.REQ) as client:
                client.linger = 0
                client.rcvtimeo = 5000
                client.connect("inproc://map")
                worker = Thread(target=service._serve_map, args=(context,"inproc://map"), daemon=True)
                worker.start()
                try:
                    # The map RPC still answers during the outage.
                    request = {"method": "query_object", "arguments": {}}
                    client.send_json(request)
                    client.recv_json()
                    client.send_json(request)
                    self.assertEqual(client.recv_json()["text"]["names"], ["cup"])
                    self.assertIsNotNone(service.acquisition_error)
                    with receiver.frames:
                        receiver.head_count += 1
                        receiver.state_count += 1
                    self.assertFalse(saved.wait(1.2))
                    with receiver.frames:
                        receiver.servo_count += 1
                    self.assertTrue(saved.wait(4))
                    world.update_geometry.assert_called_once_with("new head")
                finally:
                    client.close()
                    context.term()
                    worker.join(3)
