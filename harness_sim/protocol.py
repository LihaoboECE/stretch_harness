"""Loopback endpoints for one simulated Stretch session."""

from contextlib import ExitStack
from time import monotonic

import zmq

HOST = "tcp://127.0.0.1"
OBS, ACTION, STATE, SERVO = 14401, 14402, 14403, 14404
RPC = f"{HOST}:15557"
CLIENT_PORTS = dict(robot_ip="127.0.0.1", recv_port=OBS, send_port=ACTION,
                    recv_state_port=STATE, recv_servo_port=SERVO)


def wait_for_kitchen(timeout=30):
    # Upstream client receiver threads block on recv. Confirm every publisher
    # is alive before starting those threads, including on the first GL render.
    with zmq.Context() as context, ExitStack() as stack:
        pending = {}
        poller = zmq.Poller()
        for port in (OBS, STATE, SERVO):
            sock = stack.enter_context(context.socket(zmq.SUB))
            sock.subscribe(b"")
            sock.conflate = 1
            sock.connect(f"{HOST}:{port}")
            pending[sock] = port
            poller.register(sock, zmq.POLLIN)
        deadline = monotonic() + timeout
        while pending:
            for sock, _ in poller.poll(max(0, int((deadline-monotonic())*1000))):
                msg = sock.recv_pyobj()
                if not msg.get("is_simulation") or not msg.get("capture_started_ns"):
                    raise RuntimeError(f"Unexpected simulator message on port {pending[sock]}")
                poller.unregister(sock)
                del pending[sock]
            if pending and monotonic() >= deadline:
                raise SystemExit(f"Missing kitchen streams on ports {list(pending.values())}. Start the server first.")
