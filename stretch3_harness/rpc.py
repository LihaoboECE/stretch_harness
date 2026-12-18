"""Small JSON request/reply channel, bound to loopback through SSH."""

import base64
from io import BytesIO
from time import time_ns

import numpy as np
import zmq
from PIL import Image


def png(image):
    stream = BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def encode_image(data):
    return base64.b64encode(data).decode("ascii")


def tool_result(result):
    result = dict(result)
    image = result.pop("image")
    return {"text": result, "images": [encode_image(image)]}


class StaleSnapshot(ValueError):
    """The returned camera frames precede the requested capture boundary."""


class MapClient:
    def __init__(self, address="tcp://127.0.0.1:5557", timeout=600.0):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        # A timed-out tool is not retried. Allow the next round's independent
        # request and discard any late reply belonging to the old request.
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self.socket.setsockopt(zmq.RCVTIMEO, int(timeout * 1000))
        self.socket.setsockopt(zmq.SNDTIMEO, int(timeout * 1000))
        self.socket.connect(address)

    def call(self, method, **arguments):
        self.socket.send_json({"method": method, "arguments": arguments})
        result = self.socket.recv_json()
        if "error" in result:
            if result.get("error_type") == "TimeoutError":
                raise TimeoutError(result["error"])
            raise RuntimeError(result["error"])
        return result

    def snapshot(self, *, after_ns=None, compare_map=False, include_birdseye=False, wrist_target=None):
        # Called on the robot after the preceding round's tools have returned.
        # Camera header stamps and this cutoff use the robot clock.
        if after_ns is None:
            after_ns = time_ns()
        result = self.call("snapshot", after_ns=after_ns, compare_map=compare_map,
                           include_birdseye=include_birdseye, wrist_target=wrist_target)
        stamps = result["camera_capture_ns"]
        if min(stamps["head"], stamps["wrist"]) <= after_ns:
            raise StaleSnapshot(f"after_ns={after_ns}, camera_capture_ns={stamps}")
        print(f"[snapshot] after_ns={after_ns}, camera_capture_ns={stamps}", flush=True)
        for key in ("images", "overhead"):
            if key in result:
                result[key] = {name: base64.b64decode(data) for name, data in result[key].items()}
        return result

    def observe(self, method, **arguments):
        result = self.call(method, **arguments)
        result["images"] = [base64.b64decode(data) for data in result["images"]]
        return result

    def close(self):
        self.socket.close()
        self.context.term()
