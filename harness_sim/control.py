"""Browser operator for the simulator. Only the episode loop can dispatch tools."""
import asyncio
import base64
import json
from pathlib import Path
from secrets import token_hex
from threading import Lock
from time import time

import cv2
from jsonschema import validate, ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from starlette.applications import Starlette
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from stretch3_harness.compact_context import compact, history, robot_state
from stretch3_harness.loop import VlmLoop, operator_calls


def image_uri(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def live_rgb(encoded):
    # The Stretch wire codec round-trips RGB arrays through OpenCV's BGR codec.
    rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return image_uri(cv2.imencode(".jpg", rgb[:, :, ::-1])[1], "jpeg")


class ScreenLoop(VlmLoop):
    def messages(self, current, human):
        self.screen.current = current
        self.screen.observations = list(self.previous_observations)
        self.screen.errors = list(self.previous_errors)
        return super().messages(current, human)

    async def _request_plan(self, messages, *, model=None, tools=None, speculative=False):
        if model is not None:
            return await super()._request_plan(messages, model=model, tools=tools, speculative=speculative)
        # Human/screen interaction has no inference timeout. Keep the normal recorder,
        # and leave wrist-model inference on its usual timeout and retry path.
        params = self._parameters(tools, self.model_settings, operator=True)
        response = await self.model.request(messages, self.model_settings, params)
        calls = [p for p in response.parts if isinstance(p, ToolCallPart)]
        calls, self.round_note = operator_calls(calls)
        return response, calls


class ScreenOperator:
    def __init__(self, task_id, instruction):
        self.task_id, self.instruction = task_id, instruction
        self.lock = Lock()
        self.context = {}
        self.frames = self.pending = self.ticket = None
        self.commands = 0
        self.ending = False
        self.phase = "正在初始化"
        self.action = ""
        self.check_worker = lambda: None
        self.waiting = False
        self.brake = False
        self.receipts = []
        self.wrist_available = True

    def model(self):
        return FunctionModel(self.request, model_name="skydive-screen")

    def offline_wrist(self):
        self.wrist_available = False

        async def unavailable(messages, info):
            raise ValueError("Set VLM_WRIST_MODEL or VLM_MODEL for delegated planning.")

        return FunctionModel(unavailable, model_name="disabled")

    def attach(self, loop):
        self.loop = loop
        loop.screen = self
        loop.planner.screen_operator = True
        loop.pending_input = lambda: self.brake
        self.limits = (loop.planner.robot.model.GRIPPER_CLOSED, loop.planner.robot.model.GRIPPER_OPEN)

    def preview(self, head, servo):
        # Atomic reference swap. Never block the video publisher on image conversion.
        self.frames = (head["capture_started_ns"], head["rgb"], servo["ee_cam/color_image"],
                       head["joint"], [*head["gps"], *head["compass"]], head["ee_pose"][:3, 3],
                       head["control_mode"])

    def live(self, since):
        with self.lock:
            result = dict(task=self.task_id, instruction=self.instruction, phase=self.phase,
                          action=self.action, ticket=self.ticket, waiting=self.waiting)
        frames = self.frames
        if frames:
            stamp, head, wrist, joints, base, xyz, mode = frames
            result.update(stamp=str(stamp), age_ms=max(0, int(time()*1000 - stamp/1e6)))
            if str(stamp) != since:
                result.update(head=live_rgb(head), wrist=live_rgb(wrist), mode=mode,
                              joints=joints[3:].round(4).tolist(), base=[round(float(x), 4) for x in base],
                              xyz=xyz.round(4).tolist())
                if hasattr(self, "limits"):
                    low, high = self.limits
                    result["opening"] = float((joints[5]-low)/(high-low))
        return result

    def open_frame(self, messages, info):
        loop = self.loop
        current = self.current
        state = robot_state(current["text"])
        # Pixel picking uses the map renderer's original scale, not rounded prompt metadata.
        if "birdseye" in state:
            state["birdseye"]["m_per_pixel"] = current["text"]["birdseye"]["m_per_pixel"]
        images = {k: image_uri(v) for k, v in {**current["images"], **current.get("overhead", {})}.items()}
        tools = {}
        for tool in info.function_tools:
            if not self.wrist_available and tool.name in ("plan_wrist_path", "control_wrist"):
                continue
            schema = tool.parameters_json_schema
            tools[tool.name] = dict(description=tool.description, schema=dict(schema, properties={
                k: v for k, v in schema["properties"].items() if k != "round_note"}))
        feedback = [s for s in messages[0].parts[1].content if isinstance(s, str) and s.startswith((
            "Startup scan", "Last investigation", "Active wrist", "Nothing dispatched",
            "Not dispatched", "Wrist job"))]
        observations = [dict(tool=o["tool"], text=compact(o["text"]),
                             images=[image_uri(img) for img in o["images"]]) for o in self.observations]
        if self.errors:
            feedback.append(json.dumps(self.errors, ensure_ascii=False))
        token = token_hex(16)
        context = dict(wrist_available=self.wrist_available, ticket=token, round=loop.round, state=state, images=images,
                       observations=observations, history=history(loop.tool_history),
                       feedback=feedback, tools=tools, commands=self.receipts[-10:],
                       system=loop.profile.system_prompt, captured=time())
        with self.lock:
            self.context, self.ticket = context, token
            self.waiting = self.brake = False
            self.action = ""
            self.phase = "导航中" if state.get("navigation_in_progress") else "等待操作"

    def submit(self, data):
        # One pending command per prompt, even across tabs and repeated clicks.
        with self.lock:
            if not isinstance(data, dict):
                raise ValueError("无效请求")
            if self.waiting and data.get("brake") == self.waiting:
                self.brake = True
                self.waiting = False
                self.phase = "正在停止导航"
                return
            if not self.ticket or data.get("ticket") != self.ticket:
                raise RuntimeError("画面已更新或指令已提交，请查看当前状态。")
            name = data.get("tool")
            args = data.get("arguments", {})
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError("请选择原语并检查参数")
            if name in ("new_frame", "end_session"):
                if "stop_navigation" in self.context["tools"] or args:
                    raise ValueError("请先停止导航")
            else:
                if name not in self.context["tools"]:
                    raise ValueError("当前无法使用这个原语")
                validate(args, self.context["tools"][name]["schema"])
                json.dumps(args, allow_nan=False)
            intent = data.get("intent", "")
            if not isinstance(intent, str) or len(intent) > 200:
                raise ValueError("意图限 200 字")
            self.ticket = None
            self.phase, self.action = "执行中", name
            self.pending = (name, args, intent)

    async def request(self, messages, info):
        self.open_frame(messages, info)
        loop = self.loop
        drive = loop.runtime.task
        job = loop.planner.job
        try:
            while True:
                self.check_worker()
                with self.lock:
                    if self.pending:
                        name, args, intent = self.pending
                        self.pending = None
                        self.commands += 1
                        self.receipts.append(dict(round=loop.round, tool=name, arguments=args, intent=intent))
                        if name in ("new_frame", "end_session"):
                            self.ending = name == "end_session"
                            return ModelResponse(parts=[])
                        if name == "wait_for_event":
                            self.phase = "等待导航事件"
                            self.waiting = token_hex(16)
                        if intent:
                            args = dict(args, round_note=dict(intent=intent, progress=""))
                        return ModelResponse(parts=[ToolCallPart(name, args)])
                    if drive and drive.done():
                        return ModelResponse(parts=[ToolCallPart("wait_for_event", {})])
                    if job and job.task and job.task.done() and not drive:
                        # Collect on the episode loop. A request for more observations
                        # changes the available tools, including the job id.
                        return ModelResponse(parts=[])
                await asyncio.sleep(.05)
        finally:
            with self.lock:
                self.ticket = self.pending = None
                if not self.waiting and not self.action:
                    self.phase = "更新观测"

    def app(self):
        headers = {"Cache-Control": "no-store", "X-Frame-Options": "DENY"}

        def page(request):
            return FileResponse(Path(__file__).with_name("control.html"), headers=headers)

        def live(request):
            return JSONResponse(self.live(request.query_params.get("since")), headers=headers)

        def context(request):
            return JSONResponse(self.context, headers=headers)

        async def submit(request):
            origin = request.headers.get("origin")
            if (origin != f"http://{request.headers.get('host')}" or
                    request.headers.get("content-type") != "application/json"):
                return JSONResponse({"error": "需要本地控制页面"}, 403)
            try:
                self.submit(await request.json())
            except ValidationError as exc:
                return JSONResponse({"error": f"{exc.json_path}  {exc.message[:200]}"}, 422)
            except (ValueError, RuntimeError, OverflowError) as exc:
                return JSONResponse({"error": str(exc)}, 409)
            return JSONResponse({"accepted": True})

        app = Starlette(routes=[Route("/", page), Route("/live", live), Route("/frame", context),
                                Route("/command", submit, methods=["POST"])])
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
        return app
