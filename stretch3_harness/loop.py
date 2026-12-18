"""Multi-agent planning and dispatch for a single session."""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque

from pydantic_ai import BinaryContent
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from jsonschema import validate
from .prompts import OBSERVATION_TOOLS
from . import compact_context
from .vlm_settings import VlmRequestTimeout, bounded_request, request_settings, request_timeout


TOOL_CALL_REMINDER = (
    "Your previous response contained no tool call. You MUST return at least one actual "
    "tool call using a registered tool and its required arguments in this response. "
    "Text or JSON in a message alone will not execute a tool. If no motion is appropriate, "
    "use a relevant non-motion observation tool. Respect all stop and stay-still instructions."
)


ROUND_NOTE = dict(type="object", required=["progress", "intent"], additionalProperties=False,
                  properties=dict(progress=dict(type="string", maxLength=320),
                                  intent=dict(type="string", maxLength=200)))


def operator_calls(calls):
    """Read one batch note without changing the recorded response or executable schemas."""
    cleaned, note = [], {}
    for call in calls:
        try:
            args = call.args_as_dict()
        except (ValueError, AssertionError):
            # Let the planner report malformed calls through its normal validation.
            cleaned.append(call)
            continue
        if isinstance(args, dict) and "round_note" in args:
            args = args.copy()
            raw = args.pop("round_note")
            if isinstance(raw, dict):
                for key, spec in ROUND_NOTE["properties"].items():
                    value = raw.get(key)
                    if key not in note and isinstance(value, str) and value.strip():
                        note[key] = value.strip()[:spec["maxLength"]]
            call = ToolCallPart(call.tool_name, args, tool_call_id=call.tool_call_id)
        cleaned.append(call)
    return cleaned, note


def build_model_from_env(role=None, *, default=None):
    """Use RPent's provider resolution and disable SDK transport retries."""
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from rpent.planner.base import build_api_model

    prefix = f"VLM_{role.upper()}_" if role else None
    name, url, key = (os.getenv(prefix + field, "").strip() if prefix else ""
                      for field in ("MODEL", "BASE_URL", "API_KEY"))
    if not (name or url or key) and default is not None:
        return default
    name = name or os.getenv("VLM_MODEL", "").strip()
    if not name:
        raise ValueError("Set VLM_MODEL in the shell or gpu.env (see gpu.env.example).")
    url = url or os.getenv("VLM_BASE_URL")
    if key:
        # Per-role credentials must stay on their own client. Other requests
        # may be in flight and share the process environment.
        from pydantic_ai.models import infer_model
        from pydantic_ai.providers import infer_provider_class

        def provider(provider_name):
            if provider_name not in ("openai", "openai-chat", "openai-responses", "anthropic"):
                raise ValueError(f"{prefix}API_KEY supports OpenAI and Anthropic providers only")
            return infer_provider_class(provider_name)(api_key=key, base_url=url)

        model = infer_model(name, provider_factory=provider)
    else:
        model = build_api_model(name, url)
    if isinstance(model, (OpenAIChatModel, OpenAIResponsesModel, AnthropicModel)):
        model.client.max_retries = 0
    return model


class VlmLoop:
    """Route operator and wrist requests through one session runtime."""

    def __init__(self, model, snapshot, monitor, *, profile, planner, runtime=None, execute=None, max_tokens=None,
                 human_input=None, io_executor=None, pending_input=None):
        self.runtime = runtime
        self.execute = execute
        self.report = monitor.agents.report if monitor else lambda *a, **kw: None
        self.planner = planner
        self.io_executor = io_executor
        self.request_timeout_s = request_timeout()
        self.profile = profile
        self.model = model
        self.snapshot = snapshot
        self.monitor = monitor
        self.round = 0
        self.human_history = deque(maxlen=50)
        self.tool_history = []
        self.previous_observations = []
        self.previous_errors = []
        self.pending_input = pending_input
        self.human_input = human_input
        self.max_tokens = max_tokens
        self.model_settings = self._settings(model)
        self.parameters = self._parameters(profile.tools, self.model_settings, operator=True)

    def _settings(self, model, *, wrist=False):
        # Claude gateways may expose the same model through an OpenAI-compatible API.
        auto_tools = model.system == "anthropic" or model.model_name.rsplit("/", 1)[-1].startswith("claude-")
        settings = {"tool_choice": "auto" if auto_tools else "required"}
        if self.max_tokens is not None:
            settings["max_tokens"] = self.max_tokens
        return request_settings(model, settings, wrist=wrist)

    def _parameters(self, tools, settings, *, operator=False):
        def schema(spec):
            original = spec["schema"]
            if not operator:
                return original
            return dict(original, properties=dict(original.get("properties", {}), round_note=ROUND_NOTE))

        return ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name=name,
                    description=spec["description"],
                    parameters_json_schema=schema(spec),
                )
                for name, spec in tools.items()
            ],
            allow_text_output=settings["tool_choice"] == "auto",
        )

    def messages(self, current, human):
        """Build a request from allowed records; never replay tool-call messages."""
        text = current["text"]
        history = compact_context.history(self.tool_history)
        history_label = "recent results and older summary"
        transit = text.get("navigation_in_progress")
        state_label = "Departure state plus navigation progress" if transit else "Current robot state"
        content = [
            "Human task and updates " + json.dumps([*self.human_history, *human], ensure_ascii=False),
            f"{state_label} (round {self.round}):\n" +
            json.dumps(compact_context.robot_state(text), ensure_ascii=False, separators=(",", ":")),
        ]
        for label, image in {**current["images"], **current.get("overhead", {})}.items():
            source = "Current robot image"
            if transit:
                source = "Navigation sample" if label in current["images"] else "Departure map"
            content.extend(
                [
                    f"{source} (round {self.round}): {label}",
                    BinaryContent(data=image, media_type="image/png"),
                ]
            )
        for observation in self.previous_observations:
            observation_text = observation["text"]
            if not observation.get("late") and observation["tool"] in (
                    "back_project", "query_object", "refresh_map", "repair_object", "compare_object"):
                continue
            observation_text = compact_context.compact(observation_text)
            held = current["text"].get("held_observe", {})
            if (observation["tool"] == "observe3d" and (observation_text.get("hold") or
                    (held.get("hold") and observation_text.get("name") == held["name"]))):
                observation_text = {k: v for k, v in observation_text.items() if k != "points_xyz"}
            content.extend(
                [
                    f"Previous-round observation result (round {observation['round']}, "
                    f"tool {observation['tool']}; returned images are not current camera views):\n"
                    + json.dumps(observation_text, ensure_ascii=False),
                    *[
                        BinaryContent(data=image, media_type="image/png")
                        for image in observation["images"]
                    ],
                ]
            )
        if self.previous_errors:
            content.append(
                "Previous-round tool errors (feedback for this round only; "
                "remaining calls listed below were not executed):\n"
                + json.dumps(self.previous_errors, ensure_ascii=False)
            )
        content.append(
            f"Tool use history ({history_label}):\n"
            + json.dumps(history, ensure_ascii=False, separators=(",", ":"))
        )
        return [
            ModelRequest(
                parts=[SystemPromptPart(self.profile.system_prompt), UserPromptPart(content)]
            )
        ]

    async def _io(self, function, *args):
        if self.io_executor is None:
            return function(*args)
        return await asyncio.get_running_loop().run_in_executor(self.io_executor, function, *args)

    async def finish(self):
        await self.planner.close()
        if self.runtime:
            await self.runtime.drain(self)

    async def _request_plan(self, messages, *, model=None, tools=None, speculative=False):
        """Retry only the planner request, keeping this round's context and session."""
        operator = model is None
        model = self.model if operator else model
        settings = self.model_settings.copy() if operator else self._settings(model, wrist=True)
        parameters = (self.parameters if tools is None and operator else
                      self._parameters(self.profile.tools if tools is None else tools, settings, operator=operator))
        retries = 0
        while True:
            settings["parallel_tool_calls"] = True
            role = "outer" if operator else "inner"
            if speculative:
                response = await model.request(messages, settings, parameters)
                return response, [p for p in response.parts if isinstance(p, ToolCallPart)]
            response = await bounded_request(lambda: model.request(messages, settings, parameters),
                                             self.request_timeout_s, f"round {self.round} {role}")
            calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
            # Normalize alternate base calls before tool validation.
            available = self.profile.tools if tools is None else tools
            if "navigate_to" in available and "move_base" not in available:
                calls = [ToolCallPart("navigate_to", p.args, tool_call_id=p.tool_call_id)
                         if p.tool_name == "move_base" else p for p in calls]
            if calls:
                if operator:
                    calls, self.round_note = operator_calls(calls)
                return response, calls
            if not operator:
                # Let the virtual workspace explain invalid replies without losing the draft.
                return response, []
            retries += 1
            print(f"[round {self.round}] No tool call. Retrying VLM with reminder (retry {retries})", flush=True)
            if retries == 1:
                system, prompt = messages[0].parts
                messages = [ModelRequest(parts=[system, UserPromptPart([*prompt.content, TOOL_CALL_REMINDER])])]
            else:
                await asyncio.sleep(1)

    async def step(self, human):
        """Observe the robot, obtain a tool batch and execute it once."""
        self.round += 1
        self.round_note = {}
        print(f"[round {self.round}] Waiting for GPU map state", flush=True)
        self.report(self.round, "capture")
        current = await self.runtime.observe(self, human) if self.runtime else await self._io(self.snapshot)
        if self.human_input is not None:
            human = [*human, *self.human_input(self.round)]
        transit = current["text"].get("navigation_in_progress")
        if transit and human:
            await self.runtime.stop(interrupt=True)
            current = await self.runtime.observe(self, human)
            transit = None

        async def refresh(target=None):
            updated = await self._io(self.snapshot, *(() if target is None else (target,)))
            current.clear()
            current.update(updated)

        def messages():
            result = self.messages(current, human)
            self.previous_observations = []
            self.previous_errors = []
            return result

        print(f"[round {self.round}] Requesting VLM", flush=True)
        if getattr(self.planner, "wrist_search", False):
            self.planner.human_task = [*self.human_history, *([dict(round=self.round, human=human)] if human else [])]
        plan = self.planner.plan(self._request_plan, messages, current, self.round,
                                 new_input=bool(human), refresh=refresh)
        try:
            if transit:
                task = asyncio.create_task(plan)
                try:
                    while not task.done():
                        await asyncio.wait([task], timeout=.1)
                        if self.runtime.failed():
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                            response, calls = ModelResponse(parts=[]), []
                            break
                        if self.pending_input and self.pending_input():
                            task.cancel()
                            await self.runtime.stop(interrupt=True)
                            await asyncio.gather(task, return_exceptions=True)
                            response, calls = ModelResponse(parts=[]), []
                            break
                    else:
                        response, calls = task.result()
                finally:
                    if not task.done():
                        task.cancel()
            else:
                response, calls = await plan
        except VlmRequestTimeout as exc:
            self.previous_errors.append(dict(stage="planning", message=str(exc)))
            response, calls = ModelResponse(parts=[TextPart(str(exc))]), []
        else:
            print(f"[round {self.round}] VLM response received", flush=True)
        if self.pending_input and self.pending_input():
            if self.runtime:
                await self.runtime.stop(interrupt=True)
            await self.planner.cancel("Human input during planning")
            self.planner.review = None
            response, calls = ModelResponse(parts=[TextPart("New human input. Holding position.")]), []
        elif transit and self.runtime.failed():
            calls = []
            self.round_note = {}
            response = ModelResponse(parts=[TextPart("Drive stopped. Reassess from fresh measurements.")])
        narration = "\n".join(
            part.content for part in response.parts if isinstance(part, TextPart)
        )
        if narration.strip():
            print(narration, flush=True)
            if self.monitor:
                self.monitor.narration(narration, "idle")
        if human:
            self.human_history.append({"round": self.round, "human": human})

        selected = [p.tool_name for p in response.parts if isinstance(p, ToolCallPart)]
        entry = dict(round=self.round, calls=[], narration=narration, selected_tools=selected)
        if transit:
            entry["navigation_in_progress"] = transit
        if selected and self.round_note:
            entry["round_note"] = self.round_note
        if human:
            entry["human_input"] = list(human)
        self.tool_history.append(entry)
        self.report(self.round, "decision", narration=narration, tools=selected, round_note=entry.get("round_note"),
                    requested=[p.args for p in response.parts if isinstance(p, ToolCallPart)])
        if transit and not calls:
            self.runtime.wait = {}
        if len(calls) == 1 and calls[0].tool_name in ("wait_for_event", "stop_navigation"):
            name, args = calls[0].tool_name, calls[0].args_as_dict()
            entry["calls"].append(dict(tool=name, arguments=args, status="executed"))
            if name == "wait_for_event":
                self.report(self.round, "waiting", reason="navigation")
                self.runtime.wait = transit if args.get("on_progress") else {}
            else:
                await self.runtime.stop()
            return
        await self._execute_batch(entry, calls, current, refresh)

    async def _execute_batch(self, entry, calls, current, refresh):
        motion_requested = False
        records = entry["calls"]
        for index, call in enumerate(calls):
            arguments = call.args
            record = {"tool": call.tool_name, "arguments": arguments}
            records.append(record)
            stage = "validation"
            try:
                arguments = call.args_as_dict()
                record["arguments"] = arguments
                validate(arguments, self.profile.tools[call.tool_name]["schema"])
                is_motion = call.tool_name not in OBSERVATION_TOOLS and call.tool_name != "graspgenx_pick"
                if is_motion:
                    motion_requested = True
                print(
                    f"[round {self.round}] Executing {call.tool_name}: {json.dumps(arguments, ensure_ascii=False)}",
                    flush=True,
                )
                stage = "execution"
                self.report(self.round, "started", tool=call.tool_name, arguments=arguments)
                if self.runtime and self.runtime.task and (
                        call.tool_name not in ("query_object", "observe3d") or "hold" in arguments):
                    raise ValueError("Only independent map reads are available while navigating.")
                if call.tool_name == "navigate_to" and self.runtime:
                    self.runtime.start(self.round, record, current)
                    await asyncio.sleep(0)
                    continue
                result = await self._io(self.execute, call.tool_name, arguments)
            except Exception as error:
                message = getattr(error, "message", None) or str(error)
                record.update(status="error", stage=stage, error_type=type(error).__name__,
                              message=message[:300])
                error_record = {
                    "round": self.round,
                    "tool": call.tool_name,
                    "arguments": arguments,
                    "error": {"type": type(error).__name__, "message": str(error)},
                    "not_executed": [
                        {"tool": pending.tool_name, "arguments": pending.args}
                        for pending in calls[index + 1:]
                    ],
                }
                self.previous_errors.append(error_record)
                print(
                    f"[round {self.round}] Tool error; continuing next round: "
                    + json.dumps(error_record, ensure_ascii=False),
                    flush=True,
                )
                skip_reason = f"error in call {index + 1} ({call.tool_name})"
                break
            if call.tool_name == "observe3d":
                # The recorder already saved the cloud. Keep the monitor readable.
                result = dict(result, text=compact_context.compact(result["text"]))
            if self.planner.ahead and call.tool_name == "birdseye":
                self.planner.ahead.remember_map(self.round, result)
            summary = result["text"]
            if call.tool_name == "graspgenx_pick":
                summary = {k: v for k, v in summary.items()
                           if k in ("name", "status", "candidate_count", "rank", "reference_status")}
            print(
                f"{call.tool_name}: {json.dumps(summary, ensure_ascii=False)}",
                flush=True,
            )
            record["status"] = "executed"
            outcome = {key: result["text"][key] for key in ("target_reached", "arrived", "status", "updated")
                       if key in result["text"]}
            if call.tool_name == "scan_360":
                outcome = result["text"]
            if call.tool_name == "sam3":
                outcome["objects"] = [{k: obj[k] for k in ("name", "center", "point_count") if k in obj}
                                      for obj in result["text"].get("objects", []) if obj.get("point_count")]
            if call.tool_name == "observe3d" and self.planner.job:
                outcome = {k: result["text"][k] for k in ("center", "point_count", "bounds_m", "percentiles_5_95_m")
                           if k in result["text"]}
            if outcome:
                record["outcome"] = outcome
            if call.tool_name == "back_project":
                record["outcome"] = result["text"]
            if call.tool_name in ("refresh_map", "query_object", "compare_object", "repair_object"):
                record["outcome"] = result["text"]
            if call.tool_name == "move_gripper":
                path = result["text"]
                record["outcome"] = path
                if path.get("target_reached") is False:
                    if path["status"] in {"ik_failed", "invalid_step"}:
                        record.update(status="error", stage="execution")
                    skip_reason = f"move_gripper stopped at waypoint {path['failed_waypoint']}: {path['status']}"
                    break
            if call.tool_name == "graspgenx_pick":
                record["outcome"] = result["text"]
                if ("lift_m" in arguments and result["text"].get("status") == "plan_ready"
                        and not (self.pending_input and self.pending_input())):
                    motion = await self.planner.pickup(arguments, result["text"], current, self.round,
                                                       refresh, self.pending_input)
                    if motion:
                        # The planning tool is always last. Run the selected path through
                        # the normal executor, history and carried-object tracking.
                        calls.append(motion)
                        continue
                    record["outcome"] = dict(result["text"], pickup="not_dispatched", reason=self.planner.notice)
                skip_reason = "Review the returned grasp plan in the next round before issuing motion"
                break
            if call.tool_name in OBSERVATION_TOOLS:
                self.previous_observations.append(
                    {"round": self.round, "tool": call.tool_name, **result}
                )
                if result["text"].get("status") == "name_conflict":
                    result["text"]["not_executed"] = [pending.tool_name for pending in calls[index + 1:]]
                    skip_reason = "sam3 name_conflict"
                    break
                if (call.tool_name == "sam3" and calls[-1].tool_name == "graspgenx_pick"
                        and calls[-1].args_as_dict()["name"] == arguments["name"]
                        and arguments["name"] not in {obj["name"] for obj in result["text"].get("objects", [])}):
                    skip_reason = "SAM3 did not match the requested pickup target. Check returned instance names."
                    break
        for pending in calls[len(records):]:
            records.append({"tool": pending.tool_name, "arguments": pending.args,
                            "status": "not_executed", "reason": skip_reason})
        if self.planner.review:
            entry["planner_review"] = self.planner.review
        self.planner.record_round(entry)
        for record in records:
            if record["status"] != "running":
                outcome = record.get("outcome", {})
                self.report(self.round, "returned", tool=record["tool"], status=record["status"],
                            result=record.get("message") or record.get("reason") or {
                                key: outcome[key] for key in ("status", "target_reached", "reason", "center",
                                                             "point_xyz", "completed", "views_mapped") if key in outcome})
        if motion_requested:
            # Pixel-tool overlays use this round's opening camera frame even
            # when requested after a motion in the same batch.
            for observation in self.previous_observations:
                if observation["tool"] in ("sam3", "back_project"):
                    observation["images"] = []
        print(f"[round {self.round}] Complete", flush=True)
