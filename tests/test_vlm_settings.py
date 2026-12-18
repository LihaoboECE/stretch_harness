"""Verify the final HTTP bodies without contacting a model service."""

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from stretch_benchmark.dual_agent import outer_profile

from stretch3_harness.loop import VlmLoop, build_model_from_env
from stretch3_harness.vlm_settings import bounded_request, request_settings, request_timeout


QWEN = "Qwen/Qwen4-35B-A3B-FP8"
CONFIG = dict(VLM_REASONING_EFFORT="low", VLM_MAX_TOKENS="16384")


class VlmSettingsTest(unittest.IsolatedAsyncioTestCase):
    def test_role_clients_default_and_separate_credentials(self):
        env = dict(VLM_MODEL="openai-chat:gpt-4o", VLM_BASE_URL="https://outer.invalid/v1",
                   OPENAI_API_KEY="outer-test", VLM_NAVIGATION_MODEL="openai-chat:" + QWEN,
                   VLM_NAVIGATION_BASE_URL="https://nav.invalid/v1", VLM_NAVIGATION_API_KEY="nav-test")
        with patch.dict(os.environ, env, clear=True):
            outer = build_model_from_env()
            self.assertIs(build_model_from_env("wrist", default=outer), outer)
            nav = build_model_from_env("navigation", default=outer)
            os.environ["VLM_WRIST_MODEL"] = "openai-chat:wrist-test"
            wrist = build_model_from_env("wrist", default=outer)
            self.assertEqual([m.model_name for m in (outer, nav, wrist)], ["gpt-4o", QWEN, "wrist-test"])
            self.assertEqual(nav.client.base_url.host, "nav.invalid")
            self.assertEqual(nav.client.api_key, "nav-test")
            self.assertEqual(wrist.client.base_url.host, "outer.invalid")
            self.assertEqual(wrist.client.api_key, outer.client.api_key)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "outer-test")
            self.assertEqual(nav.client.max_retries, 0)

    async def test_delegates_use_their_own_reasoning_and_tool_settings(self):
        with patch.dict(os.environ, CONFIG, clear=True):
            outer = SimpleNamespace(system="openai", model_name="gpt-6.2-sol")
            loop = VlmLoop(outer, None, None, profile=outer_profile(), planner=Mock(), runtime=Mock())
            from pydantic_ai.messages import ToolCallPart
            reply = SimpleNamespace(parts=[ToolCallPart("report_blocked", {"reason":"test"})])
            nav = SimpleNamespace(system="openai", model_name=QWEN, request=AsyncMock(return_value=reply))
            wrist = SimpleNamespace(system="anthropic", model_name="claude-test", request=AsyncMock(return_value=reply))
            for model in (nav, wrist):
                await loop._request_plan([], model=model, tools={})
                settings, params = model.request.await_args.args[1:]
                self.assertNotIn("openai_reasoning_effort", settings)
                self.assertEqual(params.allow_text_output, model is wrist)
            self.assertIn("extra_body", nav.request.await_args.args[1])
            self.assertEqual(wrist.request.await_args.args[1]["thinking"], "low")
            self.assertEqual(loop.model_settings["openai_reasoning_effort"], "low")

    async def test_wrist_effort_isolated_even_for_shared_client(self):
        from pydantic_ai.messages import ToolCallPart
        with patch.dict(os.environ, dict(VLM_REASONING_EFFORT="high", VLM_WRIST_REASONING_EFFORT="low"), clear=True):
            response = SimpleNamespace(parts=[ToolCallPart("inspect", {})])
            model = SimpleNamespace(system="openai", model_name="gpt-test", request=AsyncMock(return_value=response))
            loop = VlmLoop(model, None, None, profile=outer_profile(), planner=Mock(), runtime=Mock())
            await loop._request_plan([], model=model, tools={})
            await loop._request_plan([])
            self.assertEqual([call.args[1]["openai_reasoning_effort"] for call in model.request.await_args_list],
                             ["low", "high"])
            self.assertIsNone(loop.request_timeout_s)

    def test_no_implicit_planner_timeout(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(request_timeout())

    async def test_timeout_settings_and_transport_retry(self):
        with patch.dict(os.environ, {"VLM_REQUEST_TIMEOUT_S": "2.5"}):
            self.assertEqual(request_timeout(), 2.5)
            for value in ("0", "-1", "nan", "inf", "fast"):
                os.environ["VLM_REQUEST_TIMEOUT_S"] = value
                with self.assertRaisesRegex(ValueError, "VLM_REQUEST_TIMEOUT_S"):
                    request_timeout()
        failure = RuntimeError("provider timeout")
        failure.__cause__ = httpx.ReadTimeout("delayed")
        request = AsyncMock(side_effect=[failure, "ok"])
        self.assertEqual(await bounded_request(request, 1, "test"), "ok")
        self.assertEqual(request.await_count, 2)
        request = AsyncMock(side_effect=ValueError("invalid request"))
        with self.assertRaises(ValueError):
            await bounded_request(request, 1, "test")
        request.assert_awaited_once()

    def test_reasoning_does_not_mutate_nested_settings(self):
        model = SimpleNamespace(system="openai", model_name=QWEN)
        base = {"extra_body": {"chat_template_kwargs": {"preserve_thinking": True}, "other": 5}}
        with patch.dict(os.environ, dict(VLM_REASONING_EFFORT="low"), clear=True):
            planner = request_settings(model, base)
            self.assertEqual(planner["extra_body"], {"chat_template_kwargs": {
                "preserve_thinking": True, "reasoning_effort": "low"}, "other": 5})
            self.assertNotIn("reasoning_effort", base["extra_body"]["chat_template_kwargs"])
            self.assertEqual(planner["max_tokens"], 4096)

    def test_other_backends_and_explicit_max_tokens(self):
        with patch.dict(os.environ, CONFIG):
            for system, name, expected in [
                ("openai", "gpt-6.2-sol", {"openai_reasoning_effort": "low"}),
                ("openai", "gpt-4o", {}),
                ("anthropic", "claude-sonnet", {"thinking": "low"}),
            ]:
                model = SimpleNamespace(system=system, model_name=name)
                settings = VlmLoop(model, None, None, profile=outer_profile(), planner=Mock(), runtime=Mock(), max_tokens=8000).model_settings
                self.assertEqual(settings, dict(expected, max_tokens=8000, tool_choice=settings["tool_choice"]))

    def test_invalid_settings_identify_variable(self):
        model = SimpleNamespace(system="openai", model_name=QWEN)
        for key, value in (("VLM_MAX_TOKENS", "0"), ("VLM_MAX_TOKENS", "abc"),
                           ("VLM_REASONING_EFFORT", "medium")):
            with patch.dict(os.environ, {key: value}, clear=True), self.assertRaisesRegex(ValueError, key):
                request_settings(model, {})

    async def test_dual_planner_accepts_multiple_calls_over_http(self):
        def respond(request):
            body = json.loads(request.content)
            self.assertTrue(body["parallel_tool_calls"])
            schema = next(t["function"]["parameters"] for t in body["tools"]
                          if t["function"]["name"] == "query_object")
            self.assertIn("round_note", schema["properties"])
            raw = json.dumps(dict(round_note=dict(progress="Looking", intent="Find cup")))
            calls = [dict(id=f"call_{i}", type="function",
                          function=dict(name=name, arguments=raw if i == 0 else "{}"))
                     for i, name in enumerate(("birdseye", "query_object"))]
            return httpx.Response(200, json=dict(id="local", model=QWEN, created=1, object="chat.completion",
                choices=[dict(index=0, message=dict(role="assistant", tool_calls=calls),
                              finish_reason="tool_calls")]))

        with patch.dict(os.environ, CONFIG):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                client = AsyncOpenAI(api_key="offline", base_url="https://offline.invalid/v1", http_client=http)
                backend = OpenAIChatModel(QWEN, provider=OpenAIProvider(openai_client=client))
                loop = VlmLoop(backend, None, None, profile=outer_profile(), planner=Mock(), runtime=Mock())
                messages = loop.messages(dict(text={}, images={}), ["Inspect the table"])
                _, calls = await loop._request_plan(messages)
                self.assertEqual([c.tool_name for c in calls], ["birdseye", "query_object"])
                self.assertEqual(loop.round_note["intent"], "Find cup")
                self.assertEqual(calls[0].args_as_dict(), {})
                self.assertNotIn("parallel_tool_calls", loop.model_settings)
