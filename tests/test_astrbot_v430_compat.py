from __future__ import annotations

import base64
import importlib
import io
import json
import logging
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image


class _FakeTool:
    name: str = "send_message_to_user"

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    async def call(self, context, **kwargs):
        return "Message sent"

    def __class_getitem__(cls, _item):
        return cls


class _FakeToolSet:
    def __init__(self, tools=None):
        self.tools = list(tools or [])

    def add_tool(self, tool):
        self.tools = [item for item in self.tools if item.name != tool.name]
        self.tools.append(tool)

    def get_tool(self, name: str):
        return next((item for item in self.tools if item.name == name), None)

    def get_light_tool_set(self):
        return _FakeToolSet(
            [SimpleNamespace(name=tool.name, kind="light") for tool in self.tools]
        )

    def get_param_only_tool_set(self):
        return _FakeToolSet(
            [SimpleNamespace(name=tool.name, kind="param") for tool in self.tools]
        )


@dataclass
class _FakeProviderRequest:
    conversation: object = None
    contexts: list = field(default_factory=list)
    system_prompt: str = ""
    prompt: str = ""
    func_tool: object = None
    extra_user_content_parts: list = field(default_factory=list)
    image_urls: list = field(default_factory=list)


class _FakeMessageChain:
    def __init__(self):
        self.chain = []

    def message(self, text: str):
        self.chain.append(("plain", text))
        return self

    def file_image(self, path: str):
        self.chain.append(("image", path))
        return self

    def get_plain_text(self) -> str:
        return "".join(text for kind, text in self.chain if kind == "plain")


def _build_v430_astrbot_stubs(root: Path, namespace: str) -> dict[str, types.ModuleType]:
    """Construct isolated AstrBot 4.30 module stubs for unit testing."""
    modules: dict[str, types.ModuleType] = {}
    for suffix in (
        "",
        "adapter",
        "core",
        "core.adapters",
        "core.api",
        "core.audit",
        "core.config",
        "core.formatting",
        "core.generation",
        "core.llm",
        "core.page",
        "core.shared",
        "core.tasks",
    ):
        name = f"{namespace}.{suffix}" if suffix else namespace
        module = types.ModuleType(name)
        module.__path__ = [str(root.joinpath(*suffix.split(".")))]
        modules[name] = module

    def ensure_pkg(name: str) -> types.ModuleType:
        mod = modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = []
            modules[name] = mod
        return mod

    for pkg in (
        "astrbot",
        "astrbot.api",
        "astrbot.core",
        "astrbot.core.agent",
        "astrbot.core.astr_agent_runtime",
        "astrbot.core.astr_agent_runtime.main_agent",
        "astrbot.core.astr_agent_runtime.tools",
        "astrbot.core.config",
        "astrbot.core.db",
        "astrbot.core.platform",
        "astrbot.core.provider",
        "astrbot.core.utils",
    ):
        ensure_pkg(pkg)

    modules["astrbot.api"].logger = logging.getLogger(__name__)

    api_event = types.ModuleType("astrbot.api.event")
    api_event.AstrMessageEvent = object
    api_event.MessageChain = _FakeMessageChain
    modules["astrbot.api.event"] = api_event

    api_star = types.ModuleType("astrbot.api.star")
    api_star.Context = object
    modules["astrbot.api.star"] = api_star

    api_web = types.ModuleType("astrbot.api.web")
    api_web.PluginUploadFile = object
    api_web.request = SimpleNamespace(query={}, username="admin")
    api_web.json_response = lambda data, status_code=200: SimpleNamespace(
        body=json.dumps(data).encode("utf-8"), status_code=status_code
    )
    api_web.error_response = lambda message, status_code=400, data=None: SimpleNamespace(
        body=json.dumps({"status": "error", "message": message, "data": data}).encode(
            "utf-8"
        ),
        status_code=status_code,
    )
    api_web.file_response = lambda path, filename=None: SimpleNamespace(
        path=path, filename=filename
    )
    modules["astrbot.api.web"] = api_web

    modules["astrbot.api.message_components"] = types.ModuleType(
        "astrbot.api.message_components"
    )

    msg_mod = types.ModuleType("astrbot.core.agent.message")
    msg_mod.TextPart = lambda text: SimpleNamespace(text=text)
    modules["astrbot.core.agent.message"] = msg_mod

    run_ctx_mod = types.ModuleType("astrbot.core.agent.run_context")
    run_ctx_mod.ContextWrapper = _FakeTool
    modules["astrbot.core.agent.run_context"] = run_ctx_mod

    tool_mod = types.ModuleType("astrbot.core.agent.tool")
    tool_mod.FunctionTool = _FakeTool
    tool_mod.ToolExecResult = str
    tool_mod.ToolSet = _FakeToolSet
    modules["astrbot.core.agent.tool"] = tool_mod

    agent_ctx_mod = types.ModuleType("astrbot.core.astr_agent_context")
    agent_ctx_mod.AstrAgentContext = object
    modules["astrbot.core.astr_agent_context"] = agent_ctx_mod

    v430_msg_tools = types.ModuleType(
        "astrbot.core.astr_agent_runtime.tools.message_tools"
    )
    v430_msg_tools.SendMessageToUserTool = _FakeTool
    modules[v430_msg_tools.__name__] = v430_msg_tools

    cfg_mod = types.ModuleType("astrbot.core.config.astrbot_config")
    cfg_mod.AstrBotConfig = dict
    modules[cfg_mod.__name__] = cfg_mod

    db_po = types.ModuleType("astrbot.core.db.po")
    db_po.Conversation = object
    modules[db_po.__name__] = db_po

    msg_session = types.ModuleType("astrbot.core.platform.message_session")

    class _FakeMessageSession:
        def __init__(self, platform_id: str, message_type: str, session_id: str):
            self.platform_id = platform_id
            self.message_type = message_type
            self.session_id = session_id

        @classmethod
        def from_str(cls, origin: str):
            parts = origin.split(":", 2)
            return cls(parts[0], parts[1], parts[2])

    msg_session.MessageSession = _FakeMessageSession
    modules[msg_session.__name__] = msg_session

    msg_type = types.ModuleType("astrbot.core.platform.message_type")
    msg_type.MessageType = SimpleNamespace(
        GROUP_MESSAGE="GroupMessage", FRIEND_MESSAGE="FriendMessage"
    )
    modules[msg_type.__name__] = msg_type

    entities = types.ModuleType("astrbot.core.provider.entities")
    entities.LLMResponse = object
    entities.ProviderRequest = _FakeProviderRequest
    modules[entities.__name__] = entities

    provider_mod = types.ModuleType("astrbot.core.provider.provider")
    provider_mod.Provider = object
    modules[provider_mod.__name__] = provider_mod

    path_mod = types.ModuleType("astrbot.core.utils.astrbot_path")
    path_mod.get_astrbot_workspaces_path = lambda: str(root)
    path_mod.get_astrbot_plugin_data_path = lambda: str(root)
    modules[path_mod.__name__] = path_mod

    io_mod = types.ModuleType("astrbot.core.utils.io")
    io_mod.download_image_by_url = AsyncMock()
    modules[io_mod.__name__] = io_mod

    # AstrBot 4.30 wakeup runtime modules.
    agent_input_mod = types.ModuleType("astrbot.core.agent_input")
    agent_input_mod.prepare_agent_input = AsyncMock()
    modules[agent_input_mod.__name__] = agent_input_mod

    builder_mod = types.ModuleType("astrbot.core.astr_agent_runtime.main_agent.builder")
    builder_mod.build_main_agent = AsyncMock()
    modules[builder_mod.__name__] = builder_mod

    config_mod = types.ModuleType("astrbot.core.astr_agent_runtime.main_agent.config")

    @dataclass
    class _FakeBuildConfig:
        provider_settings: dict = field(default_factory=dict)
        streaming_response: bool = True
        enable_message_delivery: bool = False
        validate_provider_endpoint: bool = False

        @classmethod
        def from_config(cls, cfg: dict):
            return cls(provider_settings=dict(cfg.get("provider_settings") or {}))

    config_mod.MainAgentBuildConfig = _FakeBuildConfig
    modules[config_mod.__name__] = config_mod

    persona_mod = types.ModuleType("astrbot.core.astr_agent_runtime.main_agent.persona")
    persona_mod.apply_persona = AsyncMock()
    modules[persona_mod.__name__] = persona_mod

    wakeup_mod = types.ModuleType("astrbot.core.platform.agent_wakeup_event")

    class _FakeWakeupEvent:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.extras = {}
            self.message_obj = SimpleNamespace(
                sender=SimpleNamespace(user_id="", nickname=""),
                self_id="",
                group_id="",
            )

        def set_extra(self, key: str, value):
            self.extras[key] = value

        def is_stopped(self) -> bool:
            return False

    wakeup_mod.AgentWakeupEvent = _FakeWakeupEvent
    modules[wakeup_mod.__name__] = wakeup_mod

    active_reg = types.ModuleType("astrbot.core.utils.active_event_registry")
    active_reg.active_event_registry = SimpleNamespace(
        register_agent_stop_callback=MagicMock(),
        unregister_agent_stop_callback=MagicMock(),
    )
    modules[active_reg.__name__] = active_reg

    class _NoopLock:
        async def __aenter__(self):
            return None

        async def __aexit__(self, exc_type, exc, tb):
            return False

    lock_mod = types.ModuleType("astrbot.core.utils.session_lock")
    lock_mod.session_lock_manager = SimpleNamespace(
        acquire_lock=lambda _origin: _NoopLock()
    )
    modules[lock_mod.__name__] = lock_mod

    return modules


class AstrBotV430CompatTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        namespace = "_astrbot_v430_compat_test_plugin"
        self.modules = _build_v430_astrbot_stubs(root, namespace)
        with patch.dict(sys.modules, self.modules):
            self.result_handler_mod = importlib.import_module(
                f"{namespace}.core.llm.result_handler"
            )
            self.tools_mod = importlib.import_module(f"{namespace}.core.llm.tools")
            self.safety_mod = importlib.import_module(f"{namespace}.core.audit.safety")
            self.page_api_mod = importlib.import_module(f"{namespace}.core.page.api")
            self.task_models_mod = importlib.import_module(
                f"{namespace}.core.tasks.models"
            )

    def test_delivery_tool_prefers_v430_runtime_message_tool_path(self):
        """DeliverySendMessageToUserTool should resolve AstrBot 4.30's module path first."""
        expected_base = self.modules[
            "astrbot.core.astr_agent_runtime.tools.message_tools"
        ].SendMessageToUserTool
        self.assertTrue(
            issubclass(self.tools_mod.DeliverySendMessageToUserTool, expected_base)
        )

    async def test_v430_wakeup_replaces_send_tool_in_skills_like_mode(self):
        """skills_like mode must swap send_message_to_user in _skill_like_raw_tool_set."""
        origin = "aiocqhttp:GroupMessage:123456"
        record = self.task_models_mod.GenerationTaskRecord(
            task_id="task-skills-like",
            source="LLM工具",
            unified_msg_origin=origin,
            prompt="a cat",
            prompt_summary="a cat",
            reference_image_count=0,
            requested_count=1,
            aspect_ratio="1:1",
            resolution="1K",
            status=self.task_models_mod.GenerationTaskStatus.SUCCEEDED,
            result_count=1,
            result_paths=["/tmp/generated.png"],
            sender_id="user-42",
        )

        platform = MagicMock()
        platform.meta.return_value = SimpleNamespace(name="aiocqhttp", id="aiocqhttp")

        conversation = SimpleNamespace(cid="conv-1", user_id=origin, history="[]")
        writer = SimpleNamespace(append_message=AsyncMock())
        conv_mgr = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="conv-1"),
            get_conversation=AsyncMock(return_value=conversation),
            create_event_writer=AsyncMock(return_value=writer),
        )
        provider = SimpleNamespace(provider_config={"modalities": ["text", "image"]})

        context = SimpleNamespace(
            agent=SimpleNamespace(run_turn=AsyncMock()),
            get_platform_inst=MagicMock(return_value=platform),
            conversation_manager=conv_mgr,
            get_using_provider_async=AsyncMock(return_value=provider),
            get_config=MagicMock(return_value={}),
        )
        image_processor = SimpleNamespace(
            ensure_delivery_paths=lambda paths: list(paths)
        )
        handler = self.result_handler_mod.LLMResultHandler(
            context=context,
            config_manager=MagicMock(),
            task_manager=MagicMock(),
            image_processor=image_processor,
            create_background_task=MagicMock(),
        )

        source_event = MagicMock()
        source_event.unified_msg_origin = origin
        source_event.role = "member"
        source_event.agent_session = SimpleNamespace(session_id="conv-1")
        source_event.get_sender_id.return_value = "user-42"
        source_event.get_sender_name.return_value = "Alice"
        source_event.get_self_id.return_value = "bot-1"
        source_event.get_group_id.return_value = "123456"
        source_event.get_extra.return_value = None

        raw_tools = _FakeToolSet(tools=[_FakeTool()])
        built_request = _FakeProviderRequest(func_tool=raw_tools.get_light_tool_set())
        runner = SimpleNamespace(
            _skill_like_raw_tool_set=raw_tools,
            _tool_schema_param_set=raw_tools.get_param_only_tool_set(),
            run_context=SimpleNamespace(context=SimpleNamespace(permissions=None)),
            request_stop=MagicMock(),
            was_aborted=MagicMock(return_value=False),
        )
        build_result = SimpleNamespace(
            agent_runner=runner,
            provider_request=built_request,
        )
        admitted = SimpleNamespace(
            plugin_tools=_FakeToolSet(),
            plugin_skills=[],
            permissions="perms",
        )

        self.modules["astrbot.core.agent_input"].prepare_agent_input = AsyncMock(
            return_value=admitted
        )
        self.modules[
            "astrbot.core.astr_agent_runtime.main_agent.persona"
        ].apply_persona = AsyncMock()
        self.modules[
            "astrbot.core.astr_agent_runtime.main_agent.builder"
        ].build_main_agent = AsyncMock(return_value=build_result)

        with (
            patch.dict(sys.modules, self.modules),
            patch.object(handler, "_deliver_result", AsyncMock()) as deliver_mock,
        ):
            await handler._run_generation_result_agent(
                record, source_event=source_event
            )

        deliver_mock.assert_awaited_once()
        swapped_tool = runner._skill_like_raw_tool_set.get_tool("send_message_to_user")
        self.assertIsInstance(
            swapped_tool, self.tools_mod.DeliverySendMessageToUserTool
        )
        self.assertIsNotNone(built_request.func_tool.get_tool("send_message_to_user"))
        self.assertIsNotNone(
            runner._tool_schema_param_set.get_tool("send_message_to_user")
        )
        self.assertEqual(runner.run_context.context.permissions, "perms")
        writer.append_message.assert_awaited_once()

    async def test_failed_audit_blocked_paths_are_never_exposed_or_sent(self):
        """Audit-blocked paths kept on failed tasks must never leak to AI or fallback."""
        record = self.task_models_mod.GenerationTaskRecord(
            task_id="task-blocked",
            source="LLM工具",
            unified_msg_origin="aiocqhttp:GroupMessage:123456",
            prompt="blocked prompt",
            prompt_summary="blocked prompt",
            reference_image_count=0,
            requested_count=1,
            aspect_ratio="1:1",
            resolution="1K",
            status=self.task_models_mod.GenerationTaskStatus.FAILED,
            error="图片内容审核未通过: nsfw",
            result_count=1,
            result_paths=["/tmp/blocked.png"],
        )
        context = SimpleNamespace(send_message=AsyncMock(return_value=True))
        task_manager = MagicMock()
        image_processor = SimpleNamespace(
            ensure_delivery_paths=lambda paths: list(paths)
        )
        handler = self.result_handler_mod.LLMResultHandler(
            context=context,
            config_manager=MagicMock(),
            task_manager=task_manager,
            image_processor=image_processor,
            create_background_task=MagicMock(),
        )
        provider = SimpleNamespace(provider_config={"modalities": ["text", "image"]})

        req, tool, delivery_paths = handler._build_result_request(
            record, provider, None
        )
        self.assertEqual(delivery_paths, [])
        self.assertEqual(req.image_urls, [])
        self.assertEqual(tool.result_paths_by_reference, {})

        await handler._send_fallback(record, reason="wakeup failed")
        context.send_message.assert_awaited_once()
        sent_chain = context.send_message.await_args.args[1]
        self.assertFalse(any(kind == "image" for kind, _ in sent_chain.chain))
        task_manager.mark_generation_task_delivered.assert_called_once_with(
            "task-blocked", paths=[]
        )

    async def test_safety_auditor_prefers_async_using_provider_in_v430(self):
        """SafetyAuditor should prefer get_using_provider_async when available."""
        provider = SimpleNamespace(
            text_chat=AsyncMock(
                return_value=SimpleNamespace(
                    completion_text='{"allow": true, "reason": "ok"}'
                )
            )
        )
        context = SimpleNamespace(
            get_provider_by_id=MagicMock(return_value=None),
            get_using_provider_async=AsyncMock(return_value=provider),
            get_using_provider=MagicMock(
                side_effect=AssertionError("deprecated sync getter should not be called")
            ),
        )
        auditor = self.safety_mod.SafetyAuditor(context, MagicMock())
        allowed, reason = await auditor._audit_with_model(
            unified_msg_origin="aiocqhttp:GroupMessage:1",
            review_prompt="review",
            provider_id="",
            max_retry_attempts=1,
            image_urls=None,
        )
        self.assertTrue(allowed)
        self.assertEqual(reason, "ok")
        context.get_using_provider_async.assert_awaited_once_with(
            "aiocqhttp:GroupMessage:1"
        )

    async def test_page_preview_preserves_animated_gif_frames(self):
        """Animated GIF previews should preserve original GIF bytes instead of flattening."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            gif_path = root / "anim.gif"
            frame1 = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
            frame2 = Image.new("RGBA", (32, 32), (0, 0, 255, 255))
            frame1.save(
                gif_path,
                format="GIF",
                save_all=True,
                append_images=[frame2],
                duration=100,
                loop=0,
            )
            original_bytes = gif_path.read_bytes()

            record = self.task_models_mod.GenerationTaskRecord(
                task_id="task-gif",
                source="Page",
                unified_msg_origin="webui:admin",
                prompt="animated cat",
                prompt_summary="animated cat",
                reference_image_count=0,
                requested_count=1,
                aspect_ratio="1:1",
                resolution="1K",
                status=self.task_models_mod.GenerationTaskStatus.SUCCEEDED,
                result_count=1,
                result_paths=[str(gif_path)],
            )
            plugin = SimpleNamespace(
                task_manager=SimpleNamespace(get_generation_task=lambda _: record),
                image_temp_dir=root,
                persisted_image_dir=root,
                astrbot_temp_dir=root,
            )
            api = self.page_api_mod.ImageGenerationPageAPI(plugin)
            response = await api.page_preview_task_image("task-gif", "1")
            payload = json.loads(response.body.decode("utf-8"))
            self.assertEqual(payload["mime_type"], "image/gif")
            prefix = "data:image/gif;base64,"
            self.assertTrue(payload["data_url"].startswith(prefix))
            decoded = base64.b64decode(payload["data_url"][len(prefix) :])
            self.assertEqual(decoded, original_bytes)
            with Image.open(io.BytesIO(decoded)) as preview_img:
                self.assertTrue(getattr(preview_img, "is_animated", False))


if __name__ == "__main__":
    unittest.main()
