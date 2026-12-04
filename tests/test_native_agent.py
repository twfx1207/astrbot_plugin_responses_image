"""Exercise native child execution and delivery with the real AstrBot scheduler."""

import asyncio
import base64
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from astrbot.core.agent.config import StoredAgentConfig
from astrbot.core.agent.config_store import AgentConfigStore
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runtime import AgentSessionRef
from astrbot.core.astr_agent_runtime import AstrAgentRuntime
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.astr_agent_runtime.main_agent.subagent import begin_main_agent
from astrbot.core.astr_agent_runtime.subagents.service import SubAgentService
from astrbot.core.astr_agent_runtime.subagents.store import SubAgentStore
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.message.components import Plain
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.provider.entities import LLMResponse
from astrbot.core.provider.provider import Provider
from astrbot.core.star.context import Context
from mcp.types import ImageContent
from test_control import background_env as background_env
from test_control import control_env as control_env


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "draw",
        "repeat",
        "no_tool",
        "disabled",
        "unload",
        "configured",
        "unlisted",
        "foreign",
    ],
)
async def test_native_drawing_lifecycle(background_env, tmp_path, mode):
    env = background_env
    env.plugin.config["sub_agents_enabled"] = True
    message = AstrBotMessage()
    message.type = MessageType.FRIEND_MESSAGE
    message.self_id = "bot"
    message.sender = MessageMember(user_id="alice", nickname="Alice")
    message.message = [Plain("Draw a blue bird.")]
    event = AstrMessageEvent("Draw a blue bird.", message, env.meta, "alice")
    event.plugins_name = ["astrbot_plugin_responses_image"]
    context = MagicMock(spec=Context)
    context.conversation_manager = env.context.conversation_manager
    config = {
        "agent": {
            "runtime": "astrbot",
            "config": {"subagents": {"enabled": mode != "disabled"}},
        }
    }
    context.get_config.side_effect = lambda **kwargs: config
    context.get_llm_tool_manager.return_value = env.tools
    context.get_current_chat_provider_id = AsyncMock(return_value="chat")
    context.get_all_providers.return_value = [
        SimpleNamespace(provider_config={"id": name}) for name in ("chat", "other-chat")
    ]
    context.persona_manager = MagicMock()
    context.persona_manager.get_persona_v3_by_id.return_value = None
    model = MagicMock(spec=Provider)
    model.provider_config = {"id": "chat", "modalities": ["text", "tool_use"]}
    model.get_model.return_value = "child-chat"
    model.text_chat = AsyncMock(
        return_value=LLMResponse(role="assistant", completion_text="done")
    )
    if mode != "no_tool":
        calls = ["draw-once", "draw-again"] if mode == "repeat" else ["draw-once"]
        model.text_chat.return_value = LLMResponse(
            role="assistant",
            tools_call_name=["responses_draw_image"] * len(calls),
            tools_call_args=[{} for _ in calls],
            tools_call_ids=calls,
        )
    context.provider_manager = SimpleNamespace(
        get_provider_by_id=AsyncMock(return_value=model)
    )
    database = SQLiteDatabase(str(tmp_path / "native-agent.db"))
    await database.initialize()
    context._db = database
    runtimes = {}
    service = SubAgentService(SubAgentStore(database), runtimes)
    runtime = AstrAgentRuntime(
        context, agent_configs=AgentConfigStore(database), subagents=service
    )
    runtimes["astrbot"] = runtime
    await service.start(context)
    try:
        if mode in {"configured", "unlisted", "foreign"}:
            record = StoredAgentConfig(
                config_id="drawing-assistant",
                name="Drawing",
                runtime="other" if mode == "foreign" else "astrbot",
                config={"model": {"provider_id": "other-chat"}},
            )
            await runtime.agent_configs.save(record)
            env.plugin.config["native_agent_config_id"] = record.config_id
            if mode != "unlisted":
                config["agent"]["config"]["subagents"]["config_ids"] = [
                    record.config_id
                ]
        req = env.completion_request("")
        req.contexts = [{"role": "user", "content": "UNRELATED_PRIVATE_CHAT"}]
        original = env.tools.get_func("responses_draw_image")
        original.handler = env.plugin.draw_image
        await env.plugin.prepare_image_request(event, req)
        run_context = ContextWrapper(
            context=AstrAgentContext(
                context=context,
                event=event,
                _runtime=runtime,
                agent_session=AgentSessionRef("astrbot", "conversation"),
            ),
        )
        await begin_main_agent(
            run_context, conversation_id="conversation", tools=req.func_tool
        )
        if mode == "unload":
            entered = asyncio.Event()

            async def block(*args, **kwargs):
                entered.set()
                await asyncio.Event().wait()

            env.provider.generate_image.side_effect = block
        async with aclosing(
            env.module.delivery.FunctionToolExecutor.execute(
                req.func_tool.get_tool("responses_draw_image"),
                run_context,
                operation="new",
                reference_ids=[],
                character_names=[],
                search_references=False,
            )
        ) as results:
            receipt = (await anext(results)).content[0].text
        if mode == "disabled":
            assert "启用子 Agent" in receipt
            assert not env.plugin._jobs and not service.store.agents
            assert env.plugin.quota.reservations == {}
            return
        assert "后台队列" in receipt
        job = next(iter(env.plugin._jobs.values()))
        if mode == "unload":
            await asyncio.wait_for(entered.wait(), 8)
            await env.plugin.terminate()
            assert env.queue.empty() and not env.plugin._jobs
            assert (
                next(iter(service.store.agents.values())).current.state.value
                == "cancelled"
            )
            return
        wakeup = await asyncio.wait_for(env.queue.get(), 8)
        assert wakeup.agent_session == run_context.context.agent_session
        assert (
            wakeup.get_sender_id() == "alice"
            and wakeup.plugins_name == event.plugins_name
        )
        await env.plugin.prepare_image_request(wakeup, env.completion_request(receipt))
        result = await env.plugin.draw_image(wakeup, "new", [], [])
        await asyncio.wait_for(job["task"], 2)
        if mode in {"unlisted", "foreign"}:
            assert ("未允许" if mode == "unlisted" else "请选择") in result
            assert not service.store.agents and not env.plugin.quota.reservations
            env.provider.generate_image.assert_not_awaited()
            return
        (agent,) = service.store.agents.values()
        assert (
            agent.runtime == "astrbot"
            and agent.conversation_id != agent.parent.session_id
        )
        assert (
            agent.current.send_to_user is False
            and agent.current.state.value == "completed"
        )
        assert model.text_chat.await_count == 1
        request = model.text_chat.await_args.kwargs
        assert request["func_tool"].names() == ["responses_draw_image"]
        assert "UNRELATED_PRIVATE_CHAT" not in str(request["contexts"])
        assert env.queue.empty()
        env.context.send_message.assert_not_awaited()
        if mode in {"draw", "configured", "repeat"}:
            if mode == "configured":
                context.provider_manager.get_provider_by_id.assert_any_await(
                    "other-chat"
                )
            env.provider.generate_image.assert_awaited_once()
            (image,) = [
                part for part in result.content if isinstance(part, ImageContent)
            ]
            assert (
                base64.b64decode(image.data)
                == (tmp_path / "generated.png").read_bytes()
            )
            assert env.plugin.quota.snapshot(event.unified_msg_origin)["used_day"] == 1
        else:
            assert "未返回绘图工具结果" in result
            env.provider.generate_image.assert_not_awaited()
            assert env.plugin.quota.snapshot(event.unified_msg_origin)["used_day"] == 0
    finally:
        await env.plugin.terminate()
        await service.close()
        await runtime.close()
        await database.engine.dispose()
