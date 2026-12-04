"""Delegate a frozen drawing request to an AstrBot child conversation."""

import asyncio
from contextlib import aclosing
from contextvars import ContextVar
from copy import copy

from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.astr_agent_runtime.subagents.context import SubAgentContext
from astrbot.core.astr_agent_runtime.tool_executor import FunctionToolExecutor
from astrbot.core.resource_settings import tool_ref
from astrbot.core.utils.active_event_registry import active_event_registry

from .generation import execute_image_request

# Decorated plugin handlers receive only an event. Several agents can share it,
# so bind the real execution context to this tool invocation, never to the event.
submitting_parent: ContextVar[SubAgentContext | None] = ContextVar(
    "responses_image_submitting_parent", default=None
)


class DrawingSubmissionTool(FunctionTool):
    """Preserve the authorized drawing tool and bind its native caller."""

    def __init__(self, original: FunctionTool) -> None:
        """Wrap the drawing tool selected for this request.

        Args:
            original: Core-authorized tool, including any permission wrapper.
        """
        super().__init__(
            name=original.name,
            description=original.description,
            parameters=original.parameters,
            handler_module_path=original.handler_module_path,
            execution_timeout=original.execution_timeout,
        )
        self.original = original
        self.resource_ref = tool_ref(original)

    async def call(self, context, **kwargs):
        """Invoke the original tool under the caller's permissions.

        Args:
            context: The core tool executor's bound context.
            **kwargs: The original drawing tool arguments.

        Returns:
            The original tool's receipt or permission failure.
        """
        parent = context.context
        token = submitting_parent.set(
            parent
            if isinstance(parent, SubAgentContext) and not parent.is_subagent
            else None
        )
        try:
            async with aclosing(
                FunctionToolExecutor.execute(self.original, context, **kwargs)
            ) as results:
                return await anext(results, None)
        finally:
            submitting_parent.reset(token)


class DelegatedDrawingTool(FunctionTool):
    """Execute one authorized job only inside the native child that owns it."""

    def __init__(self, plugin, job_id: str, original: FunctionTool) -> None:
        """Limit the original drawing capability to one accepted queue entry.

        Args:
            plugin: Owner of the frozen job inputs and results.
            job_id: Opaque identifier minted at admission.
            original: Authorized parent tool providing the child's resource identity.
        """
        super().__init__(
            name=original.name,
            description="Execute the drawing request already approved by the parent. Call once with no arguments.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler_module_path=original.handler_module_path,
            execution_timeout=3600,
        )
        self.resource_ref = tool_ref(original)
        self.plugin = plugin
        self.job_id = job_id

    async def call(self, context, **kwargs):
        """Consume the frozen request and retain the multimodal result for its parent.

        Args:
            context: Native child context with its own conversation identity.
            **kwargs: Unexpected arguments are rejected before consuming the request.

        Returns:
            A terminal signal on completion, or a short refusal for an invalid call.
        """
        child = context.context
        job = self.plugin._jobs.get(self.job_id)
        if (
            kwargs
            or job is None
            or job["state"] != "running"
            or job["stop"].is_set()
            or not isinstance(child, SubAgentContext)
            or not child.is_subagent
            or child.send_to_user
            or child.agent_session is None
            or child.agent_session.runtime != "astrbot"
            or child.agent_session.session_id != job.get("child_session")
            or child.subagent_scope is None
            or (child.subagent_scope.umo, child.subagent_scope.conversation_id)
            != (job["umo"], job["cid"])
        ):
            return "This execution does not own an available drawing request."
        # Pop before awaiting: duplicate or parallel calls cannot spend quota again.
        arguments = job.pop("child_arguments", None)
        if arguments is None:
            return "This drawing request has already been taken."
        job["result"] = await execute_image_request(self.plugin, **arguments)
        child.event.clear_result()
        return None


async def run_drawing_agent(plugin, parent, job: dict, arguments: dict):
    """Run a bounded native child while keeping result delivery owned by the plugin.

    Args:
        plugin: Owner of the queue, frozen inputs and image result.
        parent: Native execution that authorized the submission.
        job: The admitted job, bound to a single main conversation.
        arguments: Validated image inputs and the existing quota reservation.

    Returns:
        The generated image tool result or a user-facing failure message.
    """
    native = parent._runtime
    original = parent.delegable_tools.get_tool("responses_draw_image")
    worker = DelegatedDrawingTool(plugin, job["id"], original)
    caller = copy(parent)
    caller.event = copy(parent.event)
    caller.event._extras = parent.event.get_extra().copy()
    caller.event.clear_result()
    caller.event.set_extra(
        "_background_stop_signal",
        active_event_registry.get_background_stop_signal(parent.event),
    )
    caller.delegable_tools = caller.plugin_tools = ToolSet([worker])
    caller.plugin_skills = []
    # Native child notifications carry text. The plugin publishes one wakeup
    # after collecting real pixels; no text-only notification is sent in parallel.
    caller.send_to_user = False
    caller._output_turn = None
    job["child_arguments"] = arguments
    agent_id = None
    finished = False
    try:
        config_id = job["native_config_id"]
        if config_id:
            profile = (
                parent.context.get_config(umo=job["umo"])
                .get("agent", {})
                .get("config", {})
            )
            if config_id not in profile.get("subagents", {}).get("config_ids", []):
                return "当前会话的主 Agent 未允许所选绘图子 Agent 配置，请检查插件面板和主 Agent 配置。"
            selected = await native.agent_configs.get(config_id)
            if not selected.enabled or selected.runtime != "astrbot":
                return "请选择已启用、运行时为 AstrBot 的原生子 Agent 配置。"
        child = await native.spawn_agent(
            caller,
            [
                {
                    "type": "plain",
                    "text": "Call responses_draw_image once with no arguments to execute the parent's approved request. The parent handles delivery.",
                }
            ],
            config_id=config_id,
            name="Responses 绘图",
        )
        agent_id = child["agent_id"]
        job["child_session"] = child["conversation_id"]
        while True:
            outcome = await native.subagents.wait(parent, [agent_id], 60_000, "all")
            if not outcome["timed_out"]:
                finished = True
                break
        if job["result"] is not None:
            return job["result"]
        state = outcome["agents"][0]["state"]
        plugin.logger.warning(
            "Native drawing agent ended without an image result: %s", state
        )
        if state == "timed_out":
            return "原生绘图子 Agent 超时，请检查 AstrBot 子 Agent 的任务超时设置。"
        if state in {"cancelled", "interrupted"}:
            return "原生绘图子 Agent 已停止，本次没有可发送的图片。"
        return "原生绘图子 Agent 未返回绘图工具结果，请检查子 Agent 的模型和工具权限。"
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        plugin.logger.warning("Native drawing agent failed: %s", type(exc).__name__)
        if job["result"] is not None:
            return job["result"]
        return "原生绘图子 Agent 执行失败，请检查 AstrBot 子 Agent 配置和日志。"
    finally:
        job.pop("child_arguments", None)
        if agent_id is not None and not finished:
            try:
                await native.subagents.cancel(parent, agent_id)
            except Exception as exc:
                # The host also cancels registered child turns on session stop.
                plugin.logger.debug(
                    "Native drawing agent cancellation: %s", type(exc).__name__
                )
