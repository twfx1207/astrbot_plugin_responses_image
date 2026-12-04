"""Schedule bounded drawings and return results to their submitting conversation."""

import asyncio
import time

from astrbot.core.agent_wakeup import wake_main_agent
from astrbot.core.utils.active_event_registry import active_event_registry

from . import native_agent
from .generation import execute_image_request

BACKGROUND_TIMEOUT_SECONDS = 3600
RESULT_TIMEOUT_SECONDS = 600


async def run_background_job(plugin, job: dict, arguments: dict, parent=None) -> None:
    """Run one bounded task and queue a separate main-agent completion turn.

    Args:
        plugin: Plugin owning this request's state and shared connections.
        job: Session-bound task state, cancellation and consumption signals.
        arguments: Validated drawing inputs frozen before returning the tool.
        parent: Authorized native parent when delegation is enabled.
    """
    try:
        async with plugin._queue_changed:
            while True:
                if (
                    plugin._closing
                    or job["stop"].is_set()
                    or plugin._jobs.get(job["id"]) is not job
                ):
                    return
                busy_windows = {
                    item["umo"]
                    for item in plugin._jobs.values()
                    if item["state"] != "queued"
                }
                first = next(
                    (
                        item
                        for item in plugin._jobs.values()
                        if item["state"] == "queued" and item["umo"] not in busy_windows
                    ),
                    None,
                )
                running = sum(
                    item["state"] == "running" for item in plugin._jobs.values()
                )
                if first is job and running < job["concurrency"]:
                    job["state"] = "running"
                    job["started_at"] = time.time()
                    plugin._queue_changed.notify_all()
                    break
                await plugin._queue_changed.wait()
        current_cid = (
            await plugin.context.conversation_manager.get_curr_conversation_id(
                job["umo"]
            )
        )
        host_stop = active_event_registry.get_background_stop_signal(arguments["event"])
        if (
            plugin._closing
            or job["stop"].is_set()
            or host_stop.is_set()
            or current_cid != job["cid"]
        ):
            return
        try:
            result = await asyncio.wait_for(
                native_agent.run_drawing_agent(plugin, parent, job, arguments)
                if parent is not None
                else execute_image_request(plugin, **arguments),
                timeout=BACKGROUND_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            result = (
                "后台绘图超时，已停止等待且不会自动重试。"
                "上游可能仍在处理，请确认后再发送新的绘图请求。"
            )
        # No image request can start after this point. Failed research or a
        # child that skipped its tool must release any unspent reservation now.
        plugin.quota.release(job["id"])
        if plugin._closing or job["stop"].is_set() or host_stop.is_set():
            return
        current_cid = (
            await plugin.context.conversation_manager.get_curr_conversation_id(
                job["umo"]
            )
        )
        if current_cid != job["cid"]:
            plugin.logger.debug(
                "Background image completion discarded: conversation_changed"
            )
            return
        job["result"] = result
        async with plugin._queue_changed:
            job["state"] = "awaiting_delivery"
            plugin._queue_changed.notify_all()
        prompt = (
            "A previously requested background image task has finished. "
            "Retrieve its saved result, inspect the pixels and deliver them "
            "to this session. Do not start another drawing request."
        )
        try:
            await wake_main_agent(
                plugin.context,
                umo=job["umo"],
                source="plugin",
                source_id=job["id"],
                user_prompt=prompt,
                role="member",
                stop_signal=job["stop"],
                agent_session=parent.agent_session if parent is not None else None,
                source_event=arguments["event"],
            )
            await asyncio.wait_for(
                job["claimed"].wait(), timeout=RESULT_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            job["stop"].set()
            plugin.logger.warning("Background image completion timed out")
    except asyncio.CancelledError:
        job["stop"].set()
        plugin.logger.info("Background image task cancelled")
        raise
    except Exception as exc:
        job["stop"].set()
        plugin.logger.warning("Background image task failed: %s", type(exc).__name__)
    finally:
        job["result"] = None
        if plugin.quota is not None:
            plugin.quota.release(job["id"])
        async with plugin._queue_changed:
            if plugin._jobs.get(job["id"]) is job:
                plugin._jobs.pop(job["id"], None)
            plugin._queue_changed.notify_all()
