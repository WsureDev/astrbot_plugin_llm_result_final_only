"""Bridge AstrBot's missing intermediate-response hook without editing core files."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from functools import wraps
from typing import TypeAlias
from weakref import WeakKeyDictionary

from astrbot.core.agent.response import AgentResponse, AgentResponseData
from astrbot.core.agent.runners.base import AgentState
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
from astrbot.core.astr_agent_context import AstrAgentContext
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.provider.entities import ProviderRequest

REQUEST_KEY = "astrbot_plugin_llm_result_final_only.request"
SUPPRESSED_RESPONSES = frozenset(
    {
        "llm_result",
        "streaming_delta",
        "tool_call",
        "tool_call_result",
        "text.delta",
        "reasoning.delta",
        "message.completed",
        "tool.started",
        "tool.progress",
        "tool.finished",
        "tool.rejected",
    }
)
Runner: TypeAlias = ToolLoopAgentRunner[AstrAgentContext]
Step: TypeAlias = Callable[[Runner], AsyncGenerator[AgentResponse, None]]


class OutputGate:
    """Wrap agent steps while keeping request state on their existing event."""

    def __init__(self) -> None:
        self.active = False
        self.original_step: Step | None = None
        self.installed_step: Step | None = None
        self.requests: WeakKeyDictionary[Runner, ProviderRequest] = WeakKeyDictionary()

    def install(self) -> None:
        """Install one wrapper; repeated installation is a no-op."""
        if self.installed_step is not None:
            return

        original_step = ToolLoopAgentRunner.step
        self.original_step = original_step
        self.active = True

        @wraps(original_step)
        async def final_only_step(
            runner: Runner,
        ) -> AsyncGenerator[AgentResponse, None]:
            # The runner is generic: unrelated contexts need not have an event.
            event = getattr(runner.run_context.context, "event", None)
            marked = event is not None and event.get_extra(REQUEST_KEY) is runner.req
            enabled = (
                self.active
                and self.installed_step is final_only_step
                and (marked or self.requests.get(runner) is runner.req)
            )
            if enabled:
                self.requests[runner] = runner.req

            terminal_chain = None
            terminal_message = None
            native_protocol = callable(getattr(runner, "_native_step", None))
            async with aclosing(original_step(runner)) as responses:
                async for response in responses:
                    if not isinstance(response, AgentResponse):
                        native_protocol = True
                    if enabled and response.type == "message.completed":
                        if response.status == "cancelled":
                            continue
                        if response.status != "completed":
                            yield response
                            continue
                        terminal_message = response
                    if (
                        response.type == "tool_call_result"
                        and response.data["chain"].type == "tool_direct_result"
                    ):
                        # Preserve files, images and intentional direct replies.
                        yield response
                        continue
                    if enabled and response.type == "llm_result":
                        candidate = response.data["chain"]
                        if candidate.type is None and candidate.chain:
                            # Only this step can become the terminal step when
                            # a tool ends the run without a final LLMResponse.
                            terminal_chain = candidate
                    if enabled and response.type in SUPPRESSED_RESPONSES:
                        continue
                    yield response

            if not enabled or not runner.done() or runner.was_aborted():
                return

            final_response = runner.get_final_llm_resp()
            if final_response is None:
                if runner._state != AgentState.DONE:
                    return
                chain = terminal_chain
                if chain is None and terminal_message is not None:
                    # 4.30 emits typed snapshots; only this terminating step is
                    # eligible when a tool ends the run without a final response.
                    from astrbot.core.agent.output import ReasoningOutput
                    from astrbot.core.agent_output_content import chain_from_content

                    chain = chain_from_content(
                        tuple(
                            part
                            for part in terminal_message.content
                            if not isinstance(part, ReasoningOutput)
                        )
                    )
            else:
                if final_response.role != "assistant":
                    return
                chain = final_response.result_chain
                if chain is None and final_response.completion_text:
                    chain = MessageChain().message(final_response.completion_text)

            if chain is None or not chain.chain:
                return
            chain = chain.derive(chain=list(chain.chain))

            # Do not let result_decorate reinsert reasoning from the final hook.
            # The provider response and model history remain intact.
            event.set_extra("_llm_reasoning_content", None)
            if native_protocol:
                from astrbot.core.agent.events import MessageCompleted
                from astrbot.core.agent_output_content import content_from_chain

                content = content_from_chain(chain)
                if terminal_message is not None:
                    yield terminal_message.model_copy(update={"content": content})
                else:
                    yield MessageCompleted(
                        message_id=runner._message_id, content=content
                    )
                return
            yield AgentResponse(
                type="llm_result",
                data=AgentResponseData(chain=chain),
            )
            # AstrBot selects one lane: ordinary delivery consumes llm_result;
            # streaming delivery consumes streaming_delta. Keep both protocols.
            if runner.streaming:
                yield AgentResponse(
                    type="streaming_delta",
                    data=AgentResponseData(chain=chain),
                )

        self.installed_step = final_only_step
        ToolLoopAgentRunner.step = final_only_step

    def uninstall(self) -> None:
        """Restore our patch without overwriting a later third-party wrapper."""
        self.active = False
        if (
            self.installed_step is not None
            and ToolLoopAgentRunner.step is self.installed_step
            and self.original_step is not None
        ):
            ToolLoopAgentRunner.step = self.original_step
        self.installed_step = None
        self.original_step = None
        self.requests.clear()
