"""LangChain chat model backed by a locally logged-in `claude -p`."""

import asyncio
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from typing import Any, AsyncIterator, Iterator, Optional

from langchain_core.language_models.chat_models import (
    BaseChatModel,
    agenerate_from_stream,
    generate_from_stream,
)
from langchain_core.messages import AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from open_notebook.exceptions import ExternalServiceError
from open_notebook.utils.text_utils import extract_text_content

TIMEOUT_SECONDS = 600
# These would make the CLI bill an API account instead of the subscription.
API_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


def _parse(line: bytes) -> Optional[ChatGenerationChunk]:
    """Turn one stream-json line into a chunk; raise if the CLI reports failure."""
    event = json.loads(line)
    if event.get("type") == "result":
        if event.get("is_error"):
            detail = event.get("result") or event.get("subtype")
            raise ExternalServiceError(f"Claude CLI failed: {detail}")
        # Lets transformations detect a truncated answer.
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"stop_reason": event.get("stop_reason")},
            )
        )
    delta = event.get("event", {}).get("delta", {})
    if delta.get("type") == "text_delta":
        return ChatGenerationChunk(message=AIMessageChunk(content=delta["text"]))
    return None


class ClaudeCLI(BaseChatModel):
    model: str
    streaming: bool = False

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @contextmanager
    def _invocation(self, messages: list[BaseMessage]) -> Iterator[dict]:
        system = "\n\n".join(
            extract_text_content(m.content)
            for m in messages
            if isinstance(m, SystemMessage)
        )
        turns = [m for m in messages if not isinstance(m, SystemMessage)]
        if len(turns) == 1:
            prompt = extract_text_content(turns[0].content)
        else:
            prompt = "\n\n".join(
                f"<{m.type}>\n{extract_text_content(m.content)}\n</{m.type}>"
                for m in turns
            )
        # An empty cwd keeps project files out; the system prompt goes in a
        # file because notebook context can exceed the argv size limit.
        with tempfile.TemporaryDirectory() as cwd:
            system_file = os.path.join(cwd, "system.txt")
            stdin_file = os.path.join(cwd, "prompt.txt")
            with open(system_file, "w", encoding="utf-8") as f:
                f.write(system or "You are a helpful assistant.")
            with open(stdin_file, "w", encoding="utf-8") as f:
                f.write(prompt or "Follow the system instructions.")
            # No tools, MCP servers, hooks or CLAUDE.md: imported documents
            # are untrusted and must not be able to act on this machine.
            argv = [
                "claude", "-p",
                "--model", self.model,
                "--system-prompt-file", system_file,
                "--tools", "",
                "--strict-mcp-config",
                "--setting-sources", "",
                "--safe-mode",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--output-format", "stream-json",
                "--include-partial-messages",
                "--verbose",
            ]  # fmt: skip
            env = {k: v for k, v in os.environ.items() if k not in API_ENV_VARS}
            with open(stdin_file, "rb") as stdin:
                yield {"args": argv, "cwd": cwd, "env": env, "stdin": stdin}

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        with self._invocation(messages) as call:
            process = await asyncio.create_subprocess_exec(
                *call.pop("args"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=16 * 1024 * 1024,  # one JSON line can hold the whole answer
                **call,
            )
            assert process.stdout
            deadline = asyncio.get_running_loop().time() + TIMEOUT_SECONDS
            finished = False
            try:
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    line = await asyncio.wait_for(process.stdout.readline(), remaining)
                    if not line:
                        break
                    chunk = _parse(line)
                    if chunk is None:
                        continue
                    finished = (
                        finished or "stop_reason" in chunk.message.response_metadata
                    )
                    if run_manager:
                        await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    yield chunk
            except asyncio.TimeoutError:
                raise ExternalServiceError("Claude CLI timed out") from None
            finally:
                # Also reached when the user cancels a streaming reply.
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.wait()
            if not finished:
                raise ExternalServiceError(
                    "Claude CLI exited without a result. Check that `claude` is logged in."
                )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await agenerate_from_stream(
            self._astream(messages, run_manager=run_manager)
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        with self._invocation(messages) as call:
            try:
                output = subprocess.run(
                    call.pop("args"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=TIMEOUT_SECONDS,
                    **call,
                ).stdout
            except subprocess.TimeoutExpired:
                raise ExternalServiceError("Claude CLI timed out") from None
        chunks = [c for c in map(_parse, output.splitlines()) if c]
        if not any("stop_reason" in c.message.response_metadata for c in chunks):
            raise ExternalServiceError(
                "Claude CLI exited without a result. Check that `claude` is logged in."
            )
        return generate_from_stream(iter(chunks))
