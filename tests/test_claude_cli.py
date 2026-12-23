import os

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from open_notebook.ai.claude_cli import ClaudeCLI
from open_notebook.ai.provision import provision_langchain_model
from open_notebook.exceptions import ExternalServiceError

FAKE = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
assert args[args.index("--tools") + 1] == ""
assert "ANTHROPIC_API_KEY" not in os.environ
system = open(args[args.index("--system-prompt-file") + 1]).read()
prompt = sys.stdin.read()
for text in (system, "|", prompt):
    delta = {"type": "text_delta", "text": text}
    print(json.dumps({"type": "stream_event", "event": {"delta": delta}}))
print(json.dumps({"type": "result", "is_error": prompt == "fail",
                  "result": "boom", "stop_reason": "end_turn"}))
"""


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    path = tmp_path / "claude"
    path.write_text(FAKE)
    path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    monkeypatch.setenv("OPEN_NOTEBOOK_CLAUDE_CLI_MODEL", "sonnet")


@pytest.mark.asyncio
async def test_invoke_stream_and_error(fake_claude):
    model = await provision_langchain_model("x", None, "chat", streaming=True)
    assert isinstance(model, ClaudeCLI)
    messages = [SystemMessage(content="sys"), HumanMessage(content="hi")]

    for reply in (await model.ainvoke(messages), model.invoke(messages)):
        assert reply.content == "sys|hi"
        assert reply.response_metadata["stop_reason"] == "end_turn"
    assert [c.content async for c in model.astream(messages) if c.content] == [
        "sys",
        "|",
        "hi",
    ]
    with pytest.raises(ExternalServiceError, match="boom"):
        await model.ainvoke("fail")
    with pytest.raises(ExternalServiceError, match="boom"):
        model.invoke("fail")
