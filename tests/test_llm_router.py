"""LLM router tests: request shapes, SSE streaming, errors, mock provider."""
from __future__ import annotations

import json

import httpx
import pytest

from friday.config import deep_merge
from friday.llm import (
    LLMRouter,
    ProviderError,
    last_message_has_image,
    last_user_text,
    messages_have_image,
    to_anthropic_messages,
    to_openai_messages,
)
from friday.paths import Paths


def make_router(paths: Paths, cfg: dict, handler=None) -> LLMRouter:
    transport = httpx.MockTransport(handler) if handler is not None else None
    return LLMRouter(cfg, paths, transport=transport)


def sse_body(lines: list[str]) -> bytes:
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def vision_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are FRIDAY."},
        {"role": "user", "content": "what is in this photo?"},
        {"role": "assistant", "content": "I do not see a photo yet."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this frame"},
                {"type": "image", "media_type": "image/png", "data": "QUJDRA=="},
            ],
        },
    ]


# ------------------------------------------------------------------ helpers
def test_message_helpers():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "plain"},
    ]
    assert messages_have_image(msgs) is False
    assert last_message_has_image(msgs) is False
    assert last_user_text(msgs) == "plain"
    assert messages_have_image(vision_messages()) is True
    assert last_message_has_image(vision_messages()) is True
    assert last_user_text(vision_messages()) == "Describe this frame"
    assert last_user_text([{"role": "system", "content": "sys"}]) == ""
    list_content = [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image", "data": "x"}]}]
    assert messages_have_image(list_content) is True
    assert last_message_has_image([{"role": "assistant", "content": "x"}]) is False


def test_openai_message_conversion():
    converted = to_openai_messages(vision_messages())
    assert converted[0] == {"role": "system", "content": "You are FRIDAY."}
    assert converted[1] == {"role": "user", "content": "what is in this photo?"}
    parts = converted[3]["content"]
    assert parts[0] == {"type": "text", "text": "Describe this frame"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,QUJDRA=="


def test_anthropic_message_conversion_merges_and_extracts_system():
    system, msgs = to_anthropic_messages(vision_messages())
    assert system == "You are FRIDAY."
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    last = msgs[-1]["content"]
    assert last[0] == {"type": "text", "text": "Describe this frame"}
    assert last[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUJDRA=="},
    }

    # consecutive same-role turns merge; a leading assistant turn gets a user prefix
    sys2, msgs2 = to_anthropic_messages(
        [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
        ]
    )
    assert sys2 == "s1\n\ns2"
    assert [m["role"] for m in msgs2] == ["user", "assistant", "user"]
    assert msgs2[0]["content"][0]["text"] == "(continue)"
    assert [b["text"] for b in msgs2[2]["content"]] == ["one", "two"]

    # no messages at all still produces a valid user turn
    _, empty = to_anthropic_messages([{"role": "system", "content": "only system"}])
    assert empty == [{"role": "user", "content": [{"type": "text", "text": "(continue)"}]}]


# ------------------------------------------------------------------ build_request
def test_build_request_openai(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    r = make_router(paths, cfg)
    req = r.build_request("openai", [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}])
    assert req["method"] == "POST"
    assert req["url"] == "https://api.openai.com/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer sk-test"
    assert req["json"]["model"] == "gpt-4o-mini"
    assert req["json"]["stream"] is True
    assert req["json"]["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    assert req["json"]["max_tokens"] == cfg["caps"]["llm_max_tokens"]
    assert req["json"]["temperature"] == cfg["caps"]["temperature"]

    req2 = r.build_request("openai", [{"role": "user", "content": "hi"}], model="gpt-4o", stream=False, max_tokens=99, temperature=0.9)
    assert req2["json"]["model"] == "gpt-4o"
    assert req2["json"]["stream"] is False
    assert req2["json"]["max_tokens"] == 99
    assert req2["json"]["temperature"] == 0.9


def test_build_request_cloud_providers(paths: Paths, cfg: dict, monkeypatch):
    expected = {
        "qwen": ("DASHSCOPE_API_KEY", "qwen-plus", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"),
        "groq": ("GROQ_API_KEY", "llama-3.3-70b-versatile", "https://api.groq.com/openai/v1/chat/completions"),
        "grok": ("XAI_API_KEY", "grok-3-mini", "https://api.x.ai/v1/chat/completions"),
        "deepseek": ("DEEPSEEK_API_KEY", "deepseek-chat", "https://api.deepseek.com/v1/chat/completions"),
    }
    r = make_router(paths, cfg)
    for pid, (env, model, url) in expected.items():
        with pytest.raises(ProviderError) as err:
            r.build_request(pid, [{"role": "user", "content": "hi"}])
        assert env in str(err.value)
        monkeypatch.setenv(env, "key-123")
        req = r.build_request(pid, [{"role": "user", "content": "hi"}])
        assert req["url"] == url
        assert req["json"]["model"] == model
        assert req["headers"]["Authorization"] == "Bearer key-123"


def test_build_request_anthropic(paths: Paths, cfg: dict, monkeypatch):
    r = make_router(paths, cfg)
    with pytest.raises(ProviderError) as err:
        r.build_request("claude", [{"role": "user", "content": "hi"}])
    assert "ANTHROPIC_API_KEY" in str(err.value)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-key")
    req = r.build_request("claude", vision_messages())
    assert req["url"] == "https://api.anthropic.com/v1/messages"
    assert req["headers"]["x-api-key"] == "ant-key"
    assert req["headers"]["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in req["headers"]
    assert req["json"]["system"] == "You are FRIDAY."
    assert req["json"]["model"] == "claude-3-5-sonnet-latest"
    assert req["json"]["stream"] is True
    assert [m["role"] for m in req["json"]["messages"]] == ["user", "assistant", "user"]
    img = req["json"]["messages"][-1]["content"][1]
    assert img["source"]["data"] == "QUJDRA=="


def test_build_request_gguf_has_no_auth_when_no_key(paths: Paths, cfg: dict):
    (paths.llm_local / "tiny-model.gguf").write_bytes(b"GGUF")
    r = make_router(paths, cfg)
    req = r.build_request("gguf", [{"role": "user", "content": "hi"}])
    assert req["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert "Authorization" not in req["headers"]
    assert r.model_for("gguf") == "tiny-model"


def test_build_request_unknown_provider(paths: Paths, cfg: dict):
    r = make_router(paths, cfg)
    with pytest.raises(ProviderError):
        r.build_request("nope", [{"role": "user", "content": "x"}])


def test_provider_ids_and_metadata(paths: Paths, cfg: dict):
    r = make_router(paths, cfg)
    # cfg fixture has active=mock, so mock is exposed at the end
    assert r.provider_ids() == ["gguf", "openai", "claude", "qwen", "groq", "grok", "deepseek", "mock"]
    assert r.current() == ("mock", "mock-1")
    assert r.provider_name("deepseek") == "DeepSeek"
    assert r.supports_vision("openai") is True
    assert r.supports_vision("groq") is False
    assert r.supports_vision("gguf") is False

    cfg2 = deep_merge(cfg, {"active": {"provider": "gguf"}})
    r2 = make_router(paths, cfg2)
    assert r2.provider_ids() == ["gguf", "openai", "claude", "qwen", "groq", "grok", "deepseek"]

    (paths.llm_local / "m.gguf").write_bytes(b"x")
    (paths.llm_local / "mmproj-m.gguf").write_bytes(b"x")
    assert r2.supports_vision("gguf") is True
    assert r2.current() == ("gguf", "m")


# ------------------------------------------------------------------ streaming
async def test_stream_openai_sse(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        body = sse_body(
            [
                'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                'data: {"choices":[{"delta":{"content":"Hel"}}]}',
                'data: {"choices":[{"delta":{"content":"lo "}}]}',
                'data: {"choices":[{"delta":{"content":"world"}}]}',
                "data: [DONE]",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    r = make_router(paths, cfg, handler)
    chunks = [c async for c in r.stream("openai", [{"role": "user", "content": "hi"}])]
    assert chunks == ["Hel", "lo ", "world"]
    assert "".join(chunks) == "Hello world"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["messages"] == [{"role": "user", "content": "hi"}]
    await r.aclose()


async def test_stream_openai_non_stream_json_fallback(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"role": "assistant", "content": "Full JSON reply"}}]},
        )

    r = make_router(paths, cfg, handler)
    chunks = [c async for c in r.stream("openai", [{"role": "user", "content": "hi"}])]
    assert chunks == ["Full JSON reply"]


async def test_stream_anthropic_sse(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-key")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["key"] = request.headers.get("x-api-key")
        body = sse_body(
            [
                'event: message_start\ndata: {"type":"message_start","message":{"id":"m1"}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi "}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"there"}}',
                'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
                'event: message_stop\ndata: {"type":"message_stop"}',
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    r = make_router(paths, cfg, handler)
    msgs = [{"role": "system", "content": "be helpful"}, {"role": "user", "content": "hello"}]
    chunks = [c async for c in r.stream("claude", msgs)]
    assert chunks == ["Hi ", "there"]
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["key"] == "ant-key"
    assert captured["body"]["system"] == "be helpful"
    assert captured["body"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]


async def test_stream_anthropic_non_stream_fallback(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"content": [{"type": "text", "text": "One-shot reply"}]},
        )

    r = make_router(paths, cfg, handler)
    chunks = [c async for c in r.stream("claude", [{"role": "user", "content": "hi"}])]
    assert chunks == ["One-shot reply"]


async def test_stream_gguf_text_and_vision_requirements(paths: Paths, cfg: dict):
    cfg = deep_merge(cfg, {"active": {"provider": "gguf"}})
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append({"url": str(request.url), "body": json.loads(request.content)})
        body = b'data: {"choices":[{"delta":{"content":"local ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    r = make_router(paths, cfg, handler)
    # no model in llm.local/
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("gguf", [{"role": "user", "content": "hi"}]):
            pass
    assert "llm.local" in str(err.value)

    (paths.llm_local / "tiny.gguf").write_bytes(b"GGUF")
    chunks = [c async for c in r.stream("gguf", [{"role": "user", "content": "hi"}])]
    assert chunks == ["local ok"]
    assert captured[0]["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured[0]["body"]["model"] == "tiny"

    # image without mmproj is refused BEFORE any network call
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("gguf", vision_messages()):
            pass
    assert "mmproj" in str(err.value)
    assert len(captured) == 1

    # adding a projector makes vision work
    (paths.llm_local / "mmproj-tiny.gguf").write_bytes(b"MM")
    chunks = [c async for c in r.stream("gguf", vision_messages())]
    assert chunks == ["local ok"]
    body = captured[-1]["body"]
    last_parts = body["messages"][-1]["content"]
    assert last_parts[1]["image_url"]["url"] == "data:image/png;base64,QUJDRA=="


async def test_vision_refused_for_non_vision_providers(paths: Paths, cfg: dict, monkeypatch):
    for pid, env in (("groq", "GROQ_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY")):
        monkeypatch.setenv(env, "k")
        called = False

        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
            nonlocal called
            called = True
            return httpx.Response(500)

        r = make_router(paths, cfg, handler)
        with pytest.raises(ProviderError) as err:
            async for _ in r.stream(pid, vision_messages()):
                pass
        assert "image" in str(err.value).lower()
        assert called is False


async def test_missing_image_on_last_message_rejected(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    r = make_router(paths, cfg, lambda request: httpx.Response(500))
    msgs = [
        {"role": "user", "content": [{"type": "image", "media_type": "image/png", "data": "QQ=="}]},
        {"role": "assistant", "content": "I see it"},
        {"role": "user", "content": "follow-up text"},
    ]
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("openai", msgs):
            pass
    assert "latest user message" in str(err.value)


async def test_http_error_message_includes_status_and_detail(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-bad")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    r = make_router(paths, cfg, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("openai", [{"role": "user", "content": "hi"}]):
            pass
    msg = str(err.value)
    assert "HTTP 401" in msg and "Incorrect API key provided" in msg
    assert "OpenAI" in msg and "gpt-4o-mini" in msg


async def test_gguf_http_401_and_404_hints(paths: Paths, cfg: dict):
    cfg = deep_merge(cfg, {"active": {"provider": "gguf"}})
    (paths.llm_local / "tiny.gguf").write_bytes(b"GGUF")

    for status, expected in ((401, "API key"), (404, "/v1")):
        def handler(request: httpx.Request, status=status) -> httpx.Response:
            return httpx.Response(status, json={"error": {"message": "nope"}})

        r = make_router(paths, cfg, handler)
        with pytest.raises(ProviderError) as err:
            async for _ in r.stream("gguf", [{"role": "user", "content": "hi"}]):
                pass
        assert f"HTTP {status}" in str(err.value)
        assert expected in str(err.value)


async def test_timeout_messages(paths: Paths, cfg: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    # GGUF gets the low-RAM advice
    cfg_g = deep_merge(cfg, {"active": {"provider": "gguf"}, "llm": {"local_read_timeout": 7.0}})
    (paths.llm_local / "tiny.gguf").write_bytes(b"GGUF")
    r = make_router(paths, cfg_g, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("gguf", [{"role": "user", "content": "hi"}]):
            pass
    msg = str(err.value)
    assert "timed out after 7s" in msg
    assert "caps.context_window" in msg and "smaller quantized model" in msg

    # cloud provider timeout names the provider
    cfg["llm"]["read_timeout"] = 3.0
    env = {**__import__("os").environ, "OPENAI_API_KEY": "sk-test"}
    import os

    old = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test"
    try:
        r2 = make_router(paths, cfg, handler)
        with pytest.raises(ProviderError) as err:
            async for _ in r2.stream("openai", [{"role": "user", "content": "hi"}]):
                pass
        assert "timed out after 3s" in str(err.value)
        assert "OpenAI" in str(err.value)
    finally:
        if old is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = old


async def test_connect_error_messages(paths: Paths, cfg: dict, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    r = make_router(paths, cfg, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("openai", [{"role": "user", "content": "hi"}]):
            pass
    assert "Could not reach OpenAI" in str(err.value) and "ConnectError" in str(err.value)

    (paths.llm_local / "tiny.gguf").write_bytes(b"GGUF")
    cfg_g = deep_merge(cfg, {"active": {"provider": "gguf"}})
    r2 = make_router(paths, cfg_g, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r2.stream("gguf", [{"role": "user", "content": "hi"}]):
            pass
    msg = str(err.value)
    assert "GGUF server is not reachable" in msg and "llama-server" in msg
    assert "llm.local/tiny.gguf" in msg


async def test_stream_error_events_raise(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    body = sse_body(
        [
            'data: {"choices":[{"delta":{"content":"partial"}}]}',
            'data: {"error":{"message":"rate limit exceeded"}}',
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    r = make_router(paths, cfg, handler)
    got = []
    with pytest.raises(ProviderError) as err:
        async for chunk in r.stream("openai", [{"role": "user", "content": "hi"}]):
            got.append(chunk)
    assert got == ["partial"]
    assert "rate limit exceeded" in str(err.value)


async def test_anthropic_stream_error_event(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant")
    body = sse_body(['data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    r = make_router(paths, cfg, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("claude", [{"role": "user", "content": "hi"}]):
            pass
    assert "Overloaded" in str(err.value)


async def test_non_json_non_stream_response_raises(paths: Paths, cfg: dict, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"<html>oops</html>")

    r = make_router(paths, cfg, handler)
    with pytest.raises(ProviderError) as err:
        async for _ in r.stream("openai", [{"role": "user", "content": "hi"}]):
            pass
    assert "non-streaming" in str(err.value) and "oops" in str(err.value)


# ------------------------------------------------------------------ mock provider
async def test_mock_provider_plain_and_tools(paths: Paths, cfg: dict):
    r = make_router(paths, cfg)
    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "hello"}])]
    text = "".join(chunks)
    assert "[mock-1 · FRIDAY Standard]" in text
    assert "hello" in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "list workspace"}])]
    text = "".join(chunks)
    assert "```tool" in text and '"name": "workspace_list"' in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "run shell: echo hi"}])]
    text = "".join(chunks)
    assert '"run_shell"' in text and '"command": "echo hi"' in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "run shell"}])]
    assert '"command": "ls -la workspace/"' in "".join(chunks)

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "open url https://example.com/x y"}])]
    text = "".join(chunks)
    assert '"open_url"' in text and "https://example.com/x" in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "download https://example.com/a.bin"}])]
    assert '"download"' in "".join(chunks)

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "remember that I like tea"}])]
    text = "".join(chunks)
    assert '"remember"' in text and "I like tea" in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "save knowledge: servo center is 1500"}])]
    text = "".join(chunks)
    assert '"knowledge_save"' in text and "servo center is 1500" in text

    chunks = [c async for c in r.stream("mock", [{"role": "user", "content": "search knowledge robotics"}])]
    text = "".join(chunks)
    assert '"knowledge_search"' in text and '"query": "robotics"' in text


async def test_mock_provider_summarizes_tool_results_and_vision(paths: Paths, cfg: dict):
    r = make_router(paths, cfg)
    result_msg = [{"role": "user", "content": "TOOL RESULT [workspace_list] ok=True:\nf README.md\nf todo.md\n"}]
    text = "".join([c async for c in r.stream("mock", result_msg)])
    assert "workspace listing" in text and "README.md" in text

    result_msg = [{"role": "user", "content": "TOOL RESULT [run_shell] ok=True:\nexit code: 0\nhello"}]
    text = "".join([c async for c in r.stream("mock", result_msg)])
    assert "command finished" in text and "hello" in text

    result_msg = [{"role": "user", "content": "TOOL RESULT [knowledge_search] ok=True:\nfound robots"}]
    text = "".join([c async for c in r.stream("mock", result_msg)])
    assert "knowledge base" in text and "found robots" in text

    result_msg = [{"role": "user", "content": "TOOL RESULT [remember] ok=True:\nRemembered"}]
    text = "".join([c async for c in r.stream("mock", result_msg)])
    assert "Done (remember)" in text

    text = "".join([c async for c in r.stream("mock", vision_messages())])
    assert "Mock vision" in text
