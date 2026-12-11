"""Checks what is really sent to each kind of API, over HTTP."""

import base64
import json

import cv2
import numpy as np
import pymupdf
import pytest
from conftest import openai_reply

from utils.llm import FatalLLMError, Part, call_llm, generate_image, identity_parse, usage_report
from utils.llm.health import check_model


def png(size=20):
    return cv2.imencode(".png", np.zeros((size, size, 3), np.uint8))[1].tobytes()


def pdf(text="Hello from the PDF"):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


IMAGE = Part.from_bytes(png(), "image/png")
PDF = Part.from_bytes(pdf(), "application/pdf")


def ask(contents, model, **configs):
    return call_llm(
        contents, model, result_parsing_func=identity_parse, generation_configs=configs
    )["parsed_response"]


def error(status, message):
    return status, {"error": {"message": message}}


# --- OpenAI-compatible ---------------------------------------------------------


@pytest.fixture
def vllm(server, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", f"{server.url}/v1")
    server.reply = lambda path, body: openai_reply("hello")
    return server


def test_chat(vllm):
    assert ask("hi", "vllm/m", system_instruction="Be nice.", temperature=0.3) == "hello"
    (request,) = vllm.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == "m"
    assert request["body"]["temperature"] == 0.3
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be nice."},
        {"role": "user", "content": "hi"},
    ]
    assert "max_tokens" not in request["body"]  # a local server knows its own limit
    assert usage_report() == {"vllm/m": {"calls": 1, "input_tokens": 11, "output_tokens": 7}}


def test_cloud_key_and_output_limit(server, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", server.url)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    server.reply = lambda path, body: openai_reply("hello")
    ask("hi", "deepseek/deepseek-v4-pro")
    assert server.requests[0]["headers"]["authorization"] == "Bearer sk-test"
    assert server.bodies[0]["max_tokens"] == 32768


def test_openai_is_not_sent_what_it_rejects(server, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
    server.reply = lambda path, body: openai_reply("hello")
    ask(["hi", PDF], "openai/gpt-6.2-sol", temperature=0.7)
    (body,) = server.bodies
    assert "temperature" not in body and "max_tokens" not in body
    assert body["max_completion_tokens"] and body["reasoning_effort"] == "high"
    assert body["messages"][0]["content"][1]["type"] == "file"


def test_server_is_asked_what_it_serves(vllm):
    vllm.reply = lambda path, body: (
        (200, {"object": "list", "data": [{"id": "my-model", "object": "model"}]})
        if path.endswith("/models")
        else openai_reply("hello")
    )
    ask("hi", "vllm")
    ask("hi", "vllm")
    assert [b.get("model") for b in vllm.bodies] == [None, "my-model", "my-model"]


@pytest.mark.parametrize(
    "message, rejects",
    [
        ("Unsupported value: 'temperature'", lambda b: "temperature" in b),
        ("stream_options is not permitted", lambda b: "stream_options" in b),
        ("System role not supported", lambda b: b["messages"][0]["role"] == "system"),
    ],
)
def test_adjusts_to_what_a_model_rejects(vllm, message, rejects):
    vllm.reply = lambda path, body: (
        error(400, message) if rejects(body) else openai_reply("hello")
    )
    for _ in range(2):
        assert ask("hi", "vllm/m", system_instruction="Be nice.", temperature=0.3) == "hello"
    # Rejected once, adjusted, and remembered for the second call.
    assert [rejects(b) for b in vllm.bodies] == [True, False, False]
    assert "Be nice." in json.dumps(vllm.bodies[-1])  # nothing was lost


def test_switches_to_max_completion_tokens(server, monkeypatch):
    monkeypatch.setenv("XAI_BASE_URL", server.url)
    monkeypatch.setenv("XAI_API_KEY", "k")
    server.reply = lambda path, body: (
        error(400, "Use 'max_completion_tokens' instead of 'max_tokens'")
        if "max_tokens" in body
        else openai_reply("hello")
    )
    assert ask("hi", "xai/grok-4.7") == "hello"
    assert "max_completion_tokens" in server.bodies[-1]


def test_model_that_cannot_stream(vllm):
    full = {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hello"}}],
    }  # fmt: skip
    vllm.reply = lambda path, body: (
        error(400, "Your organization must be verified to stream this model")
        if body.get("stream")
        else (200, full)
    )
    assert ask("hi", "vllm/m") == "hello"


@pytest.mark.parametrize(
    "status, message",
    [
        (400, "unknown variant `image_url`, expected `text`"),  # DeepSeek
        (400, "m is not a multimodal model"),  # vLLM
        (500, "image input is not supported - hint: provide the mmproj"),  # llama.cpp
    ],
)
def test_model_that_cannot_see(vllm, status, message):
    vllm.reply = lambda path, body: (
        error(status, message) if "image_url" in json.dumps(body) else openai_reply("hello")
    )
    assert ask(["Describe", IMAGE], "vllm/m") == "hello"
    assert "cannot see images" in json.dumps(vllm.bodies[-1])

    # And a PDF now arrives as its text.
    assert ask([PDF, "Review"], "vllm/m") == "hello"
    assert "Hello from the PDF" in json.dumps(vllm.bodies[-1])


def test_pdf_becomes_page_images(vllm):
    ask([PDF, "Review"], "vllm/m")
    kinds = [c["type"] for c in vllm.bodies[0]["messages"][0]["content"]]
    assert kinds == ["text", "image_url", "text"]


def test_big_images_are_shrunk_and_typed_correctly(vllm):
    big = Part.from_bytes(png(4000), "image/jpeg")  # it is a PNG, whatever the label says
    ask(["Describe", big], "vllm/m")
    url = vllm.bodies[0]["messages"][0]["content"][1]["image_url"]["url"]
    header, encoded = url.split(",")
    image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
    assert max(image.shape) == 2000 and header == "data:image/jpeg;base64"

    ask(["Describe", Part.from_bytes(png(), "image/jpeg")], "vllm/m")
    url = vllm.bodies[1]["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png")


@pytest.mark.parametrize(
    "status, message, expected",
    [
        (401, "bad key", "rejected the API key"),
        (404, "no such model", "does not know the model"),
        (402, "pay up", "out of credit"),
        (429, "insufficient_quota", "out of credit"),
        (400, "maximum context length is 8192 tokens", "too long"),
        (400, "The prompt length (12946) should not exceed max_num_tokens (8192)", "trtllm-serve"),
    ],
)
def test_hopeless_errors_stop_at_once(vllm, status, message, expected):
    vllm.reply = lambda path, body: error(status, message)
    with pytest.raises(FatalLLMError, match=expected):
        ask("hi", "vllm/m")
    assert len(vllm.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_passing_errors_are_retried(vllm, status):
    vllm.reply = lambda path, body: (
        error(status, "busy") if len(vllm.requests) < 3 else openai_reply("hello")
    )
    assert ask("hi", "vllm/m") == "hello"
    assert len(vllm.requests) == 3


def test_unusable_replies_are_retried(vllm):
    vllm.reply = lambda path, body: openai_reply("eh?" if len(vllm.requests) < 2 else '{"a": 1}')
    assert call_llm("hi", "vllm/m")["parsed_response"] == {"a": 1}


def test_missing_settings_are_explained():
    with pytest.raises(FatalLLMError, match="XAI_API_KEY"):
        ask("hi", "grok")
    with pytest.raises(FatalLLMError, match="LLM_BASE_URL"):
        ask("hi", "custom/m")
    with pytest.raises(FatalLLMError, match="ANTHROPIC_API_KEY"):
        ask("hi", "claude")
    with pytest.raises(FatalLLMError, match="GEMINI_API_KEY"):
        ask("hi", "gemini")


def test_health_check(vllm):
    vllm.reply = lambda path, body: openai_reply('{"status": "ready"}')
    assert check_model("vllm/m").ok
    vllm.reply = lambda path, body: error(401, "bad key")
    result = check_model("vllm/m")
    assert not result.ok and "API key" in result.message


def test_image_generation(server, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    server.reply = lambda path, body: (
        200, {"created": 0, "data": [{"b64_json": base64.b64encode(png()).decode()}]}
    )  # fmt: skip
    assert generate_image("openai/gpt-image-2", "a cat", "16:9").data == png()
    assert server.requests[0]["path"] == "/images/generations"
    assert server.bodies[0]["size"] == "1536x1024"


def test_openrouter_image_generation(server, monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", server.url)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    url = "data:image/png;base64," + base64.b64encode(png()).decode()
    message = {"role": "assistant", "content": "", "images": [{"image_url": {"url": url}}]}
    server.reply = lambda path, body: (
        200,
        {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
         "choices": [{"index": 0, "finish_reason": "stop", "message": message}]},
    )  # fmt: skip
    assert generate_image("openrouter/google/x", "a cat", "1:1").data == png()
    assert server.bodies[0]["modalities"] == ["image", "text"]


# --- Ollama ---------------------------------------------------------------------


def ollama_reply(text):
    lines = [
        {"message": {"role": "assistant", "content": text}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "stop",
         "prompt_eval_count": 5, "eval_count": 2},
    ]  # fmt: skip
    return 200, "\n".join(json.dumps(line) for line in lines).encode()


def test_ollama(server, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", server.url)
    server.reply = lambda path, body: ollama_reply("<think>hmm</think>hello")
    contents = ["Look", IMAGE]
    assert ask(contents, "ollama/m", system_instruction="Be nice.", temperature=0.2) == "hello"
    (request,) = server.requests
    body = request["body"]
    assert request["path"] == "/api/chat"
    # Without num_ctx, Ollama silently drops most of a long prompt.
    assert body["options"] == {"num_ctx": 32768, "temperature": 0.2}
    assert body["messages"][0] == {"role": "system", "content": "Be nice."}
    assert base64.b64decode(body["messages"][1]["images"][0]) == png()


def test_ollama_context_is_configurable_and_warns(server, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", server.url)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "1000")
    server.reply = lambda path, body: ollama_reply("hello")
    ask("word " * 2000, "ollama/m")
    assert server.bodies[0]["options"]["num_ctx"] == 1000
    assert "OLLAMA_NUM_CTX" in capsys.readouterr().out


def test_ollama_not_running(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(FatalLLMError, match="ollama serve"):
        ask("hi", "ollama/m")


# --- Anthropic --------------------------------------------------------------------


def anthropic_reply(text, stop="end_turn"):
    message = {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
               "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": 3, "output_tokens": 0}}  # fmt: skip
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
         "usage": {"output_tokens": 4}},
        {"type": "message_stop"},
    ]  # fmt: skip
    return 200, "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


@pytest.fixture
def claude(server, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    server.reply = lambda path, body: anthropic_reply("hello")
    return server


def test_claude(claude):
    contents = [PDF, "Look", IMAGE]
    assert ask(contents, "claude", system_instruction="Be nice.", temperature=0.7) == "hello"
    (request,) = claude.requests
    body = request["body"]
    assert body["model"] == "claude-opus-5-5" and body["system"] == "Be nice."
    assert [c["type"] for c in body["messages"][0]["content"]] == ["document", "text", "image"]
    assert "temperature" not in body  # the API rejects it
    assert body["max_tokens"] == 64000 and body["stream"] is True
    assert body["fallbacks"] == "default"
    assert "server-side-fallback" in request["headers"]["anthropic-beta"]
    assert usage_report()["anthropic/claude-opus-5-5"]["output_tokens"] == 4


def test_claude_refusal_is_explained(claude):
    claude.reply = lambda path, body: anthropic_reply("", stop="refusal")
    with pytest.raises(FatalLLMError, match="declined"):
        ask("hi", "claude")


# --- Gemini -----------------------------------------------------------------------


@pytest.fixture
def gemini(server, monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", server.url)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    server.reply = lambda path, body: (
        200,
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]},
                         "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1}},
    )  # fmt: skip
    return server


def test_gemini(gemini):
    contents = [PDF, "Look"]
    configs = {"system_instruction": "Be nice.", "temperature": 0.7, "google_search": True}
    assert ask(contents, "gemini-3.1-pro-preview", **configs) == "hello"
    (request,) = gemini.requests
    assert "gemini-3.1-pro-preview:generateContent" in request["path"]
    parts = request["body"]["contents"][0]["parts"]
    assert "application/pdf" in parts[0]["inlineData"].values()
    assert request["body"]["tools"] == [{"googleSearch": {}}]
    assert request["body"]["generationConfig"]["temperature"] == 0.7
