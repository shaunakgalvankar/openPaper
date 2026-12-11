import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# Keep a developer's own .env out of the tests, before anything imports it.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *args, **kwargs: False

from utils.llm import client, providers  # noqa: E402
from utils.llm.backends import reset_backends  # noqa: E402


@pytest.fixture(autouse=True)
def clean_slate(monkeypatch):
    """Every test starts with no keys, no learned quirks, and no waiting."""
    for provider in providers.PROVIDERS.values():
        for name in (*provider.key_envs, f"{provider.env_prefix}_BASE_URL"):
            monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):
        if name.startswith(("PAPER_", "LLM_", "OLLAMA_", "VERTEX_AI", "LOCAL_LLM")):
            monkeypatch.delenv(name)
    for state in (client._quirks, client._usage, client._semaphores, client._served_models):
        state.clear()
    reset_backends()
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)


class FakeServer:
    """An HTTP server that records requests and answers with `reply(path, body)`.

    reply returns (status, payload); payload is JSON, or bytes sent as they are.
    """

    def __init__(self):
        self.requests = []
        self.reply = lambda path, body: (404, {"error": "no reply set"})
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self):
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length)) if length else {}
                fake.requests.append({"path": self.path, "body": body, "headers": self.headers})
                status, payload = fake.reply(self.path, body)
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                sse = raw.startswith((b"data:", b"event:"))
                self.send_header("content-type", "text/event-stream" if sse else "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_POST = do_GET = _handle

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def bodies(self):
        return [r["body"] for r in self.requests]


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def openai_reply(text, finish="stop"):
    """A streamed chat completion."""
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
    ]
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    lines = [f"data: {json.dumps({**base, **c})}\n\n" for c in chunks]
    return 200, ("".join(lines) + "data: [DONE]\n\n").encode()
