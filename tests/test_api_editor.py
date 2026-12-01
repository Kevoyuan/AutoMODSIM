"""Unit tests for the minimal OpenAI-compatible LLM API editor."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import pytest

from toporesearch import api_editor


def _stage_workspace(tmp_path: Path) -> None:
    (tmp_path / "program.md").write_text("# Program\nMinimize compliance.\n")
    (tmp_path / "design.py").write_text(
        "def propose_design(request):\n    return {'mask': request['domain']}\n"
    )
    (tmp_path / "history.json").write_text("[]\n")
    (tmp_path / "evidence.json").write_text("{}\n")


def test_parse_response_formats():
    code = "def propose_design(request):\n    return {'mask': request['domain']}\n"
    hyp, parsed = api_editor.parse_response(
        json.dumps({"hypothesis": "Use flange prior.", "design_py": code})
    )
    assert hyp == "Use flange prior."
    assert "def propose_design" in parsed

    fenced = f"```json\n{json.dumps({'hypothesis': 'Fenced JSON.', 'design_py': code})}\n```"
    hyp2, parsed2 = api_editor.parse_response(fenced)
    assert hyp2 == "Fenced JSON."
    assert "def propose_design" in parsed2

    md = f"Hypothesis: fallback markdown.\n\n```python\n{code}```\n"
    hyp3, parsed3 = api_editor.parse_response(md)
    assert "fallback markdown" in hyp3
    assert "def propose_design" in parsed3


def test_remote_requires_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stage_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rc = api_editor.main(["--base-url", "https://api.example.com/v1", "--model", "test"])
    assert rc == 2


def test_api_editor_local_mock_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stage_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    received = {}
    new_code = (
        "def propose_design(request):\n"
        "    return {'mask': request['domain'], 'params': {'v': 1}}\n"
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received["path"] = self.path
            received["auth"] = self.headers.get("Authorization")
            received["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
            reply = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"hypothesis": "Test hypothesis.", "design_py": new_code}
                            )
                        }
                    }
                ]
            }
            payload = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rc = api_editor.main(
            ["--base-url", f"http://127.0.0.1:{port}/v1", "--model", "local-coder"]
        )
    finally:
        server.shutdown()
        server.server_close()

    assert rc == 0
    assert received["path"] == "/v1/chat/completions"
    assert received["auth"] is None
    assert received["body"]["model"] == "local-coder"
    assert (tmp_path / "hypothesis.md").read_text().strip() == "Test hypothesis."
    assert "'v': 1" in (tmp_path / "design.py").read_text()


def test_api_editor_rejects_invalid_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stage_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        api_editor,
        "call_chat_api",
        lambda *a, **kw: json.dumps({"hypothesis": "Bad", "design_py": "def other(): pass"}),
    )
    rc = api_editor.main(["--base-url", "http://localhost:11434/v1", "--model", "m"])
    assert rc == 2
