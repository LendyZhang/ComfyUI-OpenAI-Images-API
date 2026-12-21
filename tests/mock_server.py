from __future__ import annotations

import base64
import io
import json
import threading
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image

GUFO_ONLY_FIELDS = frozenset(
    {"steps", "seed", "negative_prompt", "guidance_scale", "strength", "loras"}
)


def make_png_bytes(
    width: int = 64,
    height: int = 64,
    *,
    color: tuple[int, int, int] = (200, 80, 40),
    rgba_transparent_corner: bool = False,
) -> bytes:
    if rgba_transparent_corner:
        arr = np.zeros((height, width, 4), dtype=np.uint8)
        arr[:, :, 0] = color[0]
        arr[:, :, 1] = color[1]
        arr[:, :, 2] = color[2]
        arr[:, :, 3] = 255
        arr[: height // 2, : width // 2, 3] = 0
        img = Image.fromarray(arr, mode="RGBA")
    else:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = color[0]
        arr[:, :, 1] = color[1]
        arr[:, :, 2] = color[2]
        img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    json_body: dict[str, Any] | None = None
    form_fields: dict[str, str] = field(default_factory=dict)
    files: list[tuple[str, str, str, bytes]] = field(default_factory=list)


def _parse_multipart(
    content_type: str, body: bytes
) -> tuple[dict[str, str], list[tuple[str, str, str, bytes]]]:
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=policy.default).parsebytes(raw_msg)
    form_fields: dict[str, str] = {}
    files: list[tuple[str, str, str, bytes]] = []

    if msg.is_multipart():
        for part in msg.iter_parts():
            field_name = part.get_param("name", header="content-disposition")
            if not field_name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename is not None:
                files.append(
                    (field_name, filename, part.get_content_type(), payload)
                )
            else:
                charset = part.get_content_charset() or "utf-8"
                form_fields[field_name] = payload.decode(charset)
    return form_fields, files


class MockImageServer:
    """Loopback HTTP mock server simulating Gufo and strict OpenAI endpoints."""

    def __init__(self, *, mode: str = "gufo") -> None:
        self.mode = mode
        self.requests: list[RecordedRequest] = []
        self.next_error: tuple[int, dict[str, Any] | str] | None = None
        self.return_url_response: bool = False
        self.models_payload: dict[str, Any] = {
            "object": "list",
            "data": [
                {"id": "Qwen-Image-2.1", "object": "model", "owned_by": "gufo"},
                {"id": "Qwen-Image-2.1-Turbo", "object": "model", "owned_by": "gufo"},
            ],
        }
        self.loras_payload: list[dict[str, Any]] = [
            {
                "name": "voxel",
                "alias": "voxel",
                "path": "Qwen-Image-2.1-Voxel-Style-3000.safetensors",
                "default_scale": None,
                "active_scale": 0.0,
            },
            {
                "name": "fix",
                "alias": "fix",
                "path": "qwen-image-2.1-fix-1.0-comfy.safetensors",
                "default_scale": 0.8,
                "active_scale": 0.8,
            },
        ]
        self._download_png = make_png_bytes(64, 64, color=(30, 140, 220))
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def root_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    @property
    def base_url(self) -> str:
        return f"{self.root_url}/v1"

    def clear_requests(self) -> None:
        self.requests.clear()

    def set_next_error(self, status_code: int, body: dict[str, Any] | str) -> None:
        self.next_error = (status_code, body)

    def start(self) -> "MockImageServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, data: Any) -> None:
                raw = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _maybe_inject_error(self) -> bool:
                if parent.next_error is not None:
                    status, body = parent.next_error
                    parent.next_error = None
                    if isinstance(body, dict):
                        self._send_json(status, body)
                    else:
                        raw = body.encode("utf-8")
                        self.send_response(status)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                    return True
                return False

            def _make_images_response(self, n: int, transparent: bool) -> dict[str, Any]:
                if parent.return_url_response:
                    return {
                        "created": 1700000000,
                        "data": [
                            {"url": f"{parent.root_url}/downloads/img_{i}.png"}
                            for i in range(n)
                        ],
                    }
                data = []
                for i in range(n):
                    png = make_png_bytes(
                        64,
                        64,
                        color=((50 + i * 40) % 255, 120, 180),
                        rgba_transparent_corner=transparent,
                    )
                    data.append({"b64_json": base64.b64encode(png).decode("ascii")})
                return {"created": 1700000000, "data": data}

            def do_GET(self) -> None:  # noqa: N802
                headers = {k: v for k, v in self.headers.items()}
                parent.requests.append(
                    RecordedRequest(method="GET", path=self.path, headers=headers)
                )
                if self._maybe_inject_error():
                    return
                if self.path == "/v1/models":
                    self._send_json(200, parent.models_payload)
                    return
                if self.path == "/sdapi/v1/loras":
                    self._send_json(200, parent.loras_payload)
                    return
                if self.path.startswith("/downloads/"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(parent._download_png)))
                    self.end_headers()
                    self.wfile.write(parent._download_png)
                    return
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

            def do_POST(self) -> None:  # noqa: N802
                headers = {k: v for k, v in self.headers.items()}
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                content_type = self.headers.get("Content-Type", "")

                if self._maybe_inject_error():
                    parent.requests.append(
                        RecordedRequest(method="POST", path=self.path, headers=headers)
                    )
                    return

                if self.path == "/v1/images/generations":
                    payload = json.loads(raw_body.decode("utf-8"))
                    parent.requests.append(
                        RecordedRequest(
                            method="POST",
                            path=self.path,
                            headers=headers,
                            json_body=payload,
                        )
                    )
                    if parent.mode == "strict_openai":
                        bad = sorted(GUFO_ONLY_FIELDS.intersection(payload.keys()))
                        if bad:
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "message": f"Unknown parameter(s): {', '.join(bad)}",
                                        "type": "invalid_request_error",
                                        "code": "unknown_parameter",
                                    }
                                },
                            )
                            return
                    n = int(payload.get("n", 1))
                    transparent = payload.get("background") == "transparent"
                    self._send_json(200, self._make_images_response(n, transparent))
                    return

                if self.path == "/v1/images/edits":
                    form_fields, files = _parse_multipart(content_type, raw_body)
                    parent.requests.append(
                        RecordedRequest(
                            method="POST",
                            path=self.path,
                            headers=headers,
                            form_fields=form_fields,
                            files=files,
                        )
                    )
                    if parent.mode == "strict_openai":
                        bad = sorted(GUFO_ONLY_FIELDS.intersection(form_fields.keys()))
                        if bad:
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "message": f"Unknown parameter(s): {', '.join(bad)}",
                                        "type": "invalid_request_error",
                                        "code": "unknown_parameter",
                                    }
                                },
                            )
                            return
                    if parent.mode == "gufo":
                        if "loras" in form_fields:
                            parsed_loras = json.loads(form_fields["loras"])
                            if not isinstance(parsed_loras, list):
                                self._send_json(
                                    400,
                                    {"error": {"message": "loras must be a JSON array"}},
                                )
                                return
                        for field_name, _, _, file_bytes in files:
                            if field_name == "mask":
                                with Image.open(io.BytesIO(file_bytes)) as mask_img:
                                    alpha = np.asarray(mask_img.getchannel("A"), dtype=np.uint8)
                                    if not np.any(alpha < 128):
                                        self._send_json(
                                            400,
                                            {"error": {"message": "Mask repaints no block"}},
                                        )
                                        return
                    n = int(form_fields.get("n", "1"))
                    transparent = form_fields.get("background") == "transparent"
                    self._send_json(200, self._make_images_response(n, transparent))
                    return

                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MockImageServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
