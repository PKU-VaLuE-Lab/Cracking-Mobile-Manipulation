"""In-process streamable-HTTP MCP server that wraps a :class:`Toolkit`.

The Codex CLI accepts streamable-HTTP MCP servers via
``mcp_servers.<name>.url``. This module builds an MCP
:class:`~mcp.server.lowlevel.Server` and serves it through a
:class:`~mcp.server.streamable_http_manager.StreamableHTTPSessionManager`
on a background uvicorn thread — no separate subprocess, no second
``Toolkit`` instance.

Usage::

    server = HttpMcpServer(toolkit)
    server.start()  # binds 127.0.0.1 on a free port
    codex_url = server.url   # e.g. "http://127.0.0.1:54321/mcp/"
    ...
    server.stop()
"""
from __future__ import annotations

import asyncio
import os
import socket
import threading
from typing import Any

import httpx

import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("mcp_http")

SERVER_NAME = "rpent"


#: Hard ceiling on image blocks per tool result. The codex binary owns the
#: conversation transcript, so an image we emit stays in context for every later
#: request and cannot be retracted -- the only lever is emitting fewer. One
#: measured run reached 9.39M input tokens over 91 tool calls; the sweep total was
#: 291M. Unlike the api planner (see api_loop._prune_history_images) this path had
#: no bound at all.
MAX_IMAGES_PER_RESULT = int(os.environ.get("RPENT_MCP_MAX_IMAGES_PER_RESULT", "3"))

_WIDE_IMAGE_TOOLS = {"recall", "recall_memory"}
MAX_IMAGES_WIDE = int(os.environ.get("RPENT_MCP_MAX_IMAGES_WIDE", "16"))


def max_images_for(tool_name: str) -> int:
    """Per-result image allowance for ``tool_name``."""
    return MAX_IMAGES_WIDE if tool_name in _WIDE_IMAGE_TOOLS else MAX_IMAGES_PER_RESULT


def _toolkit_to_mcp_content(
    tr: Any,
    *,
    no_images: bool = False,
    max_images: int = MAX_IMAGES_PER_RESULT,
) -> tuple[list[types.TextContent | types.ImageContent], bool]:
    """Translate a :class:`ToolResult` into MCP content blocks + isError."""
    blocks = getattr(tr, "content_blocks", None)
    if blocks is None:
        return [types.TextContent(type="text", text=str(tr))], False

    out: list[types.TextContent | types.ImageContent] = []
    images = 0
    dropped = 0
    for block in blocks:
        block_type = block.get("type")
        if block_type == "text":
            out.append(types.TextContent(type="text", text=block.get("text", "")))
        elif block_type == "image":
            if no_images or images >= max_images:
                dropped += 1
                continue
            src = block.get("source", {})
            out.append(
                types.ImageContent(
                    type="image",
                    data=src.get("data", ""),
                    mimeType=src.get("media_type", "image/png"),
                )
            )
            images += 1
    if dropped:
        # Say so, so the model knows a view exists and can request it, rather
        # than concluding the camera is broken.
        out.append(types.TextContent(
            type="text",
            text=f"[{dropped} image(s) omitted from this result to bound context.]",
        ))
    result_dict = getattr(tr, "result", None)
    is_error = isinstance(result_dict, dict) and bool(result_dict.get("error"))
    return out, is_error


def _strip_mcp_prefix(name: str) -> str:
    """``mcp__rpent__mcp_list_dir`` -> ``mcp_list_dir`` ; passthrough."""
    prefix = f"mcp__{SERVER_NAME}__"
    if name.startswith(prefix):
        return name[len(prefix):]
    return name


def _build_asgi_app(toolkit: Toolkit, *, no_images: bool = False) -> Any:
    """Build a raw ASGI3 app wrapping an MCP ``Server`` + streamable HTTP."""
    mcp_app: Server = Server(SERVER_NAME, version="0.1.0")

    @mcp_app.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools: list[types.Tool] = []
        for spec in toolkit.get_tools_spec():
            tools.append(
                types.Tool(
                    name=str(spec["name"]),
                    description=str(spec.get("description", "")),
                    inputSchema=spec.get("input_schema", {"type": "object"}),
                )
            )
        return tools

    @mcp_app.call_tool()
    async def _call_tool(
        name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        lookup = _strip_mcp_prefix(name)
        tr = await asyncio.get_running_loop().run_in_executor(
            None, toolkit.execute_tool, lookup, arguments or {}
        )
        content, is_error = _toolkit_to_mcp_content(
            tr,
            no_images=no_images,
            max_images=max_images_for(lookup),
        )
        return types.CallToolResult(content=content, isError=is_error)

    session_manager = StreamableHTTPSessionManager(
        app=mcp_app,
        stateless=True,
        json_response=True,
    )

    # minimal ASGI wrapper
    async def asgi_app(
        scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    async with session_manager.run():
                        await send({"type": "lifespan.startup.complete"})
                        shutdown_event = await receive()
                        # Use an explicit check rather than ``assert`` —
                        # ``python -O`` strips asserts and would turn a
                        # protocol violation into a silent mis-handle.
                        if shutdown_event["type"] != "lifespan.shutdown":
                            break
                        await send({"type": "lifespan.shutdown.complete"})
                    break
                elif event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    break
            return
        if scope["type"] == "http":
            await session_manager.handle_request(scope, receive, send)

    return asgi_app


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _wait_for_ready(url: str, *, timeout_s: float) -> None:
    """POST an MCP ``initialize`` request, retrying connection failures."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "hc", "version": "0"},
        },
    }
    transport = httpx.HTTPTransport(retries=10)
    with httpx.Client(transport=transport, timeout=httpx.Timeout(timeout_s, connect=2)) as c:
        resp = c.post(url, json=body, headers={"Accept": "application/json"})
        body_preview = resp.text[:200]
        if not (resp.is_success and "result" in resp.json()):
            raise RuntimeError(
                f"HttpMcpServer not ready: code: {resp.status_code}; content: {body_preview}"
            )


class HttpMcpServer:
    """Run an in-process streamable-HTTP MCP server over a Toolkit.

    The server runs on a background daemon thread with its own asyncio loop;
    callers must invoke :meth:`start` before reading :attr:`url` and
    :meth:`stop` to release the port before the process exits.
    """

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        path: str = "/mcp",
        no_images: bool = False,
    ) -> None:
        self._toolkit = toolkit
        self._no_images = bool(no_images)
        self._host = host
        self._port = port or _pick_free_port(host)
        self._path = path if path.startswith("/") else f"/{path}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}{self._path}/"

    def start(self, *, ready_timeout_s: float = 30.0) -> str:
        """Launch uvicorn in a background thread and block until it's serving."""
        if self._thread is not None:
            return self.url

        app = _build_asgi_app(self._toolkit, no_images=self._no_images)

        config = uvicorn.Config(
            app,
            host=self._host,
            port=self._port,
            log_level="warning",
            access_log=False,
            lifespan="on",
        )
        self._server = uvicorn.Server(config)

        self._thread = threading.Thread(
            target=self._server.run, name="mcp-http-server", daemon=True
        )
        self._thread.start()

        _wait_for_ready(self.url, timeout_s=ready_timeout_s)
        logger.info("HttpMcpServer ready at %s", self.url)
        return self.url

    def stop(self, *, timeout_s: float = 5.0) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                logger.warning(
                    "HttpMcpServer thread did not exit within %.1fs; "
                    "leaving references intact",
                    timeout_s,
                )
        self._server = None
        self._thread = None
