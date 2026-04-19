from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from types import ModuleType, SimpleNamespace


class _DummyTextContent:
    def __init__(self, text: str = "") -> None:
        self.text = text


class _DummyFastMCP:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def tool(self, name=None):  # type: ignore[no-untyped-def]
        def decorator(func):  # type: ignore[no-untyped-def]
            return func

        return decorator

    def run(self) -> None:
        return None


class _DummyClientSession:
    async def initialize(self) -> None:
        return None


class _DummyStdioServerParameters:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs


@asynccontextmanager
async def _dummy_stdio_client(*_args, **_kwargs):  # type: ignore[no-untyped-def]
    yield (None, None)


def _install_fake_mcp_modules() -> None:
    mcp_module = ModuleType("mcp")
    mcp_module.ClientSession = _DummyClientSession
    mcp_module.StdioServerParameters = _DummyStdioServerParameters
    mcp_module.types = SimpleNamespace(TextContent=_DummyTextContent)

    client_module = ModuleType("mcp.client")
    client_stdio_module = ModuleType("mcp.client.stdio")
    client_stdio_module.stdio_client = _dummy_stdio_client

    server_module = ModuleType("mcp.server")
    server_fastmcp_module = ModuleType("mcp.server.fastmcp")
    server_fastmcp_module.FastMCP = _DummyFastMCP

    sys.modules["mcp"] = mcp_module
    sys.modules["mcp.client"] = client_module
    sys.modules["mcp.client.stdio"] = client_stdio_module
    sys.modules["mcp.server"] = server_module
    sys.modules["mcp.server.fastmcp"] = server_fastmcp_module


_install_fake_mcp_modules()
