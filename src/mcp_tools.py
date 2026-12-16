"""GA3: the agent's retrieval through MCP. One stdio session stays open, so the server
(and its models) start once, not on every call."""
from __future__ import annotations

import asyncio
import inspect
import json
import sys
import threading

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.client import stdio as mcp_stdio

SERVER = {"qasper": {"command": sys.executable, "args": ["src/mcp_server.py"], "transport": "stdio"}}


def parse(result):
    """Tool results arrive as text content blocks holding JSON (one block per list item); return plain
    Python values. Depending on the langchain-mcp-adapters version a block is a str, a dict or an object."""
    out = []
    for block in [result] if isinstance(result, str) else result:
        text = block if isinstance(block, str) else block.get("text") if isinstance(block, dict) else block.text
        value = json.loads(text)
        out.extend(value) if isinstance(value, list) else out.append(value)
    return out


def server_log_to_file(path: str = "mcp_server.log") -> None:
    """In Jupyter and Colab, sys.stderr has no file descriptor, so the MCP client cannot start the server
    process (io.UnsupportedOperation: fileno). Send the server's stderr to a log file instead."""
    try:
        sys.stderr.fileno()
        return
    except (AttributeError, OSError, ValueError):
        pass
    fn = getattr(mcp_stdio.stdio_client, "__wrapped__", mcp_stdio.stdio_client)   # under @asynccontextmanager
    names, defaults = list(inspect.signature(fn).parameters), list(fn.__defaults__)
    defaults[names.index("errlog") - (len(names) - len(defaults))] = open(path, "a", encoding="utf-8")
    fn.__defaults__ = tuple(defaults)


class MCPTools:
    """Keeps one MCP session open on a background event loop and exposes plain (sync) calls.
    The session is opened and closed inside one task, as the MCP client requires."""

    def __init__(self, servers: dict = SERVER, name: str = "qasper"):
        server_log_to_file()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.client, self.name, self.ready = MultiServerMCPClient(servers), name, threading.Event()
        self.task = asyncio.run_coroutine_threadsafe(self._run(), self.loop)
        for _ in range(300):
            if self.ready.wait(timeout=1):
                break
            if self.task.done():
                self.task.result()                         # the session failed to open: raise its real error now
        else:
            raise TimeoutError("MCP server did not start in 5 minutes; see mcp_server.log")

    async def _run(self):
        self.stop = asyncio.Event()
        async with self.client.session(self.name) as session:
            self.tools = {t.name: t for t in await load_mcp_tools(session)}
            self.ready.set()
            await self.stop.wait()

    def call(self, name: str, **args):
        fut = asyncio.run_coroutine_threadsafe(self.tools[name].ainvoke(args), self.loop)
        return parse(fut.result(timeout=300))

    def retrieve(self, paper_id: str, query: str, k: int | None = None) -> list[dict]:
        """Same inputs and outputs as retrieval.retrieve, served by the MCP server."""
        import config
        return self.call("get_evidence", paper_id=paper_id, question=query, k=k or config.RETRIEVE_K, rerank=False)

    def close(self):
        self.loop.call_soon_threadsafe(self.stop.set)
        self.task.result(timeout=60)
        self.loop.call_soon_threadsafe(self.loop.stop)
