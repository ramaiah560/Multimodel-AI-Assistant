"""MCP server: the user's library as tools for any MCP client.

  HTTP   mounted at /mcp by app.main (bearer token from AGENT_TOKENS)
  stdio  python -m app.mcp_server   (user from MCP_OWNER)

`delete_source` never deletes. It files an approval request that a person answers in the
web page. There is deliberately no MCP tool that approves.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.types import ToolAnnotations

from app.config import get_settings
from app.query.citations import locator
from app.services import approvals, sources

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def create_mcp_server(get_owner: Callable[[Context], str]) -> MCPServer:
    server = MCPServer("multimodal-assistant", version="0.2.0", log_level="WARNING", instructions=(
        "Search and read a person's documents, images, audio and video. "
        "Deleting needs that person's approval in the web page."))

    @server.tool(annotations=READ_ONLY)
    def search_documents(query: str, ctx: Context, limit: int = 5) -> list[dict[str, Any]]:
        """Search text, tables, transcripts and image captions. Returns passages with their location."""
        from app.retrieval.retriever import HybridRetriever
        hits = HybridRetriever().retrieve(query, get_owner(ctx)).text_hits[: max(1, min(limit, 20))]
        return [{"source_id": h.source_id, "location": locator(h), "kind": h.kind,
                 "text": h.text[:1500]} for h in hits]

    @server.tool(annotations=READ_ONLY)
    def list_sources(ctx: Context) -> list[dict[str, Any]]:
        """List uploaded files with their id, type and processing status."""
        return [{"id": str(s.id), "filename": s.filename, "type": s.modality.value,
                 "status": s.status.value, "chunks": s.chunk_count}
                for s in sources.list_sources(get_owner(ctx))]

    @server.tool(annotations=READ_ONLY)
    def read_source(source_id: str, ctx: Context) -> str:
        """Read the extracted text of one file (first 8,000 characters)."""
        return sources.read_source(get_owner(ctx), source_id)

    @server.tool(annotations=ToolAnnotations(destructive_hint=True, open_world_hint=False))
    def delete_source(source_id: str, ctx: Context) -> dict[str, Any]:
        """Ask the owner to approve permanently deleting one file. Nothing is deleted until they approve."""
        a = approvals.request_delete(get_owner(ctx), source_id, origin="mcp")
        return {"status": "approval_required", "approval_id": a["id"], "summary": a["summary"],
                "next": "The owner must approve in the web page. Then call check_approval."}

    @server.tool(annotations=READ_ONLY)
    def check_approval(approval_id: str, ctx: Context) -> dict[str, Any]:
        """Check whether a requested action was approved, rejected or has expired."""
        a = approvals.get(get_owner(ctx), approval_id)
        return {k: a[k] for k in ("id", "status", "summary", "result")}

    return server


def main() -> None:
    from app.storage.db import init_db
    init_db()
    owner = get_settings().mcp_owner
    create_mcp_server(lambda _ctx: owner).run("stdio")


if __name__ == "__main__":
    main()
