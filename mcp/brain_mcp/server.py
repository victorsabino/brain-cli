"""FastMCP stdio server exposing 9 tools over brain.py's personal knowledge DB."""
from __future__ import annotations

import hmac
import json as _json
import os
import sys

from fastmcp import FastMCP
from fastmcp.server.auth import AccessToken, TokenVerifier

from brain_mcp import adapter
from brain_mcp.errors import BrainError, BrainInvalidInput

mcp = FastMCP("brain-mcp")

MAX_LIMIT = 100
MAX_BUDGET = 8000
MIN_TOKEN_LEN = 32


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(int(n), hi))


def _not_found(uid: str) -> dict:
    return {
        "found": False,
        "uid": uid,
        "message": f"no memory with uid {uid}; uids come from brain_search or brain_context results",
    }


@mcp.tool
def brain_save(
    title: str,
    content: str,
    type: str = "note",
    project: str | None = None,
    area: str | None = None,
    tags: list[str] | None = None,
    abstract: str | None = None,
    anchor: str | None = None,
    identity: str | None = None,
    source_file: str | None = None,
    force: bool = False,
    status: str | None = None,
    priority: str | None = None,
    energy: str | None = None,
    points: int | None = None,
    due_at: str | None = None,
    external_ref: str | None = None,
    parent_uid: str | None = None,
) -> dict:
    """Store a durable fact in the personal knowledge base so it survives this session. `type` is one of learning, decision, bug, snippet, note, task, person, project. Write `content` as the WHY behind a fact, not a transcript. `abstract` is a one-sentence summary — it is the only line `brain_context` injects, so write it. `anchor` is the entity the fact is about (a client, repo, person, system) and groups related lessons. Identical title+content is rejected as a duplicate and returns the existing uid; use `force=true` to override. Returns the new uid. Prefer `brain_remember` for agent-captured facts: it checks for an existing similar memory first; this tool is a blind save."""
    brain = adapter.get_brain()
    if type not in brain.CANONICAL_TYPES:
        raise BrainInvalidInput(
            f"unknown type '{type}'. Valid: {sorted(brain.CANONICAL_TYPES)}"
        )
    ns = adapter.ns_save(
        title=title, content=content, type=type,
        project=project or "", area=area or "", tags=tags or [],
        abstract=abstract, anchor=anchor, identity=identity,
        source_file=source_file or "", force=force,
        status=status, priority=priority, energy=energy, points=points,
        due_at=due_at, external_ref=external_ref, parent_uid=parent_uid,
    )
    rc, out, err = adapter._run(brain.cmd_save, ns)
    if rc == 0:
        return {"status": "saved", "uid": out.strip()}
    if rc == 2:
        return {
            "status": "duplicate",
            "uid": out.strip(),
            "message": "identical title+content already stored; pass force=true to save anyway",
        }
    raise BrainInvalidInput(err.strip().lstrip("✗ ").strip() or err.strip())


@mcp.tool
def brain_search(
    query: str,
    limit: int = 10,
    type: list[str] | None = None,
    project: str | None = None,
    since_days: int | None = None,
    compact: bool = False,
    include_invalid: bool = False,
    as_of: str | None = None,
    explain: bool = False,
) -> dict:
    """Search the personal knowledge base by meaning and keyword together (BM25 + embeddings, fused). Use half-remembered phrasing freely — it matches on meaning, not exact words. Returns uid + title + a 300-char snippet, ranked; call `brain_get` for the full body of the few that matter. Filter with `type`, `project`, or `since_days`. Invalidated (superseded) memories are hidden unless `include_invalid=true`; `as_of="YYYY-MM-DD"` time-travels to what was believed true then. An empty query lists the newest memories matching the filters."""
    limit = _clamp(limit, 1, MAX_LIMIT)
    brain = adapter.get_brain()
    ns = adapter.ns_search(
        query=query, limit=limit, type=type, project=project,
        since_days=since_days, compact=compact,
        include_invalid=include_invalid, as_of=as_of, explain=explain,
        no_semantic=False, rerank=False, json=True,
    )
    rc, out, err = adapter._run(brain.cmd_search, ns)
    if rc != 0:
        raise BrainError(err.strip() or f"brain search failed (rc={rc})")
    results = _json.loads(out) if out.strip() else []
    return {
        "query": query,
        "count": len(results),
        "results": results,
        "semantic": bool(brain._vec_loaded),
        "truncated": len(results) == limit,
    }


@mcp.tool
def brain_get(uid: str) -> dict:
    """Fetch one memory in full by its uid (from `brain_search` or `brain_context`). Returns the complete content plus tags, project, anchor, and whether it has been invalidated or superseded by a newer memory. Reading a memory also records that it was useful, which feeds search ranking — so prefer this over re-searching for something you already located."""
    brain = adapter.get_brain()
    ns = adapter.ns_get(uid=uid, json=True)
    rc, out, err = adapter._run(brain.cmd_get, ns)
    if rc != 0:
        return _not_found(uid)
    return _json.loads(out)


@mcp.tool
def brain_context(
    query: str,
    budget: int = 2000,
    limit: int = 20,
    type: list[str] | None = None,
    project: str | None = None,
    since_days: int | None = None,
    include_blocks: bool = True,
) -> dict:
    """Get a compact, token-budgeted briefing of everything the knowledge base knows that is relevant to a topic — one-line abstracts, not full bodies — plus any pinned always-on facts. Call this once at the start of work on a project or task, using the project name or task description as the query, then `brain_get` the specific uids that matter. `budget` is a hard cap in tokens (default 2000, max 8000) so this can never flood the context window."""
    if not query.strip():
        raise BrainInvalidInput("query required (e.g. the project name or current task)")
    budget = _clamp(budget, 100, MAX_BUDGET)
    limit = _clamp(limit, 1, MAX_LIMIT)
    brain = adapter.get_brain()
    ns = adapter.ns_context(
        query=query, budget=budget, limit=limit, type=type, project=project,
        since_days=since_days, no_semantic=False,
        no_blocks=not include_blocks, rerank=False, json=True,
    )
    rc, out, err = adapter._run(brain.cmd_context, ns)
    if rc != 0:
        raise BrainError(err.strip() or f"brain context failed (rc={rc})")
    out = out.strip()
    if not out.startswith("["):
        # cmd_context prints plain text ("(no brain memories matched: ...)")
        # even in --json mode when nothing matched.
        return {"query": query, "budget_tokens": budget, "count": 0, "memories": [], "blocks": []}
    raw = _json.loads(out)
    blocks = [e for e in raw if e.get("pinned")]
    memories = [e for e in raw if not e.get("pinned")]
    return {
        "query": query,
        "budget_tokens": budget,
        "blocks": blocks,
        "memories": memories,
        "count": len(memories),
    }


@mcp.tool
def brain_link(src: str, dst: str, kind: str) -> dict:
    """Record a typed relationship between two stored memories by uid. `kind` is one of: cites, caused_by, fixed_by, superseded_by, blocks, related_to, duplicate_of. Use it after saving a fix to point at the bug it fixed, or after replacing an outdated fact. `superseded_by` (src = OLD fact, dst = its replacement) also invalidates src so it stops ranking. Re-linking an existing pair is a no-op, not an error."""
    brain = adapter.get_brain()
    if kind not in brain.LINK_KINDS:
        raise BrainInvalidInput(f"invalid kind '{kind}'. Valid: {sorted(brain.LINK_KINDS)}")
    ns = adapter.ns_link(src=src, dst=dst, kind=kind)
    rc, out, err = adapter._run(brain.cmd_link, ns)
    if rc == 0:
        return {"status": "linked", "src": src, "dst": dst, "kind": kind}
    err = err.strip()
    if "already exists" in err:
        return {"status": "exists", "src": src, "dst": dst, "kind": kind}
    if "not found" in err:
        conn = brain.connect()
        missing = []
        if not conn.execute("SELECT 1 FROM memories WHERE uid = ?", (src,)).fetchone():
            missing.append(src)
        if not conn.execute("SELECT 1 FROM memories WHERE uid = ?", (dst,)).fetchone():
            missing.append(dst)
        conn.close()
        return {
            "found": False,
            "missing_uids": missing,
            "message": f"uid(s) not found: {', '.join(missing)}",
        }
    raise BrainError(err or f"brain link failed (rc={rc})")


@mcp.tool
def brain_remember(
    title: str,
    content: str,
    type: str = "learning",
    project: str | None = None,
    tags: list[str] | None = None,
    abstract: str | None = None,
    anchor: str | None = None,
    identity: str | None = None,
) -> dict:
    """Persist a durable fact the safe way: checks for an existing similar memory BEFORE saving. LIFECYCLE: remember -> (update | supersede) -> invalidate. Returns `status`: `saved` (new, includes uid); `known` (exact duplicate or recent echo, nothing written, uid of the existing memory); or `needs_decision` (a similar memory exists and nothing was written; the `packet` lists neighbors). On `needs_decision`: if it is the same topic with new detail call `brain_update(uid, append=...)`; if the old fact is now WRONG, save the corrected fact via `brain_save` then `brain_invalidate(old_uid, superseded_by=new_uid)`; if genuinely distinct, `brain_save`. Only persist what will be useful in 1+ months; write `content` as the WHY."""
    brain = adapter.get_brain()
    if type not in brain.CANONICAL_TYPES:
        raise BrainInvalidInput(f"unknown type '{type}'. Valid: {sorted(brain.CANONICAL_TYPES)}")
    ns = adapter.ns_reconcile(
        type=type, title=title, content=content, project=project or "",
        tags=tags or [], abstract=abstract, anchor=anchor, identity=identity,
    )
    rc, out, err = adapter._run(brain.cmd_reconcile, ns)
    if rc == 0:
        return {"status": "saved", "uid": out.strip()}
    packet = None
    try:
        packet = _json.loads(err[err.index("{"): err.rindex("}") + 1])
    except ValueError:
        pass
    if rc == 2:
        return {"status": "known", "uid": out.strip(), "packet": packet,
                "message": "already stored (duplicate or recently recalled); nothing written"}
    if rc == 3:
        return {"status": "needs_decision", "packet": packet,
                "message": "similar memory exists; nothing written. See the lifecycle in this tool's description."}
    raise BrainInvalidInput(err.strip().lstrip("✗ ").strip() or f"brain remember failed (rc={rc})")


@mcp.tool
def brain_update(
    uid: str,
    append: str | None = None,
    replace: str | None = None,
    abstract: str | None = None,
    reason: str | None = None,
) -> dict:
    """Merge new information into an existing memory instead of creating a near-duplicate. Use `append` to add a dated bullet (the usual case, e.g. after `brain_remember` returns `needs_decision`), `replace` to rewrite the whole content, or `abstract` to change the one-line summary. Exactly one of append/replace. If the old fact is simply WRONG, do not update it: save the corrected fact and call `brain_invalidate(old_uid, superseded_by=new_uid)`. Edit history is kept."""
    if append and replace is not None:
        raise BrainInvalidInput("use only one of append / replace")
    if not append and replace is None and not abstract:
        raise BrainInvalidInput("provide append, replace, or abstract")
    brain = adapter.get_brain()
    ns = adapter.ns_update(uid=uid, append=append, replace=replace, abstract=abstract, reason=reason)
    rc, out, err = adapter._run(brain.cmd_update, ns)
    if rc == 0:
        return {"status": "updated", "uid": uid, "message": out.strip()}
    if "not found" in err:
        return _not_found(uid)
    raise BrainInvalidInput(err.strip().lstrip("✗ ").strip() or f"brain update failed (rc={rc})")


@mcp.tool
def brain_invalidate(
    uid: str,
    superseded_by: str | None = None,
    reason: str | None = None,
    undo: bool = False,
) -> dict:
    """Mark a memory as no longer true, so it stops appearing in search and context. Never deletes: history stays and `brain_search(include_invalid=true)` still finds it. Pass `superseded_by` (uid of the corrected memory) when a newer fact replaces it, `reason` otherwise. `undo=true` restores a wrongly invalidated memory. End of the lifecycle: remember -> update/supersede -> invalidate."""
    brain = adapter.get_brain()
    ns = adapter.ns_invalidate(uid=uid, reason=reason, superseded_by=superseded_by, undo=undo)
    rc, out, err = adapter._run(brain.cmd_invalidate, ns)
    if rc == 0:
        return {"status": "revalidated" if undo else "invalidated", "uid": uid,
                "superseded_by": superseded_by, "message": out.strip()}
    if "not found" in err:
        return {"found": False, "uid": uid, "message": err.strip().lstrip("✗ ").strip()}
    raise BrainInvalidInput(err.strip().lstrip("✗ ").strip() or f"brain invalidate failed (rc={rc})")


@mcp.tool
def brain_feedback(uid: str, signal: str, note: str | None = None) -> dict:
    """Tell the knowledge base that a memory you just used was genuinely useful (`up`) or misleading (`down`). This adjusts its search ranking slightly. Use `down` for low-quality/off-target; a factually WRONG memory should instead be superseded: `brain_remember` the corrected fact, then `brain_invalidate(old_uid, superseded_by=new_uid)`. `note` records why."""
    if signal not in ("up", "down"):
        raise BrainInvalidInput(f"invalid signal '{signal}'. Valid: ['up', 'down']")
    brain = adapter.get_brain()
    ns = adapter.ns_feedback(uid=uid, signal=signal, note=note)
    rc, out, err = adapter._run(brain.cmd_feedback, ns)
    if rc != 0:
        return _not_found(uid)
    conn = brain.connect()
    row = conn.execute(
        "SELECT COALESCE(SUM(f.signal), 0) FROM memory_feedback f "
        "JOIN memories m ON m.id = f.memory_id WHERE m.uid = ?",
        (uid,),
    ).fetchone()
    conn.close()
    net = row[0] if row else 0
    return {"status": "recorded", "uid": uid, "signal": signal, "net": net}


class _ConstantTimeVerifier(TokenVerifier):
    """Single static bearer token, compared in constant time."""

    def __init__(self, token: str):
        super().__init__()
        self._token = token.encode()

    async def verify_token(self, token: str):
        if hmac.compare_digest(token.encode(), self._token):
            return AccessToken(token=token, client_id="brain-mcp-owner", scopes=[])
        return None


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost")


def main() -> None:
    adapter._load_brain(os.environ.get("BRAIN_DB"))
    adapter.ensure_db()
    transport = os.environ.get("BRAIN_MCP_TRANSPORT", "stdio")
    if transport == "http":
        token = os.environ.get("BRAIN_MCP_TOKEN")
        if not token:
            raise SystemExit(
                "BRAIN_MCP_TRANSPORT=http requires BRAIN_MCP_TOKEN to be set "
                "(a bearer token guarding the HTTP endpoint) — refusing to "
                "start unauthenticated. Generate one with: "
                'python3 -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        if len(token) < MIN_TOKEN_LEN:
            raise SystemExit(
                f"BRAIN_MCP_TOKEN must be at least {MIN_TOKEN_LEN} characters; "
                'generate one with: python3 -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        host = os.environ.get("BRAIN_MCP_HOST", "127.0.0.1")
        if not _is_loopback(host):
            if os.environ.get("BRAIN_MCP_ALLOW_REMOTE") != "1":
                raise SystemExit(
                    f"refusing to bind {host}: non-loopback host needs BRAIN_MCP_ALLOW_REMOTE=1. "
                    "This server has NO TLS; token and memory content would travel in plaintext. "
                    "Put it behind a TLS-terminating proxy or an SSH tunnel."
                )
            print(f"WARNING: binding {host} without TLS; use a TLS proxy.", file=sys.stderr)
        mcp.auth = _ConstantTimeVerifier(token)
        port = int(os.environ.get("BRAIN_MCP_PORT", "8000"))
        mcp.run(transport="streamable-http", host=host, port=port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
