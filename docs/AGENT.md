# Chat agent, MCP, A2A and human approval

```mermaid
flowchart LR
  P[Person: chat page] --> C[Chat agent<br/>plan, act, answer]
  X[Other agent] -->|A2A| C
  C -->|MCP client| M[MCP server<br/>library tools]
  C -->|MCP client| O[Outside MCP servers]
  Y[MCP client app] -->|MCP| M
  C --> G{Approval gate}
  M --> G
  G -->|person clicks Approve| D[Stored action runs once]
```

## Try it

1. Copy the new lines from `.env.example` into `.env`, then run `pip install -e ".[dev]"`.
2. Run `pytest`, then `uvicorn app.main:app`, and open http://localhost:8000.
3. Add a file and ask about it. Ask "which files do I have?", then "delete <file name>".
   The file stays until you press **Approve**.

**MCP over HTTP:** set `AGENT_TOKENS`, then connect a client to `http://localhost:8000/mcp` with
`Authorization: Bearer <token>`.
**MCP over stdio:** `python -m app.mcp_server`. With `QDRANT_URL=local` only one process can open the
index, so use HTTP while the API is running, or run the Qdrant server.
**A2A:** the card is at `/.well-known/agent-card.json` and JSON-RPC is at `/a2a`, with the same tokens.

## How it works

| Part | File |
|---|---|
| Plan, call tools, answer; chat memory | `app/agent/chat.py` |
| MCP client: our server and outside servers | `app/agent/hub.py` |
| MCP server | `app/mcp_server.py` |
| A2A server | `app/a2a_server.py` |
| Approval gate | `app/services/approvals.py` |
| Tests over the real protocols | `tests/test_agent.py` |

## Questions to be ready for

- **Why not let the model ask "are you sure?"** A model can be tricked by text inside a file. Here it can
  only create a request, and code runs the action after a person clicks.
- **What exactly is approved?** The stored tool and arguments. Nothing is regenerated after approval.
- **What if someone clicks twice?** One conditional `UPDATE ... WHERE status='pending'` lets a single click win.
- **What if the server restarts?** Approvals are in the database, so pending ones are still there.
- **Can another agent approve through A2A or MCP?** No. Neither has an approve operation. The A2A task stays
  at `INPUT_REQUIRED`.
- **Why not trust an outside tool that says it is read-only?** That hint comes from the server being judged.
  Only this app's allow list skips approval.
- **MCP or A2A?** MCP gives an agent tools. A2A lets one agent hand a whole task to another.

## Limits

- `X-User-Id` is still a placeholder login. Anyone who can reach the REST API can act as any user, which
  includes approving and deleting. Add real login (JWT/OIDC) in `app/api/deps.py` and `approving_user`
  before putting this on the internet.
- A2A tasks are kept in memory and are lost on restart. The approvals behind them are not.
- If the server stops in the middle of an approved action, it stays `executing` and is not retried.
- Outside MCP servers use one shared token for all users.
