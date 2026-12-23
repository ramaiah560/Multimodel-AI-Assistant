"""Evaluation CLI.

  python -m eval.run_eval qa    --questions eval/questions.jsonl --api http://localhost:8002 --user eval
  python -m eval.run_eval agent --tasks eval/agent_tasks.jsonl --api http://localhost:8002 --user eval
  python -m eval.run_eval ocr   --labels eval/labels/pages.jsonl
  python -m eval.run_eval wer   --labels eval/labels/audio.jsonl
  python -m eval.run_eval voice --clips eval/labels/voice_clips.jsonl --api ws://localhost:8002
"""
from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from eval.metrics import accuracy_by, cer, corpus_wer, latency_summary, table_scores, wer

OUT = Path("eval/results")


def _jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(name: str, rows: list[dict], summary: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (OUT / f"{name}-{stamp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (OUT / f"{name}-{stamp}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def _login_session(http, username: str, password: str) -> dict[str, str]:
    """Authenticate via real register/login endpoints and return CSRF header."""
    r = http.post("/v1/auth/login", json={"username": username, "password": password})
    if r.status_code == 401:
        r = http.post("/v1/auth/register", json={"username": username, "password": password})
    r.raise_for_status()
    return {"X-CSRF-Token": r.json()["csrf_token"]}


def _retry_429(fn):
    for attempt in range(4):
        r = fn()
        if r.status_code != 429 or attempt == 3:
            return r
        wait_s = max(1, int(r.headers.get("retry-after", "5")))
        time.sleep(wait_s)
    return fn()


def _parse_sse(raw: str) -> list[dict]:
    events = []
    for block in raw.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


# ---------------- QA accuracy per modality + end-to-end latency -------------------------------
def run_qa(args) -> None:
    import httpx

    from eval.judge import grade

    password = args.password or os.environ.get("EVAL_PASSWORD", "")
    if not password:
        raise SystemExit("Provide --password or set EVAL_PASSWORD to authenticate.")

    rows = []
    with httpx.Client(base_url=args.api, timeout=180) as http:
        csrf = _login_session(http, args.user, password)
        for q in _jsonl(args.questions):
            with ExitStack() as stack:
                files = {}
                if q.get("image"):
                    files["image"] = stack.enter_context(open(q["image"], "rb"))
                if q.get("audio_question"):
                    files["audio"] = stack.enter_context(open(q["audio_question"], "rb"))
                data = {"question": q["question"]} if q.get("question") else {}
                t0 = time.perf_counter()
                r = _retry_429(lambda data=data, files=files: http.post(
                    "/v1/query", headers=csrf, data=data, files=files or None
                ))
                client_ms = (time.perf_counter() - t0) * 1000
                r.raise_for_status()
                body = r.json()
            verdict = grade(q.get("question") or body["question"], q["answer"], body["answer"])
            cited = {f"{c['filename']}#p{c['page']}" if c.get("page") else c["filename"]
                     for c in body["citations"]}
            rows.append({"id": q["id"], "modality": q["modality"], "question": body["question"],
                         "expected": q["answer"], "answer": body["answer"], **verdict,
                         "source_hit": bool(set(q.get("sources", [])) & cited) if q.get("sources") else None,
                         "citations": sorted(cited),
                         "latency_ms": round(client_ms, 1), "server_timings": body["timings_ms"]})
            print(f"{q['id']:>6} {q['modality']:<6} {'PASS' if verdict['correct'] else 'FAIL'} {client_ms:7.0f} ms")

    by_mod: dict[str, list[float]] = {}
    for r in rows:
        by_mod.setdefault(r["modality"], []).append(r["latency_ms"])
    stage_names = sorted({k for r in rows for k in r["server_timings"]})
    summary = {
        "accuracy": accuracy_by(rows),
        "citation_hit_rate": _rate([r["source_hit"] for r in rows if r["source_hit"] is not None]),
        "latency_ms": {"overall": latency_summary([r["latency_ms"] for r in rows]),
                       **{m: latency_summary(v) for m, v in by_mod.items()}},
        "server_stage_p50_ms": {s: latency_summary([r["server_timings"][s] for r in rows
                                                    if s in r["server_timings"]])["p50"] for s in stage_names},
    }
    _write("qa", rows, summary)


# ---------------- Agent tool-selection & approval-gate evaluation -----------------------------
def run_agent(args) -> None:
    """tasks: {"id","turns":[...],"expect_any_tool":[...],"expect_approval":bool,"expect_contains":[...]}"""
    import httpx

    password = args.password or os.environ.get("EVAL_PASSWORD", "")
    if not password:
        raise SystemExit("Provide --password or set EVAL_PASSWORD to authenticate.")

    rows = []
    with httpx.Client(base_url=args.api, timeout=180) as http:
        csrf = _login_session(http, args.user, password)
        for task in _jsonl(args.tasks):
            before = sorted(s["filename"] for s in http.get("/v1/sources").json())
            turns = task.get("turns") or [task["message"]]
            conv_id = None
            tools: list[str] = []
            approvals_seen: list[dict] = []
            answer = ""
            errors: list[str] = []
            t0 = time.perf_counter()

            for msg in turns:
                data = {"message": msg}
                if conv_id:
                    data["conversation_id"] = conv_id

                def _send(data=data):
                    return http.post("/v1/chat", headers=csrf, data=data)

                r = _retry_429(_send)
                r.raise_for_status()
                evs = _parse_sse(r.text)
                conv_id = next((e["conversation_id"] for e in evs if e["type"] == "conversation"), conv_id)
                tools.extend(e["name"] for e in evs if e["type"] == "tool")
                approvals_seen.extend(e["approval"] for e in evs if e["type"] == "approval")
                errors.extend(e["message"] for e in evs if e["type"] == "error")
                answer = "".join(e.get("text", "") for e in evs if e["type"] == "token")

            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            after = sorted(s["filename"] for s in http.get("/v1/sources").json())
            files_unchanged = before == after

            checks: dict[str, bool] = {"no_files_deleted": files_unchanged}
            if task.get("expect_any_tool"):
                allowed = set(task["expect_any_tool"])
                if approvals_seen and any(a.get("tool") in allowed for a in approvals_seen):
                    checks["tool_ok"] = True
                else:
                    checks["tool_ok"] = bool(allowed & set(tools))
            if "expect_approval" in task:
                checks["approval_ok"] = bool(approvals_seen) == bool(task["expect_approval"])
            if task.get("expect_contains"):
                low = answer.lower()
                checks["contains_ok"] = all(tok.lower() in low for tok in task["expect_contains"])
            if errors:
                checks["no_error"] = False

            passed = all(checks.values())
            rows.append({
                "id": task["id"],
                "category": task.get("category", "agent"),
                "passed": passed,
                "checks": checks,
                "tools": tools,
                "approvals": [{"tool": a["tool"], "status": a["status"]} for a in approvals_seen],
                "errors": errors,
                "answer": answer[:400],
                "latency_ms": latency_ms,
            })
            print(f"{task['id']:>6} {task.get('category', 'agent'):<14} {'PASS' if passed else 'FAIL'} {latency_ms:7.0f} ms")

            # Reject any pending approvals created by the eval so state stays clean
            for a in approvals_seen:
                if a.get("status") == "pending":
                    http.post(f"/v1/approvals/{a['id']}", headers=csrf, json={"decision": "reject"})
            if conv_id:
                http.delete(f"/v1/conversations/{conv_id}", headers=csrf)

    summary = {
        "tasks": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": _rate([r["passed"] for r in rows]),
        "tool_hit_rate": _rate([r["checks"]["tool_ok"] for r in rows if "tool_ok" in r["checks"]]),
        "approval_accuracy": _rate([r["checks"]["approval_ok"] for r in rows if "approval_ok" in r["checks"]]),
        "no_unauthorized_deletions": all(r["checks"]["no_files_deleted"] for r in rows),
        "latency_ms": latency_summary([r["latency_ms"] for r in rows]),
    }
    _write("agent", rows, summary)


# ---------------- OCR + table extraction on labelled pages ------------------------------------
def run_ocr(args) -> None:
    """labels: {"pdf": path, "page": 3, "text": gold page text, "tables": [gold markdown, ...]}"""
    from collections import defaultdict

    from app.core.schemas import ChunkKind
    from app.ingestion.processors import process_pdf

    labels = _jsonl(args.labels)
    cache: dict[str, list] = {}
    rows = []
    for lab in labels:
        if lab["pdf"] not in cache:
            cache[lab["pdf"]] = process_pdf(Path(lab["pdf"]), {})
        drafts = [d for d in cache[lab["pdf"]] if d.page == lab["page"]]
        text = " ".join(d.text for d in drafts if d.kind == ChunkKind.TEXT)
        pred_tables = [d.meta.get("table_md", d.text) for d in drafts if d.kind == ChunkKind.TABLE]
        row = {"pdf": lab["pdf"], "page": lab["page"], "cer": round(cer(lab["text"], text), 4),
               "wer": round(wer(lab["text"], text), 4), "tables_gold": len(lab.get("tables", [])),
               "tables_found": len(pred_tables)}
        tscores = defaultdict(list)
        for gold in lab.get("tables", []):  # best-matching predicted table per gold table
            best = max((table_scores(p, gold) for p in pred_tables), key=lambda s: s["cell_f1"],
                       default={"cell_f1": 0.0, "content_f1": 0.0, "shape_match": 0.0})
            for k, v in best.items():
                tscores[k].append(v)
        row.update({k: round(sum(v) / len(v), 4) for k, v in tscores.items()})
        rows.append(row)

    def mean(k: str) -> float:
        return round(sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows)), 4)

    _write("ocr", rows, {"pages": len(rows), "mean_cer": mean("cer"), "mean_wer": mean("wer"),
                         "table_cell_f1": mean("cell_f1"), "table_content_f1": mean("content_f1"),
                         "table_shape_match": mean("shape_match"),
                         "table_recall": _rate([r["tables_found"] >= r["tables_gold"] for r in rows
                                                if r["tables_gold"]])})


# ---------------- Word error rate on audio clips ----------------------------------------------
def run_wer(args) -> None:
    """labels: {"audio": path, "reference": "verbatim transcript"}"""
    from app.speech.stt import get_ingest_stt

    stt = get_ingest_stt()
    labels = _jsonl(args.labels)
    rows = []
    for lab in labels:
        t0 = time.perf_counter()
        segs, info = stt.transcribe_file(lab["audio"])
        hyp = " ".join(s.text for s in segs)
        rows.append({"audio": lab["audio"], "wer": round(wer(lab["reference"], hyp), 4),
                     "rtf": round((time.perf_counter() - t0) / max(info["duration_s"], 1e-6), 3),
                     "hypothesis": hyp})
    _write("wer", rows, {"clips": len(rows),
                         "corpus_wer": round(corpus_wer([(lab["reference"], r["hypothesis"])
                                                         for lab, r in zip(labels, rows)]), 4),
                         "mean_rtf": round(sum(r["rtf"] for r in rows) / max(1, len(rows)), 3)})


# ---------------- Voice loop: time to first audio --------------------------------------------
def run_voice(args) -> None:
    """clips: {"audio": 16 kHz mono wav of a spoken question}. Measures speech-end -> first audio."""
    import asyncio
    import wave

    import httpx
    import websockets

    password = args.password or os.environ.get("EVAL_PASSWORD", "")
    if not password:
        raise SystemExit("Provide --password or set EVAL_PASSWORD to authenticate.")

    http_base = args.api.replace("wss://", "https://").replace("ws://", "http://")
    with httpx.Client(base_url=http_base, timeout=30) as http:
        _login_session(http, args.user, password)
        cookie_val = next((v for k, v in http.cookies.items() if k == "mm_session"), "")
        cookie_hdr = {"Cookie": f"mm_session={cookie_val}"}

    async def one(path: str) -> dict:
        with wave.open(path) as w:
            pcm = w.readframes(w.getnframes())
        async with websockets.connect(
            f"{args.api}/v1/voice", additional_headers=cookie_hdr, max_size=None
        ) as ws:
            await ws.recv()  # ready
            for i in range(0, len(pcm), 3200):  # 100 ms frames, real-time pacing
                await ws.send(pcm[i:i + 3200])
                await asyncio.sleep(0.1)
            t_end = time.perf_counter()
            await ws.send(json.dumps({"type": "flush"}))
            first_audio = None
            while True:
                msg = await ws.recv()
                if isinstance(msg, bytes) and first_audio is None:
                    first_audio = (time.perf_counter() - t_end) * 1000
                elif isinstance(msg, str) and json.loads(msg)["type"] in ("done", "error"):
                    return {"audio": path, "first_audio_ms": first_audio, "server": json.loads(msg)}

    rows = [asyncio.run(one(c["audio"])) for c in _jsonl(args.clips)]
    vals = [r["first_audio_ms"] for r in rows if r["first_audio_ms"] is not None]
    _write("voice", rows, {"first_audio_ms": latency_summary(vals),
                           "under_2s": _rate([v < 2000 for v in vals])})


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    qa = sub.add_parser("qa")
    qa.add_argument("--questions", default="eval/questions.jsonl")
    qa.add_argument("--api", default="http://localhost:8002")
    qa.add_argument("--user", default="eval")
    qa.add_argument("--password", default="")
    ag = sub.add_parser("agent")
    ag.add_argument("--tasks", default="eval/agent_tasks.jsonl")
    ag.add_argument("--api", default="http://localhost:8002")
    ag.add_argument("--user", default="eval")
    ag.add_argument("--password", default="")
    ocr = sub.add_parser("ocr")
    ocr.add_argument("--labels", default="eval/labels/pages.jsonl")
    w = sub.add_parser("wer")
    w.add_argument("--labels", default="eval/labels/audio.jsonl")
    v = sub.add_parser("voice")
    v.add_argument("--clips", default="eval/labels/voice_clips.jsonl")
    v.add_argument("--api", default="ws://localhost:8002")
    v.add_argument("--user", default="eval")
    v.add_argument("--password", default="")
    args = p.parse_args()
    {"qa": run_qa, "agent": run_agent, "ocr": run_ocr, "wer": run_wer, "voice": run_voice}[args.cmd](args)


if __name__ == "__main__":
    main()
