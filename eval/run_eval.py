"""Evaluation CLI.

  python -m eval.run_eval qa  --questions eval/questions.jsonl --api http://localhost:8000
  python -m eval.run_eval ocr --labels eval/labels/pages.jsonl
  python -m eval.run_eval wer --labels eval/labels/audio.jsonl
  python -m eval.run_eval voice --clips eval/labels/voice_clips.jsonl --api ws://localhost:8000

Targets from the spec: 60 QA questions (12 each: text, table, chart, image, audio),
20 hand-labelled pages for OCR/table extraction, 10 audio clips for WER, plus latency.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.metrics import accuracy_by, cer, corpus_wer, latency_summary, table_scores, wer

OUT = Path("eval/results")


def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _write(name: str, rows: list[dict], summary: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (OUT / f"{name}-{stamp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (OUT / f"{name}-{stamp}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ---------------- QA accuracy per modality + end-to-end latency -------------------------------
def run_qa(args) -> None:
    import httpx
    from eval.judge import grade

    rows = []
    with httpx.Client(base_url=args.api, timeout=120, headers={"X-User-Id": args.user}) as http:
        for q in _jsonl(args.questions):
            files = {}
            if q.get("image"):
                files["image"] = open(q["image"], "rb")
            if q.get("audio_question"):
                files["audio"] = open(q["audio_question"], "rb")
            data = {"question": q["question"]} if q.get("question") else {}
            t0 = time.perf_counter()
            r = http.post("/v1/query", data=data, files=files or None)
            client_ms = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            body = r.json()
            verdict = grade(q.get("question") or body["question"], q["answer"], body["answer"])
            cited = {f"{c['filename']}#p{c['page']}" if c.get("page") else c["filename"]
                     for c in body["citations"]}
            rows.append({"id": q["id"], "modality": q["modality"], "question": body["question"],
                         "expected": q["answer"], "answer": body["answer"], **verdict,
                         "source_hit": bool(set(q.get("sources", [])) & cited) if q.get("sources") else None,
                         "latency_ms": client_ms, "server_timings": body["timings_ms"]})
            print(f"{q['id']:>6} {q['modality']:<6} {'✓' if verdict['correct'] else '✗'} {client_ms:7.0f} ms")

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


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


# ---------------- OCR + table extraction on labelled pages ------------------------------------
def run_ocr(args) -> None:
    """labels: {"pdf": path, "page": 3, "text": gold page text, "tables": [gold markdown, ...]}"""
    from collections import defaultdict
    from app.ingestion.processors import process_pdf
    from app.core.schemas import ChunkKind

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

    mean = lambda k: round(sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows)), 4)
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
    rows = []
    for lab in _jsonl(args.labels):
        t0 = time.perf_counter()
        segs, info = stt.transcribe_file(lab["audio"])
        hyp = " ".join(s.text for s in segs)
        rows.append({"audio": lab["audio"], "wer": round(wer(lab["reference"], hyp), 4),
                     "rtf": round((time.perf_counter() - t0) / max(info["duration_s"], 1e-6), 3),
                     "hypothesis": hyp})
    _write("wer", rows, {"clips": len(rows),
                         "corpus_wer": round(corpus_wer([(l["reference"], r["hypothesis"])
                                                         for l, r in zip(_jsonl(args.labels), rows)]), 4),
                         "mean_rtf": round(sum(r["rtf"] for r in rows) / max(1, len(rows)), 3)})


# ---------------- Voice loop: time to first audio --------------------------------------------
def run_voice(args) -> None:
    """clips: {"audio": 16 kHz mono wav of a spoken question}. Measures speech-end -> first audio."""
    import asyncio
    import wave
    import websockets

    async def one(path: str) -> dict:
        with wave.open(path) as w:
            pcm = w.readframes(w.getnframes())
        async with websockets.connect(f"{args.api}/v1/voice?user={args.user}", max_size=None) as ws:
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
    qa = sub.add_parser("qa"); qa.add_argument("--questions", default="eval/questions.jsonl")
    qa.add_argument("--api", default="http://localhost:8000"); qa.add_argument("--user", default="eval")
    ocr = sub.add_parser("ocr"); ocr.add_argument("--labels", default="eval/labels/pages.jsonl")
    w = sub.add_parser("wer"); w.add_argument("--labels", default="eval/labels/audio.jsonl")
    v = sub.add_parser("voice"); v.add_argument("--clips", default="eval/labels/voice_clips.jsonl")
    v.add_argument("--api", default="ws://localhost:8000"); v.add_argument("--user", default="eval")
    args = p.parse_args()
    {"qa": run_qa, "ocr": run_ocr, "wer": run_wer, "voice": run_voice}[args.cmd](args)


if __name__ == "__main__":
    main()
