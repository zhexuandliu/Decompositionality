"""One OpenRouter call per True/False question (resumable; failed or changed questions are re-called on a re-run).

Usage:  OPENROUTER_API_KEY=... python eval_tf.py --batch single1 --model qwen/qwen3.8-27b [--reasoning default|on|off]

* The request is built from <digit>/inputs_<op>_<true|false>.json and the images only; answers.json is read only
  when scoring.
* --reasoning default (the default): the provider's default settings (no reasoning or temperature override) and a
  48,000-token output cap so long reasoning is not truncated.
  --reasoning on: reasoning explicitly enabled (for models that do not reason by default), otherwise as default.
  --reasoning off: reasoning disabled and temperature 0, as an interpretability run would use.
  Both ask for the top-5 logprobs of the answer token (P(True) is saved when the provider returns them); a request
  with logprobs that is refused is sent once more without them.
* --system sends <batch>/system_prompt.txt as a system message before the question.
* Responses go to <batch>/model_outputs/responses_<model>[_on|_off][_system].jsonl.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"


def questions(batch: Path) -> dict:
    """qid -> inputs file, e.g. D03_R_false -> single1/D03/inputs_R_false.json"""
    return {f"{f.parent.name}_{f.stem[len('inputs_'):]}": f for f in sorted(batch.glob("*/inputs_*.json"))}


def build_request(inputs: Path, system: str | None = None) -> dict:
    content = []
    for item in json.loads(inputs.read_text())["content"]:
        if item["type"] == "text":
            content.append({"type": "text", "text": item["text"]})
        else:
            b64 = base64.b64encode((inputs.parent / item["file"]).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    return {"messages": messages, "usage": {"include": True}}


def fingerprint(inputs: Path, system: str | None = None) -> str:
    h = hashlib.sha256(inputs.read_bytes() + (system or "").encode())
    for item in json.loads(inputs.read_text())["content"]:
        if item["type"] == "image":
            h.update((inputs.parent / item["file"]).read_bytes())
    return h.hexdigest()[:16]


def post(body, key):
    import requests
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
        d = r.json()
        if r.status_code != 200 or "error" in d:
            return {"error": str(d.get("error", r.text[:1000])), "http_status": r.status_code}
        ch = d["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content")
        return {"error": None, "model_returned": d.get("model"), "provider": d.get("provider"),
                "raw_response": ch["message"].get("content"), "reasoning_summary": ch["message"].get("reasoning"),
                "finish_reason": ch.get("finish_reason"), "usage": d.get("usage"), "logprobs": lp[:8] if lp else None}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


def parse_tf(text):
    """True/False from the reply: the first word, else a lone answer on the last line, else the only one mentioned."""
    if not text:
        return None
    t = text.strip().lower()
    if re.match(r"[\W_]*(true|false)\s+or\s+(true|false)", t):       # an echoed "True or False" is not an answer
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if not t:
            return None
    m = re.match(r"[\W_]*(true|false)\b", t)
    if m:
        return m.group(1) == "true"
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    m = re.fullmatch(r"[\W_]*(?:answer:?\s*)?(true|false)[\W_]*", lines[-1])
    if m:
        return m.group(1) == "true"
    found = set(re.findall(r"\b(true|false)\b", t))
    return (found.pop() == "true") if len(found) == 1 else None


def p_true(logprobs):
    """P(True) / (P(True) + P(False)) at the first answer token that is True or False, from its top logprobs."""
    for tok in logprobs or []:
        cands = [tok] + (tok.get("top_logprobs") or [])
        pt = [c["logprob"] for c in cands if c.get("token", "").strip().lower() == "true"]
        pf = [c["logprob"] for c in cands if c.get("token", "").strip().lower() == "false"]
        if pt or pf:
            a = math.exp(max(pt)) if pt else 0.0
            b = math.exp(max(pf)) if pf else 0.0
            return a / (a + b)
    return None


def score(batch: Path, out_jsonl: Path, system: str | None = None):
    import pandas as pd
    ans = json.loads((batch / "answers.json").read_text())["questions"]
    files = questions(batch)
    recs = {}
    for line in out_jsonl.read_text().splitlines():
        r = json.loads(line)
        if r.get("error") is None and r["qid"] in files and r.get("inputs_sha") == fingerprint(files[r["qid"]], system):
            recs[r["qid"]] = r
    rows = []
    for qid, r in recs.items():
        q = ans[qid]
        pred = parse_tf(r.get("raw_response"))
        u = r.get("usage") or {}
        rows.append({"qid": qid, "digit_id": q["digit_id"], "instruction": q["instruction"], "after": q["after"],
                     "answer": q["answer"], "pred": pred, "correct": pred == q["answer"],
                     "p_true": p_true(r.get("logprobs")),
                     "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                     "cost": u.get("cost"), "raw": r.get("raw_response")})
    cols = ["qid", "digit_id", "instruction", "after", "answer", "pred", "correct", "p_true", "reasoning_tokens",
            "cost", "raw"]
    return pd.DataFrame(rows, columns=cols).sort_values("qid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=Path(__file__).resolve().parent / "single1", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", default=8, type=int)
    ap.add_argument("--limit", default=None, type=int, help="call at most this many new questions (pilot)")
    ap.add_argument("--reasoning", default="default", choices=["default", "on", "off"],
                    help="default: provider defaults (default); on: reasoning enabled; off: reasoning disabled, temperature 0")
    ap.add_argument("--system", action="store_true", help="send <batch>/system_prompt.txt as a system message")
    ap.add_argument("--max-tokens", default=None, type=int,
                    help="default 48000 (provider defaults), 1024 with reasoning off")
    a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set; no call made.")
    system = (a.batch / "system_prompt.txt").read_text().strip() if a.system else None
    tag = a.model.replace("/", "_") + ({"default": "", "on": "_on", "off": "_off"}[a.reasoning]) + ("_system" if a.system else "")
    outdir = a.batch / "model_outputs"
    outdir.mkdir(exist_ok=True)
    out = outdir / f"responses_{tag}.jsonl"
    files = questions(a.batch)
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            if (r.get("error") is None and r.get("finish_reason") != "length" and r["qid"] in files
                    and r.get("inputs_sha") == fingerprint(files[r["qid"]], system)):
                done.add(r["qid"])
    todo = [q for q in files if q not in done][: a.limit]
    print(f"{len(done)} done, {len(todo)} to call ({a.model}, reasoning {a.reasoning}, system prompt {a.system})")
    max_tokens = a.max_tokens or (1024 if a.reasoning == "off" else 48000)
    temperature = 0 if a.reasoning == "off" else None
    lock = threading.Lock()

    def one(qid):
        body = build_request(files[qid], system)
        body.update(model=a.model, max_tokens=max_tokens)
        if a.reasoning == "off":
            body.update(temperature=0, reasoning={"enabled": False})
        elif a.reasoning == "on":
            body["reasoning"] = {"enabled": True}
        rec = post({**body, "logprobs": True, "top_logprobs": 5}, key)
        used_lp = rec.get("error") is None
        if not used_lp:
            rec = post(body, key)
        rec = {"qid": qid, "inputs_sha": fingerprint(files[qid], system), "model_requested": a.model,
               "reasoning_setting": a.reasoning, "system_prompt": system, "max_tokens": max_tokens, "temperature": temperature,
               "logprobs_requested": used_lp, **rec}
        with lock, out.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(qid, repr(rec.get("raw_response"))[:40], rec.get("error") or "", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    df = score(a.batch, out, system)
    if len(df):
        df.to_csv(outdir / f"scores_{tag}.csv", index=False)
        print(f"accuracy {df.correct.mean():.3f}  said True {(df.pred == True).mean():.3f}  "  # noqa: E712
              f"invalid {int(df.pred.isna().sum())}  n {len(df)}")
        print(df.pivot_table(index="instruction", columns="answer", values="correct").round(2).to_string())


if __name__ == "__main__":
    main()
