"""One OpenRouter call per question (resumable). No retries with other wording: a refusal or a reply that is not a
single letter is logged and scored wrong.

Usage:  OPENROUTER_API_KEY=... python eval_3d.py --model qwen/qwen3.8-27b [--reasoning off|on|default] [--limit N]
                                                    [--subset subset40.json]   (only the qids listed there)
        python eval_3d.py --report            (scores every responses_*.jsonl into results/ and writes report.md)
        --batch prompt_v2                     (the same questions with prompt v2; results go to prompt_v2/results)

* reasoning off (default): reasoning disabled (OpenAI models: effort "none"), temperature 0, 64-token cap. on: reasoning enabled, 48,000 cap.
  default: provider settings, 48,000 cap. low: reasoning effort "low" (for models where thinking is mandatory, such
  as GPT-6 / GPT-6.2 Astra), 48,000 cap.
* Top-10 logprobs are requested for the answer token; when returned, the softmax over the six letters is saved
  (letters missing from the top 10 get probability 0 before renormalising).
* Raw responses: results/responses_<model>[_on|_off].jsonl; scores: results/<model>[_on|_off].csv.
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

import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BATCH = HERE          # question folder: HERE (prompt v1) or HERE / "prompt_v2"; set by --batch
URL = "https://openrouter.ai/api/v1/chat/completions"
LETTERS = "ABCDEF"


def load():
    return {q["qid"]: q for q in json.loads((BATCH / "questions.json").read_text())["questions"]}


def fmt():
    """Question format of the batch: "six" (A-F rotation names), "mc4" (pick image A-D) or "tf" (True / False)."""
    return json.loads((BATCH / "questions.json").read_text()).get("format", "six")


def labels():
    return {"six": list(LETTERS), "mc4": list("ABCD"), "tf": ["True", "False"]}[fmt()]


def parse_answer(text):
    """The answer if the reply is exactly one allowed label (whitespace, markdown, quotes and a final period allowed)."""
    f = fmt()
    if f == "six":
        return parse_letter(text)
    t = re.sub(r"[\s*_`'\".:()\[\]]", "", (text or "").strip())
    if f == "tf":
        return {"true": "True", "false": "False"}.get(t.lower())
    t = re.sub(r"^(answer|option|image)", "", t, flags=re.I)
    return t.upper() if len(t) == 1 and t.upper() in "ABCD" else None


def build_request(qid):
    content = []
    msg = json.loads((BATCH / "inputs" / f"{qid}.json").read_text())
    for item in msg["content"]:
        if item["type"] == "text":
            content.append({"type": "text", "text": item["text"]})
        else:
            b64 = base64.b64encode((BATCH / item["file"]).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    system = [{"role": "system", "content": msg["system"]}] if msg.get("system") else []
    return {"messages": system + [{"role": "user", "content": content}], "usage": {"include": True}}


def fingerprint(qid):
    p = BATCH / "inputs" / f"{qid}.json"
    h = hashlib.sha256(p.read_bytes())
    for item in json.loads(p.read_text())["content"]:
        if item["type"] == "image":
            h.update((BATCH / item["file"]).read_bytes())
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
                "finish_reason": ch.get("finish_reason"), "usage": d.get("usage"), "logprobs": lp[:6] if lp else None}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


AXIS_WORDS = {"turntable": 0, "tip": 1, "picture-plane": 2, "picture plane": 2}


def parse_axis_letter(text):
    """Prompt v6 replies "<axis>, <letter>": (axis index or None, letter or None). Anything else: (None, None)."""
    m = re.fullmatch(r"[\s*_`]*(turntable|tip|picture[- ]plane)\s*[,:;]?\s*\(?([A-F])\)?[\s.*_`]*", text or "", flags=re.I)
    return (AXIS_WORDS[m.group(1).lower()], m.group(2).upper()) if m else (None, None)


def parse_letter(text):
    """The answer if the reply is exactly one letter A-F (surrounding whitespace, markdown and a trailing period
    allowed), or "<axis>, <letter>" (prompt v6); otherwise None."""
    if not text:
        return None
    if parse_axis_letter(text)[1]:
        return parse_axis_letter(text)[1]
    t = re.sub(r"[\s*_`'\".:()\[\]]", "", text.strip())
    t = re.sub(r"^(answer|option)", "", t, flags=re.I)
    return t.upper() if len(t) == 1 and t.upper() in LETTERS else None


def letter_probs(logprobs, labs=None):
    """Softmax over the answer labels (A-F, A-D or True/False) at the answer position: the first generated token that
    IS a label (prompt v6: after the axis word), else the first token whose top logprobs contain a label."""
    labs = labs or list(LETTERS)
    norm = {l.upper(): l for l in labs}
    key = lambda tok: norm.get(tok.get("token", "").strip().strip("*").upper())
    toks = logprobs or []
    own = [t for t in toks if key(t)]
    for tok in own[:1] + toks:
        lp = {}
        for c in [tok] + (tok.get("top_logprobs") or []):
            k = key(c)
            if k:
                lp[k] = max(lp.get(k, -1e9), c["logprob"])
        if lp:
            m = max(lp.values())
            z = sum(math.exp(v - m) for v in lp.values())
            return {k: (math.exp(lp[k] - m) / z if k in lp else 0.0) for k in labs}, lp
    return None, None


def score(out_jsonl):
    import pandas as pd
    qs = load()
    recs = {}
    for line in out_jsonl.read_text().splitlines():
        r = json.loads(line)
        if r.get("error") is None and r["qid"] in qs and r.get("inputs_sha") == fingerprint(r["qid"]):
            recs[r["qid"]] = r
    rows = []
    labs = labels()
    for qid, r in recs.items():
        q = qs[qid]
        ans = parse_answer(r.get("raw_response"))
        probs, lp = letter_probs(r.get("logprobs"), labs)
        u = r.get("usage") or {}
        if fmt() != "six":
            row = {k: v for k, v in q.items() if not isinstance(v, (list, dict))}
            row.update(answer=ans, valid=ans is not None, correct_bool=ans == q["correct"],
                       argmax=max(probs, key=probs.get) if probs else None,
                       **{f"logit_{k}": (lp or {}).get(k) for k in labs}, **{f"p_{k}": (probs or {}).get(k) for k in labs},
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       cost=u.get("cost"), raw=r.get("raw_response"))
            if fmt() == "mc4":
                row["chosen_kind"] = q["candidate_kinds"].get(ans) if ans else None
            rows.append(row)
            continue
        row = {k: q[k] for k in ("qid", "toy", "category", "video", "frame_image1", "frame_image2", "video_axis", "sign",
                                 "swapped", "correct")}
        stated_axis = parse_axis_letter(r.get("raw_response"))[0]
        row.update(answer=ans, valid=ans is not None, correct_bool=ans == q["correct"], stated_axis=stated_axis,
                   argmax=max(probs, key=probs.get) if probs else None,
                   **{f"logit_{k}": (lp or {}).get(k) for k in LETTERS}, **{f"p_{k}": (probs or {}).get(k) for k in LETTERS},
                   reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   cost=u.get("cost"), raw=r.get("raw_response"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("qid") if rows else pd.DataFrame()


def report():
    import pandas as pd
    res = BATCH / "results"
    lines = [f"# Toybox 3D rotations: results (prompt {json.loads((BATCH / 'questions.json').read_text()).get('prompt_version', 'v1')})", ""]
    for f in sorted(res.glob("responses_*.jsonl")):
        tag = f.stem[len("responses_"):]
        d = score(f)
        if d.empty:
            continue
        d.to_csv(res / f"{tag}.csv", index=False)
        if fmt() != "six":
            lines += report_format(tag, d)
            continue
        lines += [f"## {tag}", "", f"{len(d)} questions; accuracy {d.correct_bool.mean():.3f} (chance 0.167); "
                  f"invalid replies {int((~d.valid).sum())}; cost ${d.cost.fillna(0).sum():.3f}; "
                  f"reasoning tokens: mean {pd.to_numeric(d.reasoning_tokens, errors='coerce').fillna(0).mean():.0f}, "
                  f"max {pd.to_numeric(d.reasoning_tokens, errors='coerce').fillna(0).max():.0f}", ""]
        typ = d.assign(type=d.video_axis.map({"rz": "turntable (A/B)", "rx": "tip (C/D)", "ry": "picture plane (E/F)"}))
        lines += ["Accuracy by rotation type:", "", typ.groupby("type").correct_bool.mean().round(3).to_markdown(), ""]
        sw = d.swapped.astype(str).str.lower() == "true"
        if sw.any():
            lines += [f"Accuracy by image order: original (Image 1 = start pose) {d[~sw].correct_bool.mean():.3f}, "
                      f"swapped (Image 1 = rotated pose) {d[sw].correct_bool.mean():.3f}; by type and order:", "",
                      typ.assign(order=np.where(sw, "swapped", "original")).pivot_table(
                          index="type", columns="order", values="correct_bool", aggfunc="mean").round(3).to_markdown(), ""]
        cm = pd.crosstab(d.correct, d.answer.fillna("invalid")).reindex(index=list(LETTERS))
        lines += ["Confusion (rows = true, columns = chosen):", "", cm.fillna(0).astype(int).to_markdown(), ""]
        lines += ["Accuracy by toy:", "", d.groupby("toy").correct_bool.mean().round(2).to_frame().T.to_markdown(), ""]
        o = d[~d.swapped].set_index(d[~d.swapped].qid.str[:-5])
        s = d[d.swapped].set_index(d[d.swapped].qid.str[:-5])
        both = o.join(s, lsuffix="_o", rsuffix="_s", how="inner")
        inv = {"A": "B", "B": "A", "C": "D", "D": "C", "E": "F", "F": "E"}
        cons = (both.answer_o.map(inv) == both.answer_s).mean() if len(both) else float("nan")
        if len(both):
            lines += [f"Swap consistency (answer to the swapped pair is the inverse of the answer to the original): "
                      f"{cons:.3f} over {len(both)} pairs.", ""]
        lg = d[[f"logit_{k}" for k in LETTERS]].to_numpy(float)
        full = np.isfinite(lg).all(1)
        if full.sum() >= 10:
            g, y = lg[full], d.correct[full].map(LETTERS.index).to_numpy()
            loo = np.array([g[i] - np.delete(g, i, 0).mean(0) for i in range(len(g))])
            acc = lambda s: (s.argmax(1) == y).mean()
            axa = lambda s: (s.argmax(1) // 2 == y // 2).mean()
            dr = lambda s: np.mean([s[i, y[i]] > s[i, y[i] ^ 1] for i in range(len(y))])
            lines += [f"Letter scores (top-10 logprobs returned with all six letters for {full.sum()} of {len(d)} questions): "
                      f"argmax accuracy {acc(g):.3f}, axis {axa(g):.3f}, direction given the true axis {dr(g):.3f}; "
                      f"after removing each letter's mean score (leave-one-out): accuracy {acc(loo):.3f}, axis {axa(loo):.3f}, "
                      f"direction {dr(loo):.3f}. Chance: 0.167 / 0.333 / 0.5.", ""]
        if d.stated_axis.notna().any():
            sa = d[d.stated_axis.notna()]
            tru = sa.correct.map(LETTERS.index) // 2
            lines += [f"Stated axis (prompt v6): correct {(sa.stated_axis == tru).mean():.3f}; letter on the stated axis "
                      f"{(sa.answer.map(LETTERS.index) // 2 == sa.stated_axis).mean():.3f}; direction correct when the stated "
                      f"axis is right {(sa[sa.stated_axis == tru].correct_bool).mean():.3f} (chance 0.5).", ""]
        wrong = d[~d.correct_bool & d.valid]
        top = Counter(zip(wrong.correct, wrong.answer)).most_common(3)
        lines += ["Most common errors (true -> chosen): " + "; ".join(f"{a}->{b} ({n})" for (a, b), n in top), ""]
    (BATCH / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def report_format(tag, d):
    """Report for the mc4 (pick the image) and tf (true / false) batches."""
    import pandas as pd
    f = fmt()
    rt = pd.to_numeric(d.reasoning_tokens, errors="coerce").fillna(0)
    lines = [f"## {tag}", "", f"{len(d)} questions; accuracy {d.correct_bool.mean():.3f} (chance "
             f"{0.25 if f == 'mc4' else 0.5}); invalid replies {int((~d.valid).sum())}; cost ${d.cost.fillna(0).sum():.3f}; "
             f"reasoning tokens: mean {rt.mean():.0f}, max {rt.max():.0f}", ""]
    lines += ["Accuracy by rotation axis:", "", d.groupby("axis").correct_bool.mean().round(3).to_markdown(), ""]
    if f == "mc4":
        lines += ["Answers given (correct position is A, B, C, D 10 times each): "
                  + ", ".join(f"{k} {v}" for k, v in sorted(d.answer.fillna("invalid").value_counts().items())), ""]
        lines += ["Which candidate was chosen (correct / same axis, opposite direction / another axis):", "",
                  d.chosen_kind.fillna("invalid").value_counts().to_markdown(), ""]
        lines += ["Chosen candidate by axis:", "", pd.crosstab(d.axis, d.chosen_kind.fillna("invalid")).to_markdown(), ""]
        lg = d[[f"logit_{k}" for k in "ABCD"]].to_numpy(float)
        full = np.isfinite(lg).all(1)
        if full.sum() >= 10:
            g, y = lg[full], d.correct[full].map("ABCD".index).to_numpy()
            loo = np.array([g[i] - np.delete(g, i, 0).mean(0) for i in range(len(g))])
            lines += [f"Letter scores (all four returned for {full.sum()} questions): argmax accuracy "
                      f"{(g.argmax(1) == y).mean():.3f}; after removing each letter's mean score (leave-one-out) "
                      f"{(loo.argmax(1) == y).mean():.3f} (chance 0.25).", ""]
    else:
        lines += [f"Answered True: {(d.answer == 'True').mean():.3f} of questions (half are true).", ""]
        lines += ["Accuracy by kind (true claim / false with the opposite direction / false with another axis):", "",
                  d.groupby("kind").correct_bool.mean().round(3).to_markdown(), ""]
        lines += ["Accuracy by kind and image order (swapped = Image 1 is the rotated pose):", "",
                  d.pivot_table(index="kind", columns="swapped", values="correct_bool", aggfunc="mean").round(3)
                  .to_markdown(), ""]
        pt = pd.to_numeric(d.p_True, errors="coerce")
        ok = pt.notna()
        if ok.sum() >= 10:
            thr = pt[ok].median()
            bal = ((pt[ok] > thr) == (d.correct[ok] == "True")).mean()
            from itertools import product
            pos, neg = pt[ok & (d.correct == "True")], pt[ok & (d.correct == "False")]
            auc = np.mean([(a > b) + 0.5 * (a == b) for a, b in product(pos, neg)]) if len(pos) and len(neg) else float("nan")
            lines += [f"P(True) from the token scores ({ok.sum()} questions): mean {pt[ok][d.correct[ok] == 'True'].mean():.3f} "
                      f"on true claims, {pt[ok][d.correct[ok] == 'False'].mean():.3f} on false ones; AUC {auc:.3f}; "
                      f"accuracy when thresholded at its median {bal:.3f} (chance 0.5).", ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--reasoning", default="off", choices=["off", "on", "default", "low"])
    ap.add_argument("--workers", default=8, type=int)
    ap.add_argument("--limit", default=None, type=int)
    ap.add_argument("--subset", default=None, type=Path, help="JSON file with a list 'qids': call only these")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--batch", default=".", help="question folder relative to this script: . (v1) or prompt_v2")
    a = ap.parse_args()
    global BATCH
    BATCH = (HERE / a.batch).resolve()
    if a.report:
        return report()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set; no call made.")
    qs = load()
    if a.subset:
        keep = set(json.loads((a.subset if a.subset.is_absolute() else HERE / a.subset).read_text())["qids"])
        qs = {k: v for k, v in qs.items() if k in keep}
    res = BATCH / "results"
    res.mkdir(exist_ok=True)
    out = res / f"responses_{a.model.replace('/', '_')}{ {'default': '', 'on': '_on', 'off': '_off', 'low': '_low'}[a.reasoning] }.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            if r.get("error") is None and r.get("finish_reason") != "length" and r.get("inputs_sha") == fingerprint(r["qid"]):
                done.add(r["qid"])
    todo = [q for q in qs if q not in done][: a.limit]
    print(f"{len(done)} done, {len(todo)} to call ({a.model}, reasoning {a.reasoning})")
    max_tokens = 64 if a.reasoning == "off" else 48000
    lock = threading.Lock()

    def one(qid):
        body = build_request(qid)
        body.update(model=a.model, max_tokens=max_tokens)
        if a.reasoning == "off":
            # OpenAI reasoning models turn thinking off with effort "none"; others with enabled: false
            off = {"effort": "none"} if a.model.startswith("openai/") else {"enabled": False}
            body.update(temperature=0, reasoning=off)
        elif a.reasoning == "on":
            body["reasoning"] = {"enabled": True}
        elif a.reasoning == "low":            # least thinking for models where it cannot be turned off (GPT-6 Astra)
            body["reasoning"] = {"effort": "low"}
        rec = post({**body, "logprobs": True, "top_logprobs": 10}, key)
        used_lp = rec.get("error") is None
        if not used_lp:
            rec = post(body, key)
        rec = {"qid": qid, "inputs_sha": fingerprint(qid), "model_requested": a.model, "reasoning_setting": a.reasoning,
               "max_tokens": max_tokens, "logprobs_requested": used_lp, **rec}
        with lock, out.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(qid, repr(rec.get("raw_response"))[:30], rec.get("error") or "", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    d = score(out)
    if len(d):
        print(f"accuracy {d.correct_bool.mean():.3f}  invalid {int((~d.valid).sum())}  n {len(d)}  "
              f"cost ${d.cost.fillna(0).sum():.3f}")


if __name__ == "__main__":
    main()
