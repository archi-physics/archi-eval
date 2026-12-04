"""How much personal data the masker leaves, counted on text the lists were NOT built from (README, Leak audit).
BLIND: standard output and the result file carry counts only; no text, name or chunk id is ever printed.

  python3 -I leak_audit.py sample --chunks CHUNKS.jsonl [--chunk-types TYPES.json] [--n 2000] [--seed 1] --out IDS
  python3 -I leak_audit.py model  --chunks CHUNKS.jsonl --ids IDS [--chunk-types TYPES.json] [--workers 6] [--out RESULT]
  python3 -I leak_audit.py ner    --chunks CHUNKS.jsonl --ids IDS [--chunk-types TYPES.json] [--out RESULT]

1. `sample`, BEFORE you build any list from text: picks the held-out chunks (in proportion per type) and writes their
   ids. Give the same file to ../lists/llm_names.py --holdout-ids, so the lists never see the audited text.
2. `model` (the main count): the in-house model of ../lists/llm_names.py (same prompt and parser, same --endpoint /
   --model / --key-file settings; only a model hosted inside your organisation) lists the names of people and the
   usernames in each held-out chunk, before and after masking; placeholders are never counted, and a name counts only
   if it occurs in its own text. Per 1,000 chunks: names, usernames and chunks with a name, before and after; names
   left after masking are split into single words, full names in your lists (a match the masker missed) and full names
   in no list.
3. `ner`: an offline name finder (spaCy, default en_core_web_lg, PERSON entities) before and after masking, plus the
   e-mail addresses and DNs left by pattern. It overcounts (it also takes software, sites and services for people), so
   report it next to the model count. Needs spaCy and the model installed.

Masking is the list-based masker v5.1 (../masker/masker.py, masker.Masker) with WS_MASKER_LISTS (required),
WS_MASKER_STOP, WS_MASKER_LLM; learning off. It is not masker v6: these counts describe v5.1.
Inputs as in llm_names.py: --chunks is JSON lines {"id": ..., "text": ...}; --chunk-types an optional JSON object
{"<id>": "<type>"}. The result file (default <lists-dir>/audit/<command>_<UTC time>.json) is private (umask 077).
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "masker"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lists"))
import llm_names as L  # noqa: E402
from masker import DN_SLASH_RE, EMAIL_RE, FUNCTIONAL_LOCAL, PLACEHOLDER_RE, WORD_RE, Masker, fold  # noqa: E402

MODEL_MAX_CHARS, NER_MAX_CHARS = L.MAX_CHARS, 20000      # characters per chunk sent to the model / to spaCy


def lists_dir():
    return L.setting(None, "WS_MASKER_LISTS", "the masker's private lists folder")


def load(a, max_chars):
    """{id: (type, text)} of the held-out chunks, text cut to max_chars."""
    want = L.read_ids(a.ids)
    types = json.load(open(a.chunk_types, encoding="utf-8")) if a.chunk_types else {}
    out = {}
    with open(a.chunks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if str(r["id"]) in want:
                    out[str(r["id"])] = (types.get(str(r["id"]), "all"), r["text"][:max_chars])
    if not out:
        raise SystemExit("leak_audit: none of the ids is in --chunks")
    return out


def write(a, cmd, out):
    path = a.out or os.path.join(lists_dir(), "audit", f"{cmd}_{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return path


def per_1000(c, n):
    return {k: round(1000 * v / max(1, n), 1) for k, v in sorted(c.items())}


def sample(a):
    types = json.load(open(a.chunk_types, encoding="utf-8")) if a.chunk_types else {}
    by = collections.defaultdict(list)
    with open(a.chunks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cid = str(json.loads(line)["id"])
                by[types.get(cid, "all")].append(cid)
    total = sum(len(v) for v in by.values())
    rnd = random.Random(a.seed)
    ids, per_type = [], {}
    for t in sorted(by):
        k = min(len(by[t]), max(1, round(a.n * len(by[t]) / total)))
        ids += rnd.sample(sorted(by[t]), k)
        per_type[t] = k
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("".join(i + "\n" for i in ids))
    print(json.dumps({"chunks": total, "held_out": len(ids), "per_type": per_type, "seed": a.seed}))


def model(a):
    endpoint = L.setting(a.endpoint, "LLM_NAMES_URL", "--endpoint, the in-house model's chat-completions URL")
    name = L.setting(a.model, "LLM_NAMES_MODEL", "--model")
    key = L.read_key(L.setting(a.key_file, "LLM_NAMES_KEY_FILE", "--key-file"))
    extra = json.loads(a.extra_body)
    chunks = load(a, MODEL_MAX_CHARS)
    M = Masker(learn=False)
    masked = {i: M.mask_text(t) for i, (_, t) in chunks.items()}
    known = set()
    for fn in ("persons.jsonl", "persons_ner.jsonl", "persons_llm.jsonl"):
        p = os.path.join(M.dir, fn)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                known.add(tuple(fold(t).rstrip(".") for t in WORD_RE.findall(json.loads(line).get("v", "")) if t != ","))
    ids = sorted(chunks)
    jobs = [("before", b) for b in L.batches([(i, chunks[i][1]) for i in ids])] + \
           [("after", b) for b in L.batches([(i, masked[i]) for i in ids])]
    print(f"{L.now()} {len(ids)} held-out chunks; {len(jobs)} requests; workers {a.workers}", flush=True)
    lock = threading.Lock()
    c = collections.defaultdict(collections.Counter)

    def found(values, low):
        return [v for v in values or [] if isinstance(v, str) and v.strip() and v.strip().lower() in low
                and not PLACEHOLDER_RE.search(v)]

    def work(job):
        side, batch = job
        last = None
        for attempt in range(5):
            try:
                results, _ = L.ask(endpoint, name, key, extra, batch)
                break
            except Exception as e:  # noqa: BLE001 - counted by type, never printed
                last = type(e).__name__
                time.sleep([5, 15, 45, 90, 90][attempt])
        else:
            with lock:
                c[side]["failed_requests"] += 1
                c[side][f"fail_{last}"] += 1
            return
        for k, (cid, text) in enumerate(batch, 1):
            r = next((x for x in results if isinstance(x, dict) and x.get("i") == k), {}) or {}
            low = text.lower()
            ps, us = found(r.get("persons"), low), found(r.get("usernames"), low)
            with lock:
                for key_ in (chunks[cid][0], "all"):
                    c[side][f"{key_}:chunks"] += 1
                    c[side][f"{key_}:persons"] += len(ps)
                    c[side][f"{key_}:usernames"] += len(us)
                    c[side][f"{key_}:chunks_with_person"] += int(bool(ps))
                    if side == "after":
                        for p in ps:
                            toks = tuple(fold(t).rstrip(".") for t in WORD_RE.findall(p) if t != ",")
                            kind = "single_word" if len(toks) < 2 else ("listed" if toks in known else "unlisted")
                            c[side][f"{key_}:left_{kind}"] += 1

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    per = {side: {k.split(":", 1)[1]: v for k, v in per_1000({k: v for k, v in c[side].items() if k.startswith("all:")
                                                                and k != "all:chunks"}, c[side]["all:chunks"]).items()}
           for side in ("before", "after")}
    out = {"at": L.now(), "model": name, "chunks": len(ids),
           "lists": {k: v for k, v in M.load_stats.items() if k.startswith(("persons", "usernames", "emails"))},
           "counts": {s: dict(v) for s, v in c.items()}, "per_1000_chunks": per}
    path = write(a, "model", out)
    print(json.dumps({"chunks": len(ids), "per_1000_chunks": per}, indent=1))
    print(f"-> {path}")


def ner(a):
    import spacy
    chunks = load(a, NER_MAX_CHARS)
    M = Masker(learn=False)
    ids = sorted(chunks)
    origs = [chunks[i][1] for i in ids]
    masked = [M.mask_text(t) for t in origs]
    nlp = spacy.load(a.spacy_model, disable=["parser", "lemmatizer", "attribute_ruler", "tagger"])
    c = collections.defaultdict(collections.Counter)
    for i, d_o, d_m, m in zip(ids, nlp.pipe(origs, batch_size=32), nlp.pipe(masked, batch_size=32), masked):
        ph = [(x.start(), x.end()) for x in PLACEHOLDER_RE.finditer(m)]
        left = [e for e in d_m.ents if e.label_ == "PERSON" and not PLACEHOLDER_RE.search(e.text)
                and not any(p0 < e.end_char and e.start_char < p1 for p0, p1 in ph)]
        em = [x for x in EMAIL_RE.finditer(m) if x.group(2) == "@" and not FUNCTIONAL_LOCAL.match(x.group(1))
              and x.group(3).lower() != "example.invalid"]
        dn = [x for x in DN_SLASH_RE.finditer(m) if "CN=" in x.group(0) and "CN=dn_" not in x.group(0)]
        for key_ in (chunks[i][0], "all"):
            for k, v in (("chunks", 1), ("person_before", sum(e.label_ == "PERSON" for e in d_o.ents)),
                         ("person_after", len(left)), ("chunks_with_person_after", int(bool(left))),
                         ("emails_after", len(em)), ("dns_after", len(dn)), ("placeholders", len(ph))):
                c[key_][k] += v
    per = {t: per_1000({k: v for k, v in x.items() if k != "chunks"}, x["chunks"]) for t, x in c.items()}
    out = {"at": L.now(), "spacy_model": a.spacy_model, "chunks": len(ids), "counts": {t: dict(x) for t, x in c.items()},
           "per_1000_chunks": per}
    path = write(a, "ner", out)
    print(json.dumps({"chunks": len(ids), "per_1000_chunks": per["all"]}, indent=1))
    print(f"-> {path}")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", required=True, help="the ids file to write (keep it with the private lists)")
    m = sub.add_parser("model")
    m.add_argument("--endpoint", help="the in-house model's chat-completions URL [LLM_NAMES_URL]")
    m.add_argument("--model", help="model name [LLM_NAMES_MODEL]")
    m.add_argument("--key-file", help="API key file, mode 600 [LLM_NAMES_KEY_FILE]")
    m.add_argument("--extra-body", default=L.EXTRA_BODY, help="JSON object merged into every request")
    m.add_argument("--workers", type=int, default=6)
    n = sub.add_parser("ner")
    n.add_argument("--spacy-model", default="en_core_web_lg")
    for p in (s, m, n):
        p.add_argument("--chunks", required=True, help='JSON lines {"id": ..., "text": ...}')
        p.add_argument("--chunk-types", help='optional JSON object {"<id>": "<type>"}')
    for p in (m, n):
        p.add_argument("--ids", required=True, help="the held-out ids written by `sample`")
        p.add_argument("--out", help="result file [default <lists-dir>/audit/<command>_<time>.json]")
    a = ap.parse_args()
    {"sample": sample, "model": model, "ner": ner}[a.cmd](a)


if __name__ == "__main__":
    main()
