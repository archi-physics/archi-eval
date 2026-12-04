"""A short sample of masked text for the person responsible for the data to read (README, Leak audit).
BLIND for whoever runs it: the sample goes to a private file; standard output carries counts only.

  python3 -I spot_check.py make  --chunks CHUNKS.jsonl --ids IDS [--chunk-types TYPES.json] [--n 40] [--seed 1] [--out FILE]
  python3 -I spot_check.py count [--out FILE]       # how many items the reader ticked, counts only

`make` draws --n chunks at random from the leak audit's held-out ids (leak_audit.py sample), masks them with the
list-based masker v5.1 (masker.Masker; WS_MASKER_LISTS required; learning off) and keeps only the lines where
personal data could be, at most 4 per chunk, each cut to 200 characters around its match: lines with a placeholder, a greeting or sign-off word, two
capitalised words in a row, an @, a DN or a phone-like number, and the line after a sign-off (where a signature name
sits). The reader ticks an item when real personal data is left. Default file: <lists-dir>/spotcheck/spotcheck_<date>.md
(mode 600). Only the person responsible for the data reads it.
"""
import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "masker"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lists"))
import llm_names as L  # noqa: E402
from masker import PLACEHOLDER_RE, Masker  # noqa: E402

GREET = re.compile(r"\b(hi|hello|hey|dear|thanks|thank you|cheers|regards|best|ciao|greetings|sincerely|br)\b", re.I)
SIGNOFF = re.compile(r"\b(thanks|thank you|cheers|regards|best|ciao|greetings|sincerely|br)\b[\s,.!]*$", re.I)
CAPPAIR = re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Za-z]+)?\s+[A-Z][a-z]+\b")
OTHER = re.compile(r"@|CN=|/DC=|\+?\d[\d \-()]{8,}\d")
WIDTH, MAX_LINES = 200, 4


def default_out():
    d = L.setting(None, "WS_MASKER_LISTS", "the masker's private lists folder")
    return os.path.join(d, "spotcheck", f"spotcheck_{time.strftime('%Y%m%d', time.gmtime())}.md")


def snippet(line, m):
    a = max(0, (m.start() if m else 0) - WIDTH // 2)
    b = min(len(line), a + WIDTH)
    a = max(0, b - WIDTH)
    return ("…" if a else "") + line[a:b].strip() + ("…" if b < len(line) else "")


def relevant(text):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    picks = []
    for n, line in enumerate(lines):
        ph, gr, cp, ot = (r.search(line) for r in (PLACEHOLDER_RE, GREET, CAPPAIR, OTHER))
        rank = 0 if ph and (gr or cp) else 1 if gr else 2 if cp else 3 if ph else 4 if ot else None
        if rank is not None:
            picks.append((rank, n, snippet(line, ph or gr or cp or ot)))
        if SIGNOFF.search(line) and n + 1 < len(lines):           # the signature line after a sign-off
            picks.append((1, n + 1, snippet(lines[n + 1], None)))
    seen, out = set(), []
    for _, _, s in sorted(picks, key=lambda x: (x[0], x[1])):
        if s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) == MAX_LINES:
            break
    return out


def make(a):
    want = sorted(L.read_ids(a.ids))
    types = json.load(open(a.chunk_types, encoding="utf-8")) if a.chunk_types else {}
    pick = set(random.Random(a.seed).sample(want, min(a.n, len(want))))
    texts = {}
    with open(a.chunks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if str(r["id"]) in pick:
                    texts[str(r["id"])] = r["text"][:L.MAX_CHARS]
    M = Masker(learn=False)
    items, empty = [], 0
    for cid in sorted(texts, key=lambda i: (types.get(i, ""), i)):
        lines = relevant(M.mask_text(texts[cid]))
        if lines:
            items.append((types.get(cid, ""), lines))
        else:
            empty += 1
    path = a.out or default_out()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Spot check: masked text (PRIVATE, do not share)\n\n")
        f.write(f"{len(texts)} random chunks of the leak audit's held-out sample (never used to build the lists), masked "
                f"as the relay masks them. Only lines where personal data could be are shown ({empty} chunks had none). "
                "Placeholders look like `Person-1A2B3C4D`, `user_1a2b3c4d`, `user_1a2b3c4d@example.invalid`, "
                "`CN=dn_1a2b3c4d`, `phone_1a2b3c4d`.\n\n**Tick an item (`[x]`) if any real personal data is left: a name "
                "(full or single), a username, an e-mail, a phone number or a certificate DN.** A word after the tick "
                "helps (e.g. `full name`). Note wrong placeholders too (a site or tool masked as a person), e.g. "
                "`[ ] 7 over-mask`.\n\n")
        for n, (t, lines) in enumerate(items, 1):
            f.write(f"- [ ] **{n}**" + (f" · {t}" if t else "") + "\n\n  ```text\n")
            for s in lines:
                f.write("  " + s.replace("```", "'''") + "\n")
            f.write("  ```\n\n")
    print(json.dumps({"chunks": len(texts), "shown": len(items), "no_relevant_line": empty,
                      "lines": sum(len(x[1]) for x in items), "file": path}))


def count(a):
    path = a.out or default_out()
    body = open(path, encoding="utf-8").read()
    ticked = re.findall(r"^- \[[xX]\] \*\*(\d+)\*\*", body, re.M)
    total = len(re.findall(r"^- \[[ xX]\] \*\*\d+\*\*", body, re.M))
    print(json.dumps({"items": total, "ticked": len(ticked), "ticked_items": [int(x) for x in ticked]}))


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--chunks", required=True, help='JSON lines {"id": ..., "text": ...}')
    mk.add_argument("--ids", required=True, help="the held-out ids written by leak_audit.py sample")
    mk.add_argument("--chunk-types", help='optional JSON object {"<id>": "<type>"}')
    mk.add_argument("--n", type=int, default=40)
    mk.add_argument("--seed", type=int, default=1)
    ct = sub.add_parser("count")
    for p in (mk, ct):
        p.add_argument("--out", help="the sample file [default <lists-dir>/spotcheck/spotcheck_<date>.md]")
    a = ap.parse_args()
    {"make": make, "count": count}[a.cmd](a)


if __name__ == "__main__":
    main()
