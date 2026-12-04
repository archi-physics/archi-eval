"""Words that are never names, for the masker's not_names.txt (README, list-based masker v5.1): site and storage
names, clusters, hosts, services, software. The masker never masks such a word as a username or as a first or last name on its own;
full names that contain it are still masked. BLIND: prints counts only.

  python3 -I not_names.py --chunks CHUNKS.jsonl [--cms-sites] [--pattern REGEX ...] [--words FILE] [--lists-dir DIR]

--cms-sites   every name part of a CMS site or RSE name in the text: T2_XX_Name -> name, T1_XX_Name_Disk -> name, disk
--pattern     a regular expression with one group; the group of every match, split at _ and -, is added (repeatable)
--words       a file of your own words, one per line (# starts a comment)
Parts shorter than 3 characters are dropped, and so are parts that are also a word of a listed person's full name
(persons.jsonl), so that person's surname is still masked when it stands alone. Writes <lists-dir>/not_names.txt
[WS_MASKER_LISTS] (private, umask 077), replacing it; the masker reads it at start.
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "masker"))
from masker import SITE_RE, WORD_RE, fold  # noqa: E402


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", help='JSON lines {"id": ..., "text": ...}')
    ap.add_argument("--cms-sites", action="store_true", help="add the name parts of CMS site / RSE names")
    ap.add_argument("--pattern", action="append", help="regex with one group; its matches are added (repeatable)")
    ap.add_argument("--words", help="a file of extra words, one per line")
    ap.add_argument("--lists-dir", help="the masker's private lists folder [WS_MASKER_LISTS]")
    a = ap.parse_args()
    d = a.lists_dir or os.environ.get("WS_MASKER_LISTS")
    if not d:
        raise SystemExit("not_names: give --lists-dir (or set WS_MASKER_LISTS)")
    if (a.cms_sites or a.pattern) and not a.chunks:
        raise SystemExit("not_names: --cms-sites and --pattern read --chunks")
    parts = collections.Counter()
    pats = [re.compile(p) for p in a.pattern or []]
    if a.chunks:
        with open(a.chunks, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                text = json.loads(line)["text"]
                if a.cms_sites:
                    for m in SITE_RE.finditer(text):
                        for p in re.split(r"[_\-]", m.group(0))[2:]:
                            parts[fold(p)] += 1
                for rx in pats:
                    for m in rx.finditer(text):
                        for p in re.split(r"[_\-]", m.group(1) or ""):
                            parts[fold(p)] += 1
    own = 0
    if a.words:
        for w in open(a.words, encoding="utf-8"):
            w = w.split("#", 1)[0].strip()
            if w:
                parts[fold(w)] += 1
                own += 1
    person_words = set()
    p = os.path.join(d, "persons.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                person_words |= {fold(t).rstrip(".") for t in WORD_RE.findall(json.loads(line).get("v", "")) if t != ","}
    keep = sorted(w for w in parts if len(w) >= 3 and w not in person_words)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "not_names.txt"), "w", encoding="utf-8") as f:
        f.write("# words that are never names (not_names.py)\n" + "".join(w + "\n" for w in keep))
    print(json.dumps({"words_found": len(parts), "own_words": own, "left_out_person_word": sum(
        1 for w in parts if len(w) >= 3 and w in person_words), "written": len(keep)}))


if __name__ == "__main__":
    main()
