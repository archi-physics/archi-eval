"""Build the masker's private lists from structured fields: the people and accounts your systems already name
(README, list-based masker v5.1). BLIND: prints counts only. Each run merges into the lists, so run it once per
source.

  python3 -I structured_lists.py records --in EXPORT.jsonl --person PATH [--person PATH ...] [--username PATH ...]
                                         [--email PATH ...] [--lists-dir DIR]
  python3 -I structured_lists.py git REPO [REPO ...] [--lists-dir DIR]

records: one JSON object per line (a ticket export, a forum dump, an account list). Each PATH is a dotted path to a
field, e.g. `fields.reporter.displayName`; a list on the way is walked, so `comments.author.name` reads every
comment's author. Examples for a Jira export: --person fields.reporter.displayName --person fields.assignee.displayName
--username fields.reporter.name --email fields.reporter.emailAddress.
git: the authors and committers of every commit of each repository (`git log --all`): names go to persons.jsonl,
addresses to emails.jsonl, the login of a GitHub no-reply address (12345+login@users.noreply.github.com) to
usernames.jsonl.

A person value of 2-4 words goes to persons.jsonl; a single word of login shape goes to usernames.jsonl; anything
else is skipped and counted. Bots and service accounts may go in: the masker drops them itself (its NONPERSON,
SERVICE_ACCOUNTS and generic words). Files: persons.jsonl, usernames.jsonl, emails.jsonl in --lists-dir
[WS_MASKER_LISTS], one {"v": ...} per line, private (umask 077).
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "masker"))
from masker import USERNAME_SHAPE, WORD_RE, fold  # noqa: E402

NOREPLY = re.compile(r"^(?:\d+\+)?([A-Za-z0-9][A-Za-z0-9\-]{0,38})@users\.noreply\.github\.com$", re.I)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")


class Lists:
    FILES = {"person": "persons.jsonl", "username": "usernames.jsonl", "email": "emails.jsonl"}

    def __init__(self, d):
        self.dir = d
        self.vals = {k: {} for k in self.FILES}
        self.before = {}
        for k, fn in self.FILES.items():
            p = os.path.join(d, fn)
            if os.path.exists(p):
                for line in open(p, encoding="utf-8"):
                    if line.strip():
                        v = json.loads(line).get("v", "")
                        self.vals[k].setdefault(self.key(k, v), v)
            self.before[k] = len(self.vals[k])
        self.skipped = 0

    @staticmethod
    def key(kind, v):
        return " ".join(fold(t).rstrip(".") for t in WORD_RE.findall(v) if t != ",") if kind == "person" else v.lower()

    def add(self, kind, v):
        v = " ".join(str(v or "").split())
        if not v:
            return
        if kind == "person":
            toks = [t for t in WORD_RE.findall(v) if t != ","]
            if len(toks) == 1 and USERNAME_SHAPE.fullmatch(v.lower()):
                kind = "username"
            elif not 2 <= len(toks) <= 4:
                self.skipped += 1
                return
        if kind == "email":
            m = NOREPLY.match(v)
            if m:
                return self.add("username", m.group(1))
            if not EMAIL.match(v):
                self.skipped += 1
                return
        if kind == "username" and not USERNAME_SHAPE.fullmatch(v.lower().lstrip("@")):
            self.skipped += 1
            return
        v = v.lstrip("@") if kind == "username" else v
        self.vals[kind].setdefault(self.key(kind, v), v)

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        for k, fn in self.FILES.items():
            with open(os.path.join(self.dir, fn), "w", encoding="utf-8") as f:
                for v in sorted(self.vals[k].values()):
                    f.write(json.dumps({"v": v}, ensure_ascii=False) + "\n")
        print(json.dumps({**{f"{k}s": len(self.vals[k]) for k in self.FILES},
                          **{f"{k}s_new": len(self.vals[k]) - self.before[k] for k in self.FILES},
                          "skipped": self.skipped}))


def walk(obj, path):
    """Every value at a dotted path; lists on the way are walked."""
    if isinstance(obj, list):
        for x in obj:
            yield from walk(x, path)
        return
    if not path:
        if obj not in (None, ""):
            yield obj
        return
    head, _, rest = path.partition(".")
    if isinstance(obj, dict) and head in obj:
        yield from walk(obj[head], rest)


def records(a, lists):
    n = 0
    with open(a.input, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            for kind, paths in (("person", a.person), ("username", a.username), ("email", a.email)):
                for p in paths or []:
                    for v in walk(r, p):
                        lists.add(kind, v)
    print(json.dumps({"records": n}))


def git(a, lists):
    for repo in a.repos:
        out = subprocess.run(["git", "-C", repo, "log", "--all", "--format=%an%x1f%ae%x1f%cn%x1f%ce"],
                             capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            an, ae, cn, ce = (line.split("\x1f") + ["", "", "", ""])[:4]
            for name, mail in ((an, ae), (cn, ce)):
                lists.add("person", name)
                lists.add("email", mail)
    print(json.dumps({"repos": len(a.repos)}))


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("records")
    r.add_argument("--in", dest="input", required=True, help="JSON lines, one record per line")
    r.add_argument("--person", action="append", help="dotted path to a person's display name (repeatable)")
    r.add_argument("--username", action="append", help="dotted path to a login (repeatable)")
    r.add_argument("--email", action="append", help="dotted path to an e-mail address (repeatable)")
    g = sub.add_parser("git")
    g.add_argument("repos", nargs="+", help="local git repositories")
    for p in (r, g):
        p.add_argument("--lists-dir", help="the masker's private lists folder [WS_MASKER_LISTS]")
    a = ap.parse_args()
    d = a.lists_dir or os.environ.get("WS_MASKER_LISTS")
    if not d:
        raise SystemExit("structured_lists: give --lists-dir (or set WS_MASKER_LISTS)")
    lists = Lists(d)
    (records if a.cmd == "records" else git)(a, lists)
    lists.save()


if __name__ == "__main__":
    main()
