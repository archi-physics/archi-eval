"""Tests for the list builders and the audit tools on SYNTHETIC data only (made-up people; no model is called: a stand-in
replaces the in-house model). Run: python3 tests/test_tools.py (Python 3.9+, git; spaCy is not needed)."""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RELAY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RELAY, "audit"))
os.environ["WS_MASKER_STOP"] = os.environ.get("WS_MASKER_STOP") or os.path.join(RELAY, "masker", "test_common_words.txt")

fails = 0


def check(name, cond):
    global fails
    print(("ok   " if cond else "FAIL ") + name)
    fails += 0 if cond else 1


def run(script, *args, env=None):
    p = subprocess.run([sys.executable, "-I", os.path.join(RELAY, script), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if p.returncode:
        print(p.stderr[-2000:])
    return p


D = tempfile.mkdtemp(prefix="tools_lists_")
W = tempfile.mkdtemp(prefix="tools_work_")
ENV = {"WS_MASKER_LISTS": D}
open(os.path.join(D, "secret.key"), "w").write("00" * 32)

# structured_lists.py: a ticket export and a git repository
export = os.path.join(W, "tickets.jsonl")
with open(export, "w") as f:
    f.write(json.dumps({"fields": {"reporter": {"displayName": "Alice Examplova", "name": "aexamplo",
                                                "emailAddress": "alice.examplova@example.org"},
                                   "comments": [{"author": {"displayName": "Bob Q. Fictivus"}},
                                                {"author": {"displayName": "jenkins"}}]}}) + "\n")
p = run("lists/structured_lists.py", "records", "--in", export, "--person", "fields.reporter.displayName",
        "--person", "fields.comments.author.displayName", "--username", "fields.reporter.name",
        "--email", "fields.reporter.emailAddress", env=ENV)
counts = json.loads(p.stdout.strip().splitlines()[-1])
check("structured_lists records: persons, usernames, e-mails", p.returncode == 0 and counts["persons"] == 2
      and counts["usernames"] == 2 and counts["emails"] == 1)
repo = os.path.join(W, "repo")
subprocess.run(["git", "init", "-q", repo], check=True)
for name, mail in (("Carol Testerine", "carol.testerine@example.org"), ("Dora Unlisted", "4242+dunlist@users.noreply.github.com")):
    open(os.path.join(repo, "f.txt"), "a").write(name + "\n")
    subprocess.run(["git", "-C", repo, "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", repo, "-c", f"user.name={name}", "-c", f"user.email={mail}", "commit", "-q", "-m", "x"],
                   check=True)
p = run("lists/structured_lists.py", "git", repo, env=ENV)
counts = json.loads(p.stdout.strip().splitlines()[-1])
users = [json.loads(x)["v"] for x in open(os.path.join(D, "usernames.jsonl"))]
check("structured_lists git: authors merged, no-reply login kept", p.returncode == 0 and counts["persons"] == 4
      and "dunlist" in users and counts["persons_new"] == 2)
check("stdout carries counts only", "Examplova" not in p.stdout and "Testerine" not in p.stdout)

# a small corpus, with site names that look like logins
chunks = os.path.join(W, "chunks.jsonl")
texts = []
for k in range(60):
    texts.append(f"Ticket {k}: Alice Examplova moved data to T2_XY_Kestrela; thanks Carol Testerine.\n"
                 f"Rule by aexamplo at T1_XY_Sitemoon_Disk.\nBest regards,\nDora\n")
with open(chunks, "w") as f:
    for k, t in enumerate(texts):
        f.write(json.dumps({"id": k, "text": t}) + "\n")
types = os.path.join(W, "types.json")
json.dump({str(k): ("ticket" if k % 3 else "web") for k in range(60)}, open(types, "w"))
with open(os.path.join(D, "usernames.jsonl"), "a") as f:
    f.write(json.dumps({"v": "kestrela"}) + "\n")

# not_names.py
p = run("lists/not_names.py", "--chunks", chunks, "--cms-sites", env=ENV)
nn = open(os.path.join(D, "not_names.txt")).read().split()
check("not_names: CMS site parts written", p.returncode == 0 and "kestrela" in nn and "sitemoon" in nn and "disk" in nn)

# leak_audit.py sample
ids = os.path.join(W, "ids.txt")
p = run("audit/leak_audit.py", "sample", "--chunks", chunks, "--chunk-types", types, "--n", "30", "--out", ids, env=ENV)
held = open(ids).read().split()
check("leak_audit sample: proportional per type", p.returncode == 0 and len(held) == 30
      and json.loads(p.stdout)["per_type"] == {"ticket": 20, "web": 10})

# leak_audit.py model, with a stand-in for the in-house model: it "finds" capitalised word pairs and logins
os.environ.update(ENV)
import leak_audit as LA  # noqa: E402


def fake_ask(endpoint, model, key, extra, batch):
    res = []
    for k, (_, text) in enumerate(batch, 1):
        persons = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text) + re.findall(r"^(Dora)$", text, re.M)
        res.append({"i": k, "persons": persons, "usernames": re.findall(r"\baexamplo\b", text)})
    return res, {}


LA.L.ask = fake_ask
key = os.path.join(W, "key")
open(key, "w").write("dummy")
os.chmod(key, 0o600)
out = os.path.join(W, "model.json")
LA.model(argparse.Namespace(chunks=chunks, chunk_types=types, ids=ids, endpoint="http://127.0.0.1:9/v1", model="m",
                            key_file=key, extra_body="{}", workers=2, out=out))
r = json.load(open(out))
b, a_ = r["per_1000_chunks"]["before"], r["per_1000_chunks"]["after"]
check("leak_audit model: names and logins counted before, none left after", b["persons"] > 0 and b["usernames"] > 0
      and a_.get("persons", 0) == 0 and a_.get("usernames", 0) == 0)
check("leak_audit model: result carries counts only", "Examplova" not in open(out).read())

# spot_check.py make / count
sample_file = os.path.join(W, "spot.md")
p = run("audit/spot_check.py", "make", "--chunks", chunks, "--ids", ids, "--chunk-types", types, "--n", "5",
        "--out", sample_file, env=ENV)
body = open(sample_file).read()
check("spot_check make: masked, sites kept, signature line shown", p.returncode == 0 and "Examplova" not in body
      and "T2_XY_Kestrela" in body and "Person-" in body and body.count("- [ ] **") == 5)
check("spot_check stdout: counts only", "Examplova" not in p.stdout and "Kestrela" not in p.stdout)
open(sample_file, "w").write(body.replace("- [ ] **2**", "- [x] **2**", 1))
p = run("audit/spot_check.py", "count", "--out", sample_file, env=ENV)
check("spot_check count", json.loads(p.stdout) == {"items": 5, "ticked": 1, "ticked_items": [2]})

print("FAILURES", fails)
sys.exit(1 if fails else 0)
