"""Unit tests for masker.py on SYNTHETIC data only (made-up people). Run: python3 test_masker.py

The common-word list is WS_MASKER_STOP when set, else test_common_words.txt next to this file: the words of the full
list (README, "Common English words") that these tests and the red team use, so the results are the same.
"""
import collections, json, os, re, shutil, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["WS_MASKER_STOP"] = os.environ.get("WS_MASKER_STOP") or os.path.join(HERE, "test_common_words.txt")
from masker import Masker, PLACEHOLDER_RE

D = tempfile.mkdtemp(prefix="masktest_")
def w(name, rows):
    with open(os.path.join(D, name), "w") as f:
        for r in rows:
            f.write(json.dumps({"v": r}) + "\n")
w("persons.jsonl", ["Alice Examplova", "Bob Q. Fictivus", "Zoë Nakamura-Ruiz", "Will Grant", "Carol Testerine"])
w("usernames.jsonl", ["aexamplo", "bfictivu", "abc", "znakamur", "data", "wma_prod"])
w("emails.jsonl", ["alice.examplova@example.org"])
open(os.path.join(D, "secret.key"), "w").write("00" * 32)
M = Masker(D, learn=True)
fails = 0
def check(name, cond):
    global fails
    print(("ok   " if cond else "FAIL ") + name)
    fails += 0 if cond else 1
def leaks(s, vals):
    low = s.lower()
    return [v for v in vals if v.lower() in low]

REAL = ["Alice", "Examplova", "Fictivus", "Nakamura", "aexamplo", "bfictivu", "znakamur", "alice.examplova",
        "Carol", "Testerine"]
c = collections.Counter()
t1 = ("Ticket assigned to Alice Examplova; EXAMPLOVA Alice and Examplova, Alice replied. Bob Q. Fictivus and Bob "
      "Fictivus agree.\nAlice\nExamplova wrote. Zoe Nakamura-Ruiz and Zoë NAKAMURA-RUIZ too. Mail "
      "alice.examplova@example.org or alice.examplova+jira@example.net or alice.examplova%40example.net; list cms-comp-ops@example.org.")
m1 = M.mask_text(t1, c)
check("names, variants, line split, accents, e-mails masked", not leaks(m1, REAL))
check("functional e-mail kept", "cms-comp-ops@example.org" in m1)
check("same person same placeholder", len(set(PLACEHOLDER_RE.findall(m1.split(";")[0]))) == 1)
t2 = "We will grant access to the data. Will Grant approved it. The data is in /data/store."
m2 = M.mask_text(t2)
check("common-word name only when capitalised", m2.startswith("We will grant access to the data.") and "Will Grant" not in m2)
check("generic username 'data' not masked", m2.count("data") >= 2)
t3 = ("Rule by aexamplo, see /afs/cern.ch/user/a/abc/x and /eos/user/z/znakamur/y, scope user.bfictivu, "
      "cc @aexamplo, fork https://github.com/aexamplo/WMCore. abc said hi.")
m3 = M.mask_text(t3)
check("usernames: free text, paths, scope, mention, URL", not leaks(m3, ["aexamplo", "znakamur", "bfictivu", "/a/abc/"]))
check("3-letter username not masked in free text", "abc said" in m3)
dn = "/DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=aexamplo/CN=123456/CN=Alice Examplova"
m4 = M.mask_text(f'owner DN "{dn}" and CN=Alice Examplova,OU=Users,DC=cern,DC=ch end')
check("DNs masked (slash and comma)", "Organic Units" not in m4 and "CN=Alice" not in m4 and "123456" not in m4)
tool = json.dumps({"rules": [{"id": "r1", "account": "abc", "rse_expression": "T1_US_FNAL_Disk"},
                             {"id": "r2", "account": "wma_prod", "comments": "requested by Carol Testerine"},
                             {"id": "r3", "account": "newperson7", "created_by": "Dora Unlisted"}],
                   "nested": json.dumps({"owner": "aexamplo", "dn": dn})})
c5 = collections.Counter()
m5 = M.mask_text(tool, c5)
o5 = json.loads(m5)
check("JSON field rules: personal account masked, service kept", o5["rules"][0]["account"].startswith("user_")
      and o5["rules"][1]["account"] == "wma_prod")
check("JSON free text + unlisted person in created_by masked", "Carol" not in m5 and "Dora" not in m5
      and "newperson7" not in m5)
check("nested JSON string masked", "aexamplo" not in o5["nested"] and "Organic" not in o5["nested"])
check("RSE untouched", "T1_US_FNAL_Disk" in m5)
m5b = M.mask_text("later free text mentions newperson7 and Dora Unlisted again")
check("learned from field rules -> masked in free text", "newperson7" not in m5b and "Dora" not in m5b)
pyrepr = "{'account': 'aexamplo', 'owner': 'abc', 'state': 'OK'}\naccount=bfictivu user: znakamur"
m6 = M.mask_text(pyrepr)
check("python repr / key=value field rules", not leaks(m6, ["aexamplo", "'abc'", "bfictivu", "znakamur"]) and "'OK'" in m6)
ndj = '{"account": "abc", "n": 1}\n{"account": "wma_prod", "n": 2}'
m7 = M.mask_text(ndj)
check("JSON lines", '"abc"' not in m7 and "wma_prod" in m7)
check("greetings / sign-offs", not leaks(M.mask_text("Hi Bobby,\nplease check.\nThanks,\nTheodora"), ["Bobby", "Theodora"])
      and "Hi all" in M.mask_text("Hi all, thanks"))
check("phone masked, numbers kept", "767" not in M.mask_text("call +41 22 767 1234 now") and
      "+12.5" in M.mask_text("size +12.5 TB, run 380000"))
# round trip and idempotence
for txt in (m1, m3, m4, m5, m6):
    u = M.unmask_text(txt)
    check("round trip mask(unmask(m)) == m", M.mask_text(u) == txt)
check("idempotent on masked text", M.mask_text(m1) == m1)
check("unmask restores the original names", "Alice Examplova" in M.unmask_text(m1))
# tool-call arguments
args = json.dumps({"account": "aexamplo", "note": "for Alice Examplova", "dn": dn})
ma = M.mask_args(args)
check("mask_args", not leaks(ma, ["aexamplo", "Alice", "Organic"]))
ua = M.unmask_args(ma)
check("unmask_args restores, valid JSON", json.loads(ua) == json.loads(args))
# a name with a quote in JSON args
w2 = Masker(D, learn=False)
quoted = w2.mask_args(json.dumps({"created_by": 'Pat "PJ" O\'Fictara'}))
check("odd name in args masked and still JSON", json.loads(quoted) and "Fictara" not in quoted)
check("unmask_args JSON-escapes odd values", json.loads(w2.unmask_args(quoted))["created_by"] == 'Pat "PJ" O\'Fictara')
check("unmask on text with json_escape", json.loads('"' + M.unmask_text('x Person-ZZZZZZZZ', json_escape=True) + '"'))
check("lowercase placeholder from a model is unmasked", "Alice Examplova" in M.unmask_text(
      PLACEHOLDER_RE.findall(m1)[0].lower()))
# style-preserving JSON, escaped names, JSON-aware unmask, NER names capitalised only
plain = '{"rse":"T1_US_FNAL_Disk","bytes":12}'
check("JSON without personal data stays byte-identical", M.mask_text(plain) == plain and M.mask_args(plain) == plain)
comp = '{"account":"aexamplo","n":1}'
mc = M.mask_text(comp)
check("compact JSON stays compact", ", " not in mc and '":"' in mc and "aexamplo" not in mc)
check("mask_args keeps compact style", ", " not in M.mask_args(comp))
esc_txt = 'Result: {"comment": "ask Zo\\u00eb Nakamura-Ruiz"} (raw, not valid JSON as a whole'
check("JSON-escaped non-ASCII name masked in non-JSON text", "Nakamura" not in M.mask_text(esc_txt))
w3 = Masker(D, learn=False)
q = w3.mask_args(json.dumps({"created_by": 'Pat "PJ" O\'Fictara'}))
ph = json.loads(q)["created_by"]
judge_like = json.dumps({"judgments": [{"reason": f"the answer names {ph} correctly"}]})
un = w3.unmask_text(judge_like)
check("unmask_text keeps JSON valid when a value has a quote", json.loads(un)["judgments"][0]["reason"].endswith('O\'Fictara correctly'))
open(os.path.join(D, "persons_ner.jsonl"), "w").write(json.dumps({"v": "Rosa Stellarix"}) + "\n")
w4 = Masker(D, learn=False)
check("NER names: capitalised masked, lowercase kept", "Stellarix" not in w4.mask_text("Rosa Stellarix said") and
      "rosa stellarix" in w4.mask_text("the rosa stellarix module"))
# first or last name of a listed person used alone, capitalised only
w5 = Masker(D, learn=False)
m5x = w5.mask_text("Thanks to Examplova for the fix; Testerine agreed. The testerine module is fine.")
check("single listed surname masked when capitalised", "Examplova" not in m5x and "Testerine agreed" not in m5x and
      "testerine module" in m5x)
check("single-name masking keeps common words", "Will" in w5.mask_text("Will this work? Grant access.") and "Grant" in w5.mask_text("Grant access."))
check("round trip with single names", w5.mask_text(w5.unmask_text(m5x)) == m5x)
# a placeholder glued inside an identifier (after "_") must be un-masked
w6 = Masker(D, learn=False)
mid = w6.mask_text("atom ids: atom_x_aexamplo and atom_y_aexamplo_z")
check("username inside an identifier is masked", "aexamplo" not in mid)
judge_ids = json.dumps({"judgments": [{"atom_id": t} for t in re.findall(r"[a-z_]*user_[0-9a-f]{8}[a-z_]*", mid)]})
back = w6.unmask_text(judge_ids)
check("glued placeholder un-masked inside identifiers (judge reply)", "atom_x_aexamplo" in back
      and "atom_y_aexamplo_z" in back and "user_" not in back)
check("glued placeholder un-masked in plain text", w6.unmask_text(mid) == "atom ids: atom_x_aexamplo and atom_y_aexamplo_z")
check("letter-glued look-alike left alone", w6.unmask_text("xuser_0123abcd") == "xuser_0123abcd")
# never inside a CMS site name; not_names.txt (made-up logins that look like site names)
D2 = tempfile.mkdtemp(prefix="masktest_nn_")
for fn in ("persons.jsonl", "emails.jsonl", "secret.key"):
    shutil.copy(os.path.join(D, fn), D2)
with open(os.path.join(D2, "usernames.jsonl"), "w") as f:
    for u in ("aexamplo", "kestrela", "sitemoon"):
        f.write(json.dumps({"v": u}) + "\n")
w7 = Masker(D2, learn=False)
m7s = w7.mask_text('rule to "T2_XY_KESTRELA" and T1_XY_Sitemoon_Disk by kestrela; aexamplo approved')
check("never inside a CMS site name", "T2_XY_KESTRELA" in m7s and "T1_XY_Sitemoon_Disk" in m7s)
check("same login outside a site name still masked", "by kestrela" not in m7s and "aexamplo" not in m7s)
open(os.path.join(D2, "not_names.txt"), "w").write("# sites\nkestrela\n")
w8 = Masker(D2, learn=False)
m8s = w8.mask_text("the KESTRELA site and kestrela admins; sitemoon logged in")
check("not_names.txt: never masked, other logins still masked", "KESTRELA site" in m8s and "kestrela admins" in m8s
      and "sitemoon" not in m8s)
# performance
big = (t1 + " " + t3 + " " + tool + "\n") * 120
t0 = time.time(); M.mask_text(big); dt = time.time() - t0
check(f"performance {len(big)//1000} kB in {dt:.2f}s (< 3 s)", dt < 3)
print("FAILURES", fails)
print("counts example", dict(c))
shutil.rmtree(D, ignore_errors=True)
sys.exit(1 if fails else 0)
