"""Unit tests for masker_v6.py (context only: no lists, no learning across calls) on SYNTHETIC data only.

Run: python3 test_masker_v6.py            (position rules only when presidio / gliner are not installed)
     WS_MASKER_GLINER=<model dir> python3 test_masker_v6.py     (also the NER tests)
The common-word list is WS_MASKER_STOP when set, else test_common_words.txt next to this file.
"""
import collections, json, os, re, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ["WS_MASKER_STOP"] = os.environ.get("WS_MASKER_STOP") or os.path.join(HERE, "test_common_words.txt")
try:
    import gliner  # noqa: F401
    import presidio_analyzer  # noqa: F401
    NER = bool(os.environ.get("WS_MASKER_GLINER"))
except ImportError:
    NER = False
from masker.masker_v6 import Masker, PLACEHOLDER_RE  # noqa: E402

D = tempfile.mkdtemp(prefix="masktest6_")
open(os.path.join(D, "secret.key"), "w").write("00" * 32)
# a lists folder with name lists: v6 must not read them (only secret.key)
with open(os.path.join(D, "persons.jsonl"), "w") as f:
    f.write(json.dumps({"v": "Alice Examplova"}) + "\n")
with open(os.path.join(D, "usernames.jsonl"), "w") as f:
    f.write(json.dumps({"v": "aexamplo"}) + "\n")
M = Masker(D, ner=NER)
fails = 0


def check(name, cond):
    global fails
    print(("ok   " if cond else "FAIL ") + name)
    fails += 0 if cond else 1


check("lists folder not read (only the key)", "aexamplo" in M.mask_text("the aexamplo module, ok") and not M.users)
# position rules
tool = json.dumps({"rules": [{"id": "r1", "account": "dzemblik", "rse_expression": "T1_US_FNAL_Disk"},
                             {"id": "r2", "account": "wma_prod", "comments": "requested by Carol Testerine"},
                             {"id": "r3", "account": "newperson7", "created_by": "Dora Unlisted"}]})
c = collections.Counter()
m = M.mask_text(tool, c)
o = json.loads(m)
check("JSON field rules: personal account masked, service kept", o["rules"][0]["account"].startswith("user_")
      and o["rules"][1]["account"] == "wma_prod" and "newperson7" not in m and "Dora" not in m)
check("prose rule 'requested by X' in a JSON value", "Testerine" not in m)
check("RSE untouched", "T1_US_FNAL_Disk" in m)
M0 = Masker(D, ner=False)
M0.mask_text(tool)
check("no learning across calls: a field value is not masked in a later message",
      "newperson7" in M0.mask_text("later free text mentions newperson7 again"))
check("same call: other whole-word occurrences masked",
      "dzemblik" not in M.mask_text('{"account": "dzemblik", "note": "dzemblik owns /eos/user/d/x and dzemblik_plots.tar"}'))
check("same call: an English-word login is masked only where found",
      M.mask_text('{"account": "lantern", "comments": "lantern for premix"}').count("lantern") == 1)
check("code keyword arguments are not fields",
      M.mask_text("syncUserRoles(account=account, egroup=egroup)") == "syncUserRoles(account=account, egroup=egroup)")
check("key=value in a log line is a field", "jdoe7" not in M.mask_text("INFO account=jdoe7 state=STUCK"))
check("URL query field", "dzemblik" not in M.mask_text("https://x.example.org/rules?account=dzemblik&state=STUCK"))
check("paths, scope, CRAB task, JIRA mention",
      not re.search(r"dzemblik|byarrowf|kzorbix|qlogin", M.mask_text(
          "see /store/user/dzemblik/x, /eos/home-b/byarrowf/y, scope user.kzorbix, "
          "task 241012_123456:qlogin_crab_MyTask, ping [~dzemblik]")))
check("user.<word> scope masked even for a common word", "lantern" not in M.mask_text("rucio list-dids user.lantern:*"))
check("code attribute user.name kept", "user.name" in M.mask_text("print(user.name)"))
check("@mention masked, decorator kept", "dzemblik" not in M.mask_text("cc @dzemblik please")
      and "@property" in M.mask_text("    @property\n    def x(self):"))
check("DBS USER dataset and ReqMgr request name carry the login",
      not re.search("qlogin", M.mask_text("/ZJets/qlogin-Skim_2026-6a1b/USER and qlogin_ReReco_Run2026A_ZeroBias_261015_101112_1234")))
check("service request name kept", "pdmvserv_task_EXO_261015_101112_1234" in M.mask_text("pdmvserv_task_EXO_261015_101112_1234"))
check("table column 'account' (rucio CLI)", "dzemblik" not in M.mask_text(
    "ID        ACCOUNT   STATE\n--------  --------  -----\n8c1f2e9d  dzemblik  STUCK\n"))
check("CSV / markdown columns", "dzemblik" not in M.mask_text("rule_id,account,created_by\nr1,dzemblik,Dora Zemblik\n")
      and "Zemblik" not in M.mask_text("| account | created by |\n|---|---|\n| dzemblik | Dora Zemblik |"))
check("YAML list under 'maintainers:'", "byarrowf" not in M.mask_text("maintainers:\n  - dzemblik\n  - byarrowf\n"))
check("first_name / last_name fields", "Kettle" not in M.mask_text(json.dumps({"first_name": "Copper", "last_name": "Kettle"})))
check("greetings / sign-offs", not re.search("Bobby|Theodora", M.mask_text("Hi Bobby,\nplease check.\nThanks,\nTheodora")))
check("e-mail and DN", not re.search("zemblik|Organic", M.mask_text(
    "mail dora.zemblik@example.org, DN /DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=dzemblik/CN=123456/CN=Dora Zemblik")))
check("functional e-mail kept", "cms-comp-ops@example.org" in M.mask_text("write to cms-comp-ops@example.org"))
q = ("Which requests of pdmvserv are still in the assignment-approved state? Check ReqMgr2, DBS and "
     "Rucio for the campaign Run3Summer26 at T2_CH_CERN.")
check("question-like text without people is unchanged", M.mask_text(q) == q)
# round trip
mm = M.mask_text(tool)
check("round trip mask(unmask(m)) == m", M.mask_text(M.unmask_text(mm)) == mm)
args = json.dumps({"account": "dzemblik", "note": "for Dora Zemblik"})
ma = M.mask_args(args)
check("mask_args masks and stays JSON", "dzemblik" not in ma and json.loads(ma))
check("unmask_args restores", json.loads(M.unmask_args(ma))["account"] == "dzemblik")
check("lowercase placeholder from a model is unmasked", "dzemblik" in M.unmask_text(PLACEHOLDER_RE.findall(mm)[0].lower()))
plain = '{"rse":"T1_US_FNAL_Disk","bytes":12}'
check("JSON without personal data stays byte-identical", M.mask_text(plain) == plain and M.mask_args(plain) == plain)
if NER:
    t = ("Dear Prof. Zofia Quillnak-Vortenska, thank you. Quillnak-Vortenska agreed; Bob Examplov will check the "
         "Rucio rule with kquorvan tomorrow.")
    mt = M.mask_text(t)
    check("NER: full names, hyphenated surname, surname alone in the same message", not re.search("Quillnak|Vortenska|Examplov", mt))
    check("NER: software names kept", "Rucio" in mt)
    m2 = M.mask_text("Will Grant approved it. We will grant access to the data. Mark the dataset invalid.")
    check("NER: common words kept", "We will grant access" in m2 and "Mark the dataset" in m2)
    t0 = time.time()
    M.mask_text((t + "\n") * 60)
    dt = time.time() - t0
    check(f"NER performance {len(t) * 60 // 1000} kB in {dt:.2f}s (< 5 s)", dt < 5)
else:
    print("skip NER tests (presidio / gliner / WS_MASKER_GLINER not available)")
big = (tool + "\n") * 200
t0 = time.time(); Masker(D, ner=False).mask_text(big); dt = time.time() - t0
check(f"position rules performance {len(big)//1000} kB in {dt:.2f}s (< 3 s)", dt < 3)
print("FAILURES", fails)
sys.exit(1 if fails else 0)
