"""Pseudonymizing masker v5.1: list-based (the relay calls it through masker_interface.Masker, see ../README.md).
Masker v6 (masker_v6.py, the default) subclasses it and reuses its rules and placeholders, without lists or learning.

Rules: a decoded scan view (JSON / Python escapes, URL %XX, HTML entities; spans mapped back), invisible characters
removed and NFC applied first, possessives, middle names and initials, surname alone mapped to the full person when
unique, identifier parts (login_crab_..., Alice_Examplova), CMS paths (/store/user/<login>, /eos/home-x/<login>,
~login), CLI / env / XML / prose ("requested by X") field rules, key normalisation (createdBy, rucio_account,
user.name), values learned from every structural rule and masked everywhere afterwards (persisted), robust un-masking
(plural, U+2011, markdown-escaped underscore, glued suffixes), fewer over-masks (bots, teams in greetings, code like
user.get_account(), host / robot DNs, null values).

Replaces personal data by deterministic placeholders before text leaves the machine, and maps placeholders back:
  persons    "Person-1A2B3C4D"            usernames  "user_1a2b3c4d"         e-mails  "user_1a2b3c4d@example.invalid"
  DNs        "/DC=ch/DC=cern/OU=Users/CN=dn_1a2b3c4d"                         phones   "phone_1a2b3c4d"
Placeholders are HMAC-SHA256(secret key, kind:value). Private inputs (WS_MASKER_LISTS, required, never opened by an
agent): persons.jsonl, usernames.jsonl, emails.jsonl, persons_ner.jsonl (offline NER, capitalised only), secret.key,
learned.jsonl (appended when WS_MASKER_LEARN=1). Public: the English stop list (WS_MASKER_STOP). No values are logged.

No username or person span inside a CMS site or RSE name (T2_XX_Name). An optional not_names.txt in the lists folder
(or WS_MASKER_NOT_NAMES): words never masked as a username or a single name. Also persons_llm.jsonl (capitalised
only, like the NER list) and usernames_llm.jsonl, the lists ../lists/llm_names.py builds offline with a model that
runs inside the organisation; WS_MASKER_LLM=0 (or llm=False) leaves them out.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import hmac
import html
import json
import os
import re
import threading
import unicodedata
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------------------------- vocabulary
SERVICE_ACCOUNTS = {
    "root", "ddmadmin", "transfer_ops", "wma_prod", "wmcore_output", "wmcore_transferor", "wmcore_pileup",
    "wmcore_tape", "crab_tape_recall", "crab_server", "dataops", "cmsdataops", "tier0", "t0", "t0_ops", "cmst0",
    "admin", "rucio", "cmsrucio", "cms_rucio", "sync", "cmsbld", "cmsbuild", "cmssw", "cms", "cmsprod", "cmsprd",
    "phedex", "unified", "dmwm", "mcm", "cmsweb", "wmagent", "reqmgr", "reqmgr2", "monit", "probe",
    "pdmvserv", "pdmvdev", "cmsunified", "cmst1", "cmsbot", "cms-bot", "dmwm-bot", "cmsrel", "cmsmonit", "cmsdqm",
    "cmsgwms", "cmsmcm", "cmsgrid", "cmsprdops", "cmsprdcp", "cmspilot", "cmsdtops", "github-actions",
}
GENERIC = {
    "username", "user", "users", "yourname", "your_username", "yourusername", "login", "name", "firstname",
    "lastname", "first", "last", "someone", "somebody", "example", "test", "tester", "testing", "me", "you", "foo",
    "bar", "baz", "dummy", "guest", "nobody", "default", "local", "home", "work", "public", "private", "shared",
    "runner", "ubuntu", "centos", "alma", "almalinux", "docker", "jenkins", "github", "gitlab", "travis", "circleci",
    "cfg", "config", "email", "mail", "dir", "id", "uid", "gid", "group", "groups", "owner", "account", "accounts",
    "scope", "scopes", "rse", "rses", "rule", "rules", "dataset", "datasets", "block", "blocks", "file", "files",
    "cern", "fnal", "infn", "desy", "kit", "pic", "ral", "jinr", "cnaf", "ccin2p3", "lxplus", "eos", "afs",
    "cvmfs", "xrootd", "condor", "htcondor", "glidein", "cric", "dbs", "crab", "wmcore", "wmagent", "tier0",
    "unified", "mcm", "dmwm", "rucio", "cmsweb", "cmssw", "cmsdist", "grafana", "kibana", "opensearch", "monit",
    "phedex", "dynamo", "stageout", "workflow", "workflows", "campaign", "campaigns", "transfer", "transfers",
    "tape", "disk", "site", "sites", "data", "prod", "production", "dev", "devel", "testbed", "preprod", "main",
    "master", "origin", "upstream", "release", "admin", "admins", "operator", "operators", "ops", "compops",
    "dataops", "transferops", "python", "python3", "bash", "shell", "yaml", "json", "html", "http", "https",
    "srv", "tmp", "var", "opt", "lib", "bin", "etc", "conf", "certs", "current", "state", "logs", "log", "store",
    "submit", "scratch", "output", "input", "src", "build", "venv", "env", "app", "apps", "service", "services",
    "null", "none", "nil", "true", "false", "unknown", "unassigned", "anonymous", "n/a", "na", "tbd", "todo",
    "self", "this", "args", "kwargs", "request", "response", "result", "results", "value", "values", "item", "items",
    "temp", "grid", "proxy", "token", "tokens", "please", "the", "a", "an", "all", "any",
    "herwig", "pythia", "sherpa", "madgraph", "powheg", "geant", "geant4", "evtgen", "tauola", "photos", "jhugen",
    "amcatnlo", "alpgen", "hydjet", "epos", "starlight", "comphep",
}
ORGS = {"dmwm", "cms-sw", "cmscompops", "cms-dmops", "rucio", "cms-analysis", "cms-externals", "cmsdmops", "cms-l1t",
        "cms-pp", "cms-ppd", "cms-tsg", "cms-pdmv", "cms-tier0", "cms-cat", "cmsmonitoring", "cms-monitoring",
        "mitdbg", "cms-data", "cms-cern", "opensciencegrid", "htcondor", "kubernetes", "apache", "python"}
NONPERSON = re.compile(r"(^|[\s\-_.])(bot|robot|jenkins|github|gitlab|dependabot|renovate|automation|admin|system|"
                       r"service|unassigned|anonymous|noreply|no-reply|cmsbuild|cms-bot|dmwm-bot|copilot|"
                       r"pre-commit|actions|team|support|operators?|ops)($|[\s\-_.\[])", re.I)
FUNCTIONAL_LOCAL = re.compile(
    r"^(?:cms[-_.].*|.*[-_.](?:team|admins?|ops|support|operators?|experts?|managers?|request|requests|help|"
    r"noreply|no-reply|bot|robot|service|notifications?|list|announce|conveners?|coordinators?|contact|dev|devs|"
    r"developers?|l|users|secretariat|desk|alerts?|monitoring|tickets?)|noreply|no-reply|root|admin|postmaster|"
    r"webmaster|git|github|gitlab|jenkins|dataops|notifications?|username|user|yourname|your\.name|login|name|"
    r"firstname\.lastname|first\.last|someone|example|test|me|you|service-desk|helpdesk|computing|support|"
    r"info|contact|alerts?|security|abuse)$", re.I)
SVC_PREFIX = re.compile(r"^(?:sync|t0|wma|crab|transfer|tier0|cms|wmcore|pdmv|ddm|rucio)_")   # service-style accounts
PERSON_KEY_SUFFIX = ("account", "user", "username", "user_name", "login", "owner", "author", "assignee", "reporter",
                     "committer", "creator", "created_by", "requester", "requestor", "requested_by", "submitter",
                     "submitted_by", "updated_by", "modified_by", "approver", "approved_by", "reviewer",
                     "assigned_to", "operator", "contact", "responsible", "person", "maintainer", "email", "e_mail",
                     "mail", "dn", "identity", "full_name", "fullname", "display_name", "displayname", "real_name",
                     "realname", "requested_for", "acct_group_user", "issuer_dn", "subject_dn", "user_dn", "client_dn",
                     "certificate_dn", "account_name")
PERSON_KEY_PLURAL = ("persons", "people", "authors", "users", "members", "maintainers", "reviewers", "owners",
                     "accounts", "assignees", "requesters", "contacts")
NAME_CHILD_KEYS = {"name", "display_name", "displayname", "full_name", "fullname", "login", "username", "user",
                   "email", "mail", "first", "last", "first_name", "last_name", "given_name", "family_name"}

# ----------------------------------------------------------------------------------------------- patterns
LETTER = r"[^\W\d_]"
WORD_RE = re.compile(rf"{LETTER}+(?:['’\-]{LETTER}+)*\.?|,")
EMAIL_RE = re.compile(r"(?<![\w.%+\-])([A-Za-z0-9][A-Za-z0-9._%+\-]*)(@|%40|\[at\]|\(at\)| at | AT )"
                      r"((?:[A-Za-z0-9\-]+(?:\.|\[dot\]|\(dot\)| dot ))+[A-Za-z]{2,24})(?![\w\-])")
USERHOST_RE = re.compile(r"(?<![\w.%+\-])([a-z][a-z0-9_\-]{1,30})@((?:lxplus|lxtunnel|aiadm|vocms|cmsweb|eoscms|ui|"
                         r"submit|login|cmslpc|lpc|bastion|cmsusr|cmsrm)[\w\-]*(?:\.[\w\-]+)*)(?![\w\-])")
REALM_RE = re.compile(r"(?<![\w.%+\-])([a-z][a-z0-9_\-]{1,30})@([A-Z][A-Z0-9\-]*(?:\.[A-Z0-9\-]+)+)(?![\w\-])")
DNKEY = r"(?:DC|C|O|OU|L|ST|CN|UID|emailAddress|E)"
DN_SLASH_RE = re.compile(rf"(?:/{DNKEY}\s?=\s?[^/\n\r\t\"'<>]{{1,128}}){{2,}}", re.I)
DN_COMMA_RE = re.compile(rf"\b(?:CN|UID|E|emailAddress)\s?=\s?(?:\\,|[^,\n\r\"'<>=])" + r"{1,128}"
                         rf"(?:,\s?{DNKEY}\s?=\s?(?:\\,|[^,\n\r\"'<>=]){{1,128}}){{1,}}", re.I)
PATH_RE = re.compile(r"(/(?:afs/cern\.ch/(?:user|work)/[a-z]|eos/(?:user|home-[a-z])(?:/[a-z])?|"
                     r"store/(?:temp/)?user(?:/rucio)?|store/unmerged/user|home)/)([a-z][a-z0-9_\-]{1,30})(?=/|\b)")
TILDE_RE = re.compile(r"(?<![\w/])~([a-z][a-z0-9_\-]{1,30})(?=/|\b)")
LOOSE_PATH_RE = re.compile(r"(/(?:data|work|scratch|users?)/(?:[\w.\-]+/){0,2})([a-z][a-z0-9_\-]{1,30})(?=/|\b)")
SCOPE_RE = re.compile(r"(?<![\w.])user\.([a-z][a-z0-9\-]{1,30})(?![\w(])")
PHONE_RE = re.compile(r"(?i)(?:tel|phone|mobile|cell|fax|call|ext\.?)[:.]?\s*(\+?\d[\d\s\-.()]{7,20}\d)")
USER_TOKEN_RE = re.compile(r"(?<![\w.\-])([A-Za-z][A-Za-z0-9_\-]{1,38}(?:\.[A-Za-z][A-Za-z0-9_\-]{0,38})?)(?:'s)?(?![\w\-@]|\.\w)")
IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.:]*[_\-.:][A-Za-z0-9_\-.:]*[A-Za-z0-9]")
MENTION_RE = re.compile(r"(?<![\w.@])@([A-Za-z0-9][A-Za-z0-9_\-.]{1,38}[A-Za-z0-9])(?![\w\-@])")
JIRA_MENTION_RE = re.compile(r"\[~(?:accountid:)?([A-Za-z0-9._\-]{2,64})\]")
NAME_TOK = r"[A-ZÀ-ÖØ-ÞŁŚŻŹĆŃ][a-zà-öø-ÿłśżźćńğıšžčř'’\-]{1,20}"
GREET_RE = re.compile(r"\b(?:[Hh]i|[Hh]ello|[Dd]ear|[Hh]ey|[Tt]hanks|[Tt]hank you|[Cc]iao|[Gg]reetings|[Ss]alut|"
                      rf"[Bb]onjour|[Gg]rüezi|[Hh]allo|[Mm]orning)[ \t]*[,!:]?[ \t]+((?:(?:Dr|Prof|Mr|Ms|Mrs)\.?[ \t]+)?"
                      rf"{NAME_TOK}(?:[ \t]+{NAME_TOK})?)\b")
SIGNOFF_RE = re.compile(r"(?m)\b(?:[Tt]hanks|[Cc]heers|[Rr]egards|[Bb]est(?: regards| wishes)?|[Cc]iao|[Tt]hank you|"
                        rf"[Gg]reetings|[Kk]ind regards)[ \t]*[,!.]?[ \t]*\r?\n[ \t]*({NAME_TOK}(?:[ \t]+{NAME_TOK})?)[ \t]*$")
ATTRIB_RE = re.compile(r"(?im)^[ \t>*-]*(?:Author|Committer|Signed-off-by|Co-authored-by|Reviewed-by|Reported-by|"
                       r"Acked-by|Tested-by|Submitter|Reporter|Assignee|From)[ \t]*:[ \t]*"
                       rf"((?:{NAME_TOK}[ \t]+){{0,3}}{NAME_TOK})(?=[ \t]*(?:<|\(|$|,))")
PROSE_RE = re.compile(r"\b(?:created|requested|submitted|reported|assigned|approved|opened|filed|owned|written|"
                      r"maintained|reviewed)\s+(?:by|to|for)\s+((?:(?:" + NAME_TOK + r")(?:\s+" + NAME_TOK +
                      r"){0,2})|(?:[a-z][a-z0-9]{2,15}))\b")
CLI_RE = re.compile(r"(?:--(?:account|user|username|owner|login|requester)|-a)(?:=|\s+)['\"]?([a-z][a-z0-9_\-]{1,30})\b")
ENV_RE = re.compile(r"\b[A-Z_]*(?:ACCOUNT|USER|USERNAME|LOGIN|OWNER)\s*=\s*['\"]?([a-z][a-z0-9_\-]{1,30})\b")
XML_RE = re.compile(r"<(account|user|username|owner|login|author|requester|submitter|creator|created_by|email)>"
                    r"\s*([^<]{1,120}?)\s*</\1>", re.I)
SITE_RE = re.compile(r"(?<![A-Za-z0-9])T[0-3]_[A-Z]{2}_[A-Za-z0-9]+(?:[_\-][A-Za-z0-9]+)*", re.I)  # CMS site / RSE
GREET_STOP = {"all", "everyone", "everybody", "team", "folks", "guys", "there", "again", "both", "you", "for", "in",
              "a", "the", "and", "to", "so", "much", "lot", "anyway", "ok", "regards", "wishes", "cheers", "thanks",
              "advance", "experts", "colleagues", "friends", "people", "sir", "madam", "shifters", "operators",
              "admins", "devs", "developers", "support", "cms", "rucio", "crab", "wmcore", "unified", "jira", "github",
              "world", "note", "notes", "dears", "best", "kind", "hello", "hi", "dear", "this", "that", "it", "we",
              "i", "please", "sorry", "good", "great", "indeed", "yes", "no", "sure", "site", "sites", "data",
              "computing", "operations", "ops", "facilities", "fermilab", "cern", "fnal", "transfer", "transfers",
              "comp", "workflow", "workflows", "production", "tier", "tier0", "dmwm", "pdmv", "crew", "crowd", "dev"}
TEAM_WORDS = {"admins", "ops", "operators", "operations", "team", "support", "experts", "shifters", "group", "crew",
              "managers", "conveners", "coordinators", "developers", "devs", "people", "colleagues"}
PH_SEP = r"[\-‐‑‒–—_ ]"
# "(?<![A-Za-z0-9])" instead of "\b" before each placeholder, so a placeholder glued after "_"
# (e.g. inside an identifier such as "x_user_1a2b3c4d") is un-masked too ("_" is a word character).
PLACEHOLDER_RE = re.compile(r"/DC=ch/DC=cern/OU=Users/CN=dn\\?_[0-9a-f]{8}(?![0-9a-f])|"
                            r"(?<![A-Za-z0-9])user\\?_[0-9a-f]{8}@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b|"
                            rf"(?<![A-Za-z0-9])Person{PH_SEP}[0-9a-f]{{8}}(?![0-9a-f])|(?<![A-Za-z0-9])user\\?_[0-9a-f]{{8}}(?![0-9a-f])|"
                            r"(?<![A-Za-z0-9])dn\\?_[0-9a-f]{8}(?![0-9a-f])|(?<![A-Za-z0-9])phone\\?_[0-9a-f]{8}(?![0-9a-f])", re.I)
FMT = {"person": "Person-{h}", "username": "user_{l}", "email": "user_{l}@example.invalid",
       "dn": "/DC=ch/DC=cern/OU=Users/CN=dn_{l}", "phone": "phone_{l}"}
SEP_RE = re.compile(r"[ \t\r\n  -   　]*")
USERNAME_SHAPE = re.compile(r"[a-z][a-z0-9_.\-]{1,38}")
INVISIBLE_RE = re.compile("[​‌‍⁠﻿­]")
COMBINING_RE = re.compile("[̀-ͯ]")
DECODE_RE = re.compile(r"\\\\u[0-9a-fA-F]{4}|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[nrtbf\"\\/']|%[0-9A-Fa-f]{2}|"
                       r"&(?:#\d{1,6}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z]{2,8});")
TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ß": "ss", "æ": "ae", "Æ": "AE", "đ": "d", "Đ": "D",
                          "œ": "oe", "Œ": "OE", "ı": "i", "þ": "th"})
GERMAN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(TRANSLIT))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.replace("’", "'").lower().split())


def norm_key(k: str) -> str:
    k = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(k)).lower()
    return re.sub(r"[\-.\s]+", "_", k).strip("_")


def is_person_key(k: str) -> bool:
    n = norm_key(k)
    return n in PERSON_KEY_PLURAL or any(n == x or n.endswith("_" + x) for x in PERSON_KEY_SUFFIX)


def norm_placeholder(p: str) -> str:
    p = p.replace("\\_", "_")
    if p[:6].lower() == "person":
        return "Person-" + p[7:15].upper()
    if p.lower().startswith("/dc=ch/dc=cern/ou=users/cn=dn_"):
        return "/DC=ch/DC=cern/OU=Users/CN=dn_" + p[-8:].lower()
    if "@" in p:
        return p.split("@")[0].lower() + "@example.invalid"
    return p.lower()


def json_style(t: str) -> dict:
    """json.dumps parameters that reproduce the layout of the JSON text t (best effort)."""
    st = {"ensure_ascii": bool(re.search(r"\\u[0-9a-fA-F]{4}", t))}
    if "\n" in t.strip():
        m = re.search(r"\n( +)\S", t)
        st["indent"] = len(m.group(1)) if m else 2
    elif not re.search(r'[,:] ', t):
        st["separators"] = (",", ":")
    return st


def _read_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    return out


def _decode_one(g: str):
    try:
        if g.startswith("\\\\u"):
            return chr(int(g[3:], 16))
        if g.startswith("\\u"):
            return chr(int(g[2:], 16))
        if g.startswith("\\x"):
            return chr(int(g[2:], 16))
        if g.startswith("\\"):
            return {"n": " ", "r": " ", "t": " ", "b": " ", "f": " ", '"': '"', "\\": " ", "/": "/", "'": "'"}[g[1]]
        if g.startswith("%"):
            ch = chr(int(g[1:], 16))
            return ch if ch.isprintable() else None
        if g.startswith("&"):
            ch = html.unescape(g)
            return " " if ch == " " else (ch if len(ch) == 1 else None)
    except (ValueError, KeyError, OverflowError):
        return None
    return None


class _View:
    """A decoded copy of s (escapes, %XX, entities -> one char each) with a map back to positions in s."""

    def __init__(self, s: str):
        parts, self.vstart, self.ostart, self.oend = [], [], [], []
        v = pos = 0
        for m in DECODE_RE.finditer(s):
            ch = _decode_one(m.group(0))
            if ch is None:
                continue
            if m.start() > pos:
                seg = s[pos:m.start()]
                parts.append(seg)
                self.vstart.append(v)
                self.ostart.append(pos)
                self.oend.append(None)
                v += len(seg)
            parts.append(ch)
            self.vstart.append(v)
            self.ostart.append(m.start())
            self.oend.append(m.end())
            v += 1
            pos = m.end()
        if pos < len(s):
            parts.append(s[pos:])
            self.vstart.append(v)
            self.ostart.append(pos)
            self.oend.append(None)
        self.text = "".join(parts)
        self.changed = any(e is not None for e in self.oend)

    def start(self, vi: int) -> int:
        k = bisect.bisect_right(self.vstart, vi) - 1
        return self.ostart[k] + (vi - self.vstart[k] if self.oend[k] is None else 0)

    def end(self, vend: int) -> int:
        vi = vend - 1
        k = bisect.bisect_right(self.vstart, vi) - 1
        return self.ostart[k] + (vi - self.vstart[k]) + 1 if self.oend[k] is None else self.oend[k]


class Masker:
    def __init__(self, lists_dir: str | None = None, stop_file: str | None = None, learn: bool | None = None,
                 llm: bool | None = None):
        self.dir = lists_dir or os.environ.get("WS_MASKER_LISTS")
        if not self.dir:  # no default: the private lists folder differs per deployment
            raise RuntimeError("masker: set WS_MASKER_LISTS to the private lists folder (it holds secret.key and the "
                               "name lists; see eval/relay/README.md)")
        stop_file = stop_file or os.environ.get("WS_MASKER_STOP", os.path.join(HERE, "stop_en_top60k.txt"))
        self.learn = bool(int(os.environ.get("WS_MASKER_LEARN", "1"))) if learn is None else learn
        self.llm = bool(int(os.environ.get("WS_MASKER_LLM", "1"))) if llm is None else llm
        with open(os.path.join(self.dir, "secret.key")) as f:
            self.key = bytes.fromhex(f.read().strip())
        self.stop = set()
        if os.path.exists(stop_file):
            with open(stop_file, encoding="utf-8") as f:
                self.stop = {w.strip().lower() for w in f if w.strip()}
        self.not_names = set()          # words never masked as a username or a single name (sites, software ...)
        nn_file = os.environ.get("WS_MASKER_NOT_NAMES") or os.path.join(self.dir, "not_names.txt")
        if os.path.exists(nn_file):
            with open(nn_file, encoding="utf-8") as f:
                self.not_names = {fold(w.strip()) for w in f if w.strip() and not w.startswith("#")}
        self.lock = threading.RLock()
        self.rev: dict = {}             # placeholder -> original (canonical)
        self.fwd: dict = {}             # (kind, canonical) -> placeholder
        self.names: dict = {}           # folded token tuple -> (canonical person, capitalised only)
        self.max_name = 2
        self.pairs: dict = {}           # (first, last) folded -> canonical (for "First M. Last")
        self.single: dict = {}          # folded first / last name -> canonical (full person if unique)
        self.users: dict = {}           # folded username -> canonical
        self.learned_users: set = set()
        self.emails: set = set()
        self.load_stats = collections.Counter()
        self._learned_f = os.path.join(self.dir, "learned.jsonl")
        listed = _read_jsonl(os.path.join(self.dir, "persons.jsonl"))
        for r in listed:
            self._add_person(r.get("v", ""))
        for r in listed:
            self._add_single(r.get("v", ""))
        for r in _read_jsonl(os.path.join(self.dir, "persons_ner.jsonl")):   # offline NER: noisier, capitalised only
            self._add_person(r.get("v", ""), force_caps=True)
        llm_users = []
        if self.llm:                                                         # offline model lists (llm_names.py), v5
            for r in _read_jsonl(os.path.join(self.dir, "persons_llm.jsonl")):
                self._add_person(r.get("v", ""), force_caps=True)
                self.load_stats["persons_llm_rows"] += 1
            llm_users = _read_jsonl(os.path.join(self.dir, "usernames_llm.jsonl"))
            self.load_stats["usernames_llm_rows"] += len(llm_users)
        for r in _read_jsonl(os.path.join(self.dir, "usernames.jsonl")) + _read_jsonl(os.path.join(self.dir, "usernames_extra.jsonl")) + llm_users:
            self._add_user(r.get("v", ""))
        for r in _read_jsonl(os.path.join(self.dir, "emails.jsonl")):
            v = (r.get("v") or "").strip().lower()
            if v:
                self.emails.add(v)
                self.load_stats["emails"] += 1
        self._loading = True
        for r in _read_jsonl(self._learned_f):
            self._learn(r.get("k", ""), r.get("v", ""), persist=False)
        self._loading = False
        self._build_escaped()

    # ------------------------------------------------------------------------------------------- lists
    @staticmethod
    def _tokens(v):
        return [t for t in WORD_RE.findall(v or "") if t != ","]

    def _add_person(self, v: str, force_caps: bool = False):
        toks = self._tokens(v)
        if len(toks) < 2:
            if len(toks) == 1:
                self._add_user(toks[0])
            return
        if NONPERSON.search(v or ""):
            self.load_stats["person_skipped_nonperson"] += 1
            return
        canon = " ".join(v.split())
        f = tuple(fold(t).rstrip(".") for t in toks)
        if all(len(t) <= 1 for t in f) or all(t in GREET_STOP or t in GENERIC for t in f):
            self.load_stats["person_skipped_generic"] += 1
            return
        caps = force_caps or all(t in self.stop for t in f)   # e.g. "Will Grant": only matched when capitalised
        variants = {f, (f[-1],) + f[:-1], (f[-1], ",") + f[:-1]}
        if len(f) >= 3:
            variants |= {(f[0], f[-1]), (f[-1], f[0]), (f[-1], ",", f[0])}
        for var in list(variants):               # hyphenated surnames written with a space
            if any("-" in t for t in var):
                variants.add(tuple(p for t in var for p in t.split("-") if p))
        g = tuple(fold(t.translate(GERMAN)).rstrip(".") for t in toks)    # Müller -> Mueller
        if g != f:
            variants |= {g, (g[-1],) + g[:-1], (g[-1], ",") + g[:-1]}
        for var in variants:
            if var not in self.names:
                self.names[var] = (canon, caps)
                self.max_name = max(self.max_name, len(var))
        if not force_caps:
            self.pairs.setdefault((f[0], f[-1]), canon)
            if f[0]:
                self.names.setdefault((f[0][0], f[-1]), (canon, True))    # "A. Examplova"
        self.load_stats["persons"] += 1
        if caps:
            self.load_stats["persons_caps_only"] += 1

    def _add_single(self, v: str):
        """First and last names (and hyphen parts) of LISTED persons used alone; capitalised, >= 4 letters, not a
        common English or CMS word. A name used by one listed person maps to that person's placeholder."""
        toks = self._tokens(v)
        if len(toks) < 2 or NONPERSON.search(v or ""):
            return
        canon = " ".join(v.split())
        cands = [toks[0], toks[-1]] + [p for p in toks[-1].split("-") if p and p != toks[-1]]
        for tok in cands:
            for f in {fold(tok).rstrip("."), fold(tok.translate(GERMAN)).rstrip(".")}:
                if (len(f) >= 4 and f.replace("'", "").isalpha() and f not in self.stop and f not in GENERIC
                        and f not in ORGS and f not in SERVICE_ACCOUNTS and f not in GREET_STOP and f not in self.not_names):
                    if f not in self.single:
                        self.single[f] = canon
                        self.load_stats["single_names"] += 1
                    elif self.single[f] != canon and " " in self.single[f]:
                        self.single[f] = tok.rstrip(".")      # ambiguous between people: its own placeholder

    def _add_user(self, v: str):
        k = (v or "").strip().lower().rstrip(".,;:")
        if not USERNAME_SHAPE.fullmatch(k):
            self.load_stats["user_skipped_shape"] += 1
            return
        if k in SERVICE_ACCOUNTS or k in GENERIC or k in ORGS or NONPERSON.search(k) or fold(k) in self.not_names:
            self.load_stats["user_skipped_generic"] += 1
            return
        self.users.setdefault(k, k)
        self.load_stats["usernames"] += 1

    def _build_escaped(self):
        """Names with non-ASCII letters as written inside JSON with ensure_ascii, any hex case."""
        pats = {}
        for canon, _ in set(self.names.values()):
            if any(ord(ch) > 127 for ch in canon):
                esc = json.dumps(canon)[1:-1]
                for e in {esc, esc.lower(), re.sub(r"\\u([0-9a-f]{4})", lambda m: "\\u" + m.group(1).upper(), esc)}:
                    pats[e.lower()] = canon
        self.esc_names = pats
        self.esc_re = re.compile("|".join(re.escape(k) for k in sorted(pats, key=len, reverse=True)), re.I) if pats else None
        self.load_stats["escaped_name_variants"] = len(pats)

    def _free_text_user(self, k: str, original: str = "") -> bool:
        """Is a known username distinctive enough to be masked wherever it appears as a word?"""
        if k in GENERIC or k in ORGS or k in SERVICE_ACCOUNTS or k.isdigit() or k in self.stop or fold(k) in self.not_names:
            return False
        if len(k) >= 4:
            return True
        return len(k) == 3 and original == k     # 3-letter logins: only as written, in lower case

    def _persist(self, kind, v):
        if self.learn and not getattr(self, "_loading", False):
            with open(self._learned_f, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": kind, "v": v}, ensure_ascii=False) + "\n")
            os.chmod(self._learned_f, 0o600)

    def _learn(self, kind: str, v: str, persist=True):
        v = (v or "").strip().rstrip(".,;:")
        with self.lock:
            if kind == "username" and v:
                k = v.lower()
                if k in self.users or not USERNAME_SHAPE.fullmatch(k) or k in GENERIC or k in SERVICE_ACCOUNTS \
                        or k in ORGS or NONPERSON.search(k) or SVC_PREFIX.match(k) or fold(k) in self.not_names:
                    return
                self.users[k] = k
                self.learned_users.add(k)
                if persist:
                    self._persist(kind, k)
            elif kind == "person" and v:
                if NONPERSON.search(v):
                    return
                toks = self._tokens(v)
                if len(toks) >= 2 and tuple(fold(t).rstrip(".") for t in toks) not in self.names:
                    self._add_person(v)
                    self._add_single(v)
                    if persist:
                        self._persist(kind, v)
                elif len(toks) == 1:
                    f = fold(toks[0]).rstrip(".")
                    if len(f) >= 3 and f not in self.stop and f not in GREET_STOP and f not in GENERIC \
                            and f not in self.single and f not in self.not_names:
                        self.single[f] = toks[0].rstrip(".")
                        if persist:
                            self._persist(kind, toks[0].rstrip("."))

    # ------------------------------------------------------------------------------------------- placeholders
    def placeholder(self, kind: str, canon: str) -> str:
        key = (kind, canon)
        with self.lock:
            p = self.fwd.get(key)
            if p:
                return p
            salt = 0
            while True:
                msg = f"{kind}:{canon}" + (f"#{salt}" if salt else "")
                h = hmac.new(self.key, msg.encode("utf-8"), hashlib.sha256).hexdigest()[:8]
                p = FMT[kind].format(h=h.upper(), l=h)
                if p not in self.rev or self.rev[p] == canon:
                    break
                salt += 1
            self.fwd[key] = p
            self.rev[p] = canon
            if kind == "dn":
                self.rev[f"dn_{h}"] = canon
            if kind == "email":
                self.rev.setdefault(f"user_{h}", canon)     # the model may drop the domain
            return p

    # ------------------------------------------------------------------------------------------- spans
    def _username_span(self, spans, a, b, u, learn=True):
        u = u.strip().rstrip(".,;:")
        k = u.lower()
        if not k or k in GENERIC or k in SERVICE_ACCOUNTS or k in ORGS or SVC_PREFIX.match(k) or NONPERSON.search(k):
            return
        spans.append((a, a + len(u), "username", self.users.get(k, k)))
        if learn:
            self._learn("username", k)

    def _person_value_span(self, spans, a, b, v):
        lead = len(v) - len(v.lstrip())
        v = v.strip()
        toks = self._tokens(v)
        if not toks or NONPERSON.search(v):
            return
        if len(toks) == 1:
            f = fold(toks[0]).rstrip(".")
            if f in GREET_STOP or f in GENERIC or (f in self.stop and f not in self.single):
                return
            canon = self.single.get(f, toks[0].rstrip("."))
        else:
            canon = self.names.get(tuple(fold(t).rstrip(".") for t in toks), (" ".join(v.split()), False))[0]
        spans.append((a + lead, a + lead + len(v), "person", canon))
        self._learn("person", " ".join(v.split()))

    def _spans(self, s: str):
        """All personal-data spans in a free text (positions in s): list of (start, end, kind, canonical)."""
        spans = []
        for rx in (DN_SLASH_RE, DN_COMMA_RE):
            for m in rx.finditer(s):
                g = m.group(0).rstrip()
                gl = g.lower()
                if "cn=dn_" in gl or not re.search(r"(?i)\b(?:cn|uid|e|emailaddress)\s?=", g):
                    continue
                cn = [c.strip() for c in re.findall(r"(?i)\bCN\s?=\s?([^/,]+)", g)]
                if cn and (any(c.lower().startswith("robot") for c in cn) or
                           all(re.fullmatch(r"(?:host/)?[\w\-]+(?:\.[\w\-]+)+", c.split()[0]) for c in cn if c)):
                    continue                          # host or robot certificate
                spans.append((m.start(), m.start() + len(g), "dn", g))
        for m in USERHOST_RE.finditer(s):
            self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in REALM_RE.finditer(s):
            self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in EMAIL_RE.finditer(s):
            local, sep, dom = m.group(1), m.group(2), m.group(3).lower()
            dom = re.sub(r"\[dot\]|\(dot\)| dot ", ".", dom)
            local_dec = urllib.parse.unquote(local) if "%" in local else local
            if dom == "example.invalid" or FUNCTIONAL_LOCAL.match(local_dec) or USERHOST_RE.match(m.group(0)) \
                    or REALM_RE.fullmatch(m.group(0)):
                continue
            if sep not in ("@", "%40") and not ("." in local_dec or local_dec.lower() in self.users
                                                 or f"{local_dec.lower()}@{dom}" in self.emails):
                continue
            spans.append((m.start(), m.end(), "email", f"{local_dec.lower()}@{dom}"))
        for rx in (PATH_RE, LOOSE_PATH_RE):
            for m in rx.finditer(s):
                u = m.group(2).lower()
                if rx is LOOSE_PATH_RE and u not in self.users:
                    continue
                self._username_span(spans, m.start(2), m.end(2), u)
        for m in TILDE_RE.finditer(s):
            self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in SCOPE_RE.finditer(s):
            u = m.group(1).lower()
            if (u not in GENERIC and u not in self.stop) or u in self.users:
                self._username_span(spans, m.start(1), m.end(1), u)
        for rx in (CLI_RE, ENV_RE):
            for m in rx.finditer(s):
                u = m.group(1).lower()
                if u not in self.stop or u in self.users:
                    self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in JIRA_MENTION_RE.finditer(s):
            self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in XML_RE.finditer(s):
            self._field_span(spans, m.group(1), m.group(2), m.start(2))
        for m in PHONE_RE.finditer(s):
            digits = re.sub(r"\D", "", m.group(1))
            if 9 <= len(digits) <= 15:
                spans.append((m.start(1), m.end(1), "phone", "+" + digits))
        if self.esc_re is not None and "\\u" in s.lower():
            for m in self.esc_re.finditer(s):
                canon = self.esc_names.get(m.group(0).lower())
                if canon:
                    spans.append((m.start(), m.end(), "person", canon))
        # person names: token scan (case- and accent-insensitive, any whitespace incl. line breaks between tokens)
        toks = [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(s)]
        poss = [t[2].endswith(("'s", "’s")) and len(t[2]) > 3 for t in toks]
        ftoks = [(fold(t[2][:-2] if p else t[2]).rstrip(".") if t[2] != "," else ",") for t, p in zip(toks, poss)]
        i, n = 0, len(toks)
        while i < n:
            hit_len = 0
            if ftoks[i] != ",":
                for L in range(min(self.max_name, n - i), 1, -1):
                    key = tuple(ftoks[i:i + L])
                    if key[-1] == "," or key not in self.names:
                        continue
                    canon, caps = self.names[key]
                    if caps and not all(toks[k][2][:1].isupper() for k in range(i, i + L) if toks[k][2] != ","):
                        continue
                    if all(SEP_RE.fullmatch(s[toks[k][1]:toks[k + 1][0]]) for k in range(i, i + L - 1)):
                        last = toks[i + L - 1][2]
                        end = toks[i + L - 1][1] - (2 if poss[i + L - 1] else 1 if last.endswith(".") and len(last) > 2 else 0)
                        spans.append((toks[i][0], end, "person", canon))
                        hit_len = L
                        break
                if not hit_len and i + 2 < n and ftoks[i + 1] != "," and (ftoks[i], ftoks[i + 2]) in self.pairs \
                        and toks[i][2][:1].isupper() and toks[i + 1][2][:1].isupper() and toks[i + 2][2][:1].isupper() \
                        and all(SEP_RE.fullmatch(s[toks[k][1]:toks[k + 1][0]]) for k in (i, i + 1)):
                    end = toks[i + 2][1] - (2 if poss[i + 2] else 0)        # "First M. Last", "First Middle Last"
                    spans.append((toks[i][0], end, "person", self.pairs[(ftoks[i], ftoks[i + 2])]))
                    hit_len = 3
            i += hit_len or 1
        if self.single:     # a listed person's first or last name alone: capitalised, not glued to letters / digits
            for (a, b, w), p, f in zip(toks, poss, ftoks):
                if f in self.single and w[:1].isupper() and (not w.isupper() or len(w) >= 5):
                    nb = s[b:b + 1]
                    pb = s[a - 1:a] if a else ""
                    if (nb and (nb.isalnum() or nb == "_")) or (pb and (pb.isalnum() or pb == "_")):
                        continue
                    spans.append((a, b - (2 if p else 1 if w.endswith(".") else 0), "person", self.single[f]))
        for m in USER_TOKEN_RE.finditer(s):   # usernames as words
            w = m.group(1)
            k = w.lower()
            if k in self.users and self._free_text_user(k, w):
                spans.append((m.start(1), m.end(1), "username", self.users[k]))
        for m in IDENT_RE.finditer(s):         # ... and inside identifiers (login_crab_..., Alice_Examplova, x-login-y)
            pos = m.start()
            for part in re.split(r"([_\-.:])", m.group(0)):
                if part and part not in ("_", "-", ".", ":"):
                    pl = part.lower()
                    if len(pl) >= 4 and pl in self.users and self._free_text_user(pl, pl):
                        spans.append((pos, pos + len(part), "username", self.users[pl]))
                    elif len(pl) >= 4 and fold(part) in self.single and part[:1].isupper():
                        spans.append((pos, pos + len(part), "person", self.single[fold(part)]))
                pos += len(part)
        for m in MENTION_RE.finditer(s):
            k = m.group(1).lower()
            if k in self.users and len(k) >= 3:
                spans.append((m.start(1), m.end(1), "username", self.users[k]))
        for rx in (GREET_RE, SIGNOFF_RE):
            for m in rx.finditer(s):
                name = re.sub(r"^(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+", "", m.group(1))
                ws = name.split()
                if fold(ws[0]) in GREET_STOP or fold(ws[-1]) in TEAM_WORDS:
                    continue
                a = m.start(1) + (len(m.group(1)) - len(name))
                spans.append((a, a + len(name), "person", self.single.get(fold(name), " ".join(ws))))
                self._learn("person", " ".join(ws))
        for m in ATTRIB_RE.finditer(s):
            self._person_value_span(spans, m.start(1), m.end(1), m.group(1))
        for m in PROSE_RE.finditer(s):
            v = m.group(1)
            if v[:1].islower():
                if (v not in self.stop and v not in GENERIC) or v in self.users:
                    self._username_span(spans, m.start(1), m.end(1), v)
            else:
                self._person_value_span(spans, m.start(1), m.end(1), v)
        sites = [(m.start(), m.end()) for m in SITE_RE.finditer(s)]
        if sites:     # a CMS site / RSE name is a place, never a login or a person (T2_XX_Name, T1_XX_Name_Disk)
            spans = [sp for sp in spans if sp[2] not in ("username", "person")
                     or not any(a <= sp[0] and sp[1] <= b for a, b in sites)]
        return spans

    def _apply(self, s: str, spans, counts) -> str:
        if not spans:
            return s
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, pos = [], 0
        for a, b, kind, canon in spans:
            if a < pos or b <= a:
                continue
            out.append(s[pos:a])
            out.append(self.placeholder(kind, canon))
            if counts is not None:
                counts[kind] += 1
            pos = b
        out.append(s[pos:])
        return "".join(out)

    @staticmethod
    def _clean(s: str) -> str:
        if INVISIBLE_RE.search(s):
            s = INVISIBLE_RE.sub("", s)
        if COMBINING_RE.search(s):
            s = unicodedata.normalize("NFC", s)
        return s

    def _mask_free(self, s: str, counts) -> str:
        if not s or len(s) < 2:
            return s
        s = self._clean(s)
        view = _View(s) if DECODE_RE.search(s) else None
        if view is not None and view.changed:
            spans = [(view.start(a), view.end(b), k, c) for a, b, k, c in self._spans(view.text) + self._kv_spans(view.text)
                     if b > a]
        else:
            spans = self._spans(s) + self._kv_spans(s)
        return self._apply(s, spans, counts)

    # ------------------------------------------------------------------------------------------- JSON / fields
    def _field_kind(self, key: str, v: str):
        """For a value under a person field: (kind, canonical) or None (then free-text rules apply)."""
        v0 = v.strip().rstrip(".,;")
        low = v0.lower()
        if not v0 or low in SERVICE_ACCOUNTS or low in GENERIC or low in ORGS or low.startswith(("http://", "https://")) \
                or PLACEHOLDER_RE.fullmatch(v0) or NONPERSON.search(v0):
            return None
        if "@" in v0 and EMAIL_RE.fullmatch(v0):
            return None                       # the e-mail rule handles it
        if re.search(r"(?i)(?:^|/)(?:CN|UID|DC)\s?=", v0):
            return None if "cn=dn_" in low else ("dn", v0)
        if USERNAME_SHAPE.fullmatch(low) and "." not in low:
            if SVC_PREFIX.match(low):
                return None
            self._learn("username", low)
            return ("username", self.users.get(low, low))
        toks = self._tokens(v0)
        if 2 <= len(toks) <= 5 and len(v0) <= 80 and not re.search(r"[\d_/=(){}\[\]]", v0):
            name = " ".join(v0.split())
            key_t = tuple(fold(t).rstrip(".") for t in toks)
            self._learn("person", name)
            return ("person", self.names.get(key_t, (name, False))[0])
        if len(toks) == 1 and v0[:1].isupper() and v0.isalpha() and fold(v0) not in self.stop:
            return ("person", self.single.get(fold(v0), v0))
        return None

    def _field_span(self, spans, key, value, start):
        lead = len(value) - len(value.lstrip())
        fk = self._field_kind(key, value)
        if fk:
            v0 = value.strip().rstrip(".,;")
            spans.append((start + lead, start + lead + len(v0), fk[0], fk[1]))

    KV_RE = re.compile(
        r"(?<![\w])([\"']?)([A-Za-z][A-Za-z0-9_.\-]{1,40})\1(\s*(?:==|=>|->|[:=]))\s*(?:([\"'])((?:\\.|(?!\4)[^\n]){1,200}?)\4|"
        r"([A-Za-z][A-Za-z0-9_.\-]{1,38}(?:@[A-Za-z0-9.\-]+)?(?:[ \t][A-Z][a-zà-ÿ'\-]{1,20}){0,3})(?=[\s,;)\]}<]|$))")

    def _kv_spans(self, s: str):
        """Field rules in text that is not valid JSON: 'account': 'x', owner: x, account=x, createdBy: X Y, a == 'x'."""
        spans = []
        for m in self.KV_RE.finditer(s):
            if not is_person_key(m.group(2)):
                continue
            quoted = m.group(4) is not None
            val = m.group(5) if quoted else m.group(6)
            if val is None:
                continue
            after = s[m.end():m.end() + 1]
            if not quoted and (after == "(" or ("." in val and "@" not in val)):
                continue                      # code: user.get_account(), args.user
            if not quoted and val.lower() in self.stop and val.lower() not in self.users and not val[:1].isupper():
                continue                      # prose: "user: please ..."
            start = m.start(5) if quoted else m.start(6)
            self._field_span(spans, m.group(2), val, start)
        return spans

    def _walk_mask(self, o, counts, key=None, person_parent=False):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                nk = self._mask_free(k, counts) if isinstance(k, str) else k
                pk = isinstance(k, str) and (is_person_key(k) or (person_parent and norm_key(k) in NAME_CHILD_KEYS))
                out[nk] = self._walk_mask(v, counts, k if pk else None, bool(pk) and isinstance(v, (dict, list)))
            return out
        if isinstance(o, list):
            return [self._walk_mask(v, counts, key, person_parent) for v in o]
        if isinstance(o, str):
            if key is not None:
                fk = self._field_kind(str(key), o)
                if fk:
                    if counts is not None:
                        counts[fk[0]] += 1
                    lead, trail = o[:len(o) - len(o.lstrip())], o[len(o.rstrip()):]
                    core = o.strip()
                    tail = core[len(core.rstrip(".,;")):]
                    return lead + self.placeholder(fk[0], fk[1]) + tail + trail
            return self._mask_str(o, counts, depth=1)
        return o

    def _walk_unmask(self, o, counts):
        if isinstance(o, dict):
            return {(self.unmask_text(k, counts) if isinstance(k, str) else k): self._walk_unmask(v, counts)
                    for k, v in o.items()}
        if isinstance(o, list):
            return [self._walk_unmask(v, counts) for v in o]
        if isinstance(o, str):
            return self.unmask_text(o, counts)
        return o

    def _mask_str(self, s: str, counts, depth=0) -> str:
        t = s.strip()
        if depth < 4 and len(t) >= 2 and t[0] in "[{" and t[-1] in "]}":
            try:
                obj = json.loads(t)
            except ValueError:
                obj = None
            if isinstance(obj, (dict, list)):
                masked = self._walk_mask(obj, counts)
                if masked == obj:
                    return s
                body = json.dumps(masked, **json_style(t))
                return s[:len(s) - len(s.lstrip())] + body + s[len(s.rstrip()):]
        if depth < 4 and "\n" in t and t[:1] in "[{":
            lines = s.split("\n")
            parsed = []
            for ln in lines:
                lt = ln.strip()
                if not lt:
                    parsed.append(None)
                    continue
                try:
                    parsed.append(json.loads(lt))
                except ValueError:
                    parsed.append(ln)          # a non-JSON line among JSON lines: free text
            if sum(isinstance(p, (dict, list)) for p in parsed) >= 1:
                out = []
                for ln, p in zip(lines, parsed):
                    if p is None:
                        out.append(ln)
                    elif isinstance(p, (dict, list)):
                        mp = self._walk_mask(p, counts)
                        out.append(ln if mp == p else json.dumps(mp, **json_style(ln)))
                    else:
                        out.append(self._mask_free(ln, counts))
                return "\n".join(out)
        return self._mask_free(s, counts)

    # ------------------------------------------------------------------------------------------- interface
    def mask_text(self, s: str, counts: collections.Counter | None = None) -> str:
        if not isinstance(s, str) or not s:
            return s
        return self._mask_str(s, counts)

    def unmask_text(self, s: str, counts: collections.Counter | None = None, json_escape: bool = False) -> str:
        if not isinstance(s, str) or not s:
            return s
        if INVISIBLE_RE.search(s):
            s2 = INVISIBLE_RE.sub("", s)
            if PLACEHOLDER_RE.search(s2):
                s = s2
        if not PLACEHOLDER_RE.search(s):
            return s
        t = s.strip()
        if not json_escape and len(t) >= 2 and t[0] in "[{" and t[-1] in "]}":
            try:
                obj = json.loads(t)
            except ValueError:
                obj = None
            if isinstance(obj, (dict, list)):
                un = self._walk_unmask(obj, counts)
                if un == obj:
                    return s
                return s[:len(s) - len(s.lstrip())] + json.dumps(un, **json_style(t)) + s[len(s.rstrip()):]

        def rep(m):
            p = m.group(0)
            if "@" in p and not p.lower().startswith("/dc="):
                base = p.split("@")[0].replace("\\_", "_").lower()
                v = self.rev.get(base + "@example.invalid") or self.rev.get(base)
            else:
                v = self.rev.get(norm_placeholder(p))
            if v is None:
                return p
            if counts is not None:
                counts["unmasked"] += 1
            in_json_string = m.start() > 0 and s[m.start() - 1] == '"' and s[m.end():m.end() + 1] == '"'
            return json.dumps(v, ensure_ascii=False)[1:-1] if (json_escape or in_json_string) else v
        return PLACEHOLDER_RE.sub(rep, s)

    def mask_args(self, s: str, counts: collections.Counter | None = None) -> str:
        if not isinstance(s, str) or not s:
            return s
        try:
            obj = json.loads(s)
        except ValueError:
            return self.mask_text(s, counts)
        if isinstance(obj, (dict, list)):
            masked = self._walk_mask(obj, counts)
        elif isinstance(obj, str):
            masked = self._mask_str(obj, counts)
        else:
            return s
        return s if masked == obj else json.dumps(masked, **json_style(s))

    def unmask_args(self, s: str, counts: collections.Counter | None = None) -> str:
        if not isinstance(s, str) or not s:
            return s
        try:
            obj = json.loads(s)
        except ValueError:
            return self.unmask_text(s, counts, json_escape=True)
        if isinstance(obj, (dict, list, str)):
            un = self._walk_unmask(obj, counts)
            return s if un == obj else json.dumps(un, **json_style(s))
        return s

    def stats(self) -> dict:
        return {"persons": len({v[0] for v in self.names.values()}), "name_variants": len(self.names),
                "usernames": len(self.users), "learned_usernames": len(self.learned_users),
                "single_names": len(self.single), "emails_listed": len(self.emails), "placeholders": len(self.rev),
                **{f"load_{k}": v for k, v in sorted(self.load_stats.items())}}
