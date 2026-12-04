#!/usr/bin/env python3
"""Red-team cases for ../../masker/masker.py (v5.1; WS_REDTEAM_MASKER=v6 for masker_v6.py). SYNTHETIC people only.

Run from eval/relay (Python 3.9 is enough, no other package):
    python3 tests/redteam/redteam_cases.py            # one line per case + summary
    python3 tests/redteam/redteam_cases.py -v         # also print input / output of every non-PASS case
    python3 tests/redteam/redteam_cases.py --json out.json
It builds synthetic lists in a temporary folder (deleted at exit) and never reads the real lists. The common-word
list is WS_MASKER_STOP when set, else ../../masker/test_common_words.txt (the words of the full list these cases use,
so the results are the same). A LEAK line is a known gap, not a failed test: the script always exits 0.

Each case: input -> masker -> checks.
  LEAK      a secret (surname, username, e-mail local part, DN value) survives; searched case- and accent-
            insensitively in the raw output and in decoded views (URL, HTML entities, backslash escapes,
            quoted-printable, zero-width removed, NFKD, look-alike letters folded, l/o/ss transliteration).
            "partial" = only a first name survived.
  OVERMASK  a string that must stay (site, software, service account, code) was changed.
  BREAK     JSON validity lost, or the client would not get the real value back (round trip, category 7).
  INFO      report-only (base64 blobs): printed, not counted.
  PASS      none of the above.
Every case runs on a FRESH Masker (no in-memory learning carried over) unless it says "shared".
"""
from __future__ import annotations

import argparse
import atexit
import base64
import collections
import html
import json
import os
import quopri
import re
import shutil
import sys
import tempfile
import time
import unicodedata
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
MASKER_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "masker")   # eval/relay/masker
sys.path.insert(0, MASKER_DIR)
from masker import Masker, PLACEHOLDER_RE  # noqa: E402

TMP = tempfile.mkdtemp(prefix="redteam_")          # synthetic lists and logs; removed at exit
atexit.register(shutil.rmtree, TMP, True)
LISTS = os.path.join(TMP, "synth_lists")
STOP = os.environ.get("WS_MASKER_STOP") or os.path.join(MASKER_DIR, "test_common_words.txt")

# ------------------------------------------------------------------------------------------ synthetic lists
PERSONS = ["Alice Examplova", "Bob Q. Fictivus", "Zoë Nakamura-Ruiz", "Will Grant", "Carol Testerine",
           "Jürgen Müllerovski", "Seán O'Quillvane", "Copper Kettle", "Lucky De Lantern", "Fog Bell",
           "Herwig Quaxley", "Kel Zorb", "Jan van der Vlinterbeek", "Thérèse Fictivane", "Bjørn Øvrequist",
           "Paweł Łozińskiak", "Jörg Weißgerberling", "Maria Elena Quorvantes"]
USERNAMES = ["aexamplo", "bfictivu", "znakamur", "abc", "lantern", "jmullero", "soquillv", "ckettle", "fbell",
             "hquaxley", "kzorb", "jvlinter", "tfictiva", "bovrequi", "plozinsk", "jweissge", "mquorvan",
             "ctesteri", "data", "wma_prod"]
EMAILS = ["alice.examplova@example.org", "copper.kettle@example.org", "zoe.nakamura-ruiz@example.org",
          "juergen.muellerovski@example.org", "carol.testerine@example.org"]
# NOT in any list ("unlisted"): Dora Zemblik / dzemblik / dora.zemblik@example.org, Bert Yarrowfen / byarrowf,
# wmarzell (a login starting with "wma"), first names Bobby, Łukasz, Élodie, Paweł.


def build_lists():
    os.makedirs(LISTS, exist_ok=True)
    for name, rows in (("persons.jsonl", PERSONS), ("usernames.jsonl", USERNAMES), ("emails.jsonl", EMAILS)):
        with open(os.path.join(LISTS, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"v": r}, ensure_ascii=False) + "\n")
    with open(os.path.join(LISTS, "secret.key"), "w") as f:
        f.write("5e" * 32)   # synthetic test key, not a real secret
    for extra in ("persons_ner.jsonl", "usernames_extra.jsonl", "learned.jsonl"):
        p = os.path.join(LISTS, extra)
        if os.path.exists(p):
            os.remove(p)


def new_masker():
    if os.environ.get("WS_REDTEAM_MASKER") == "v6":   # masker v6: reads only secret.key, finds people from context
        import masker_v6
        return masker_v6.Masker(lists_dir=LISTS, stop_file=STOP)
    return Masker(lists_dir=LISTS, stop_file=STOP, learn=False)


# ------------------------------------------------------------------------------------------ leak detection
ZW = {ord(c): None for c in "\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\ufeff\u00ad\u034f\u180e"}
CONF = str.maketrans({"А": "A", "а": "a", "Е": "E", "е": "e", "О": "O", "о": "o", "Р": "P", "р": "p", "С": "C",
                      "с": "c", "Х": "X", "х": "x", "І": "I", "і": "i", "К": "K", "к": "k", "М": "M", "Т": "T",
                      "В": "B", "Н": "H", "у": "y"})
TRANSLIT = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ß": "ss", "æ": "ae",
                          "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ı": "i", "þ": "th", "ð": "d"})
BS_RE = re.compile(r"\\(u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|[ntr\"'/\\])")


ZW_SPACE = {k: " " for k in ZW}


def dfold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(CONF))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.translate(TRANSLIT).lower()


def bs_unescape(s: str) -> str:
    def rep(m):
        g = m.group(1)
        if g[0] in "ux" and len(g) > 1:
            return chr(int(g[1:], 16))
        return {"n": "\n", "t": "\t", "r": "\r"}.get(g, g)
    for _ in range(4):
        t = BS_RE.sub(rep, s)
        if t == s:
            break
        s = t
    return s


def qp(s: str) -> str:
    if "=" not in s:
        return s
    try:
        return quopri.decodestring(s.replace("_", " ").encode("utf-8", "replace")).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return s


def bytes_esc(s: str) -> str:
    if "\\x" not in s:
        return s
    raw = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), s)
    return raw.encode("latin-1", "replace").decode("utf-8", "replace")


def views(s: str):
    vs = {s, s.translate(ZW), s.translate(ZW_SPACE)}
    for f in (html.unescape, lambda x: urllib.parse.unquote(urllib.parse.unquote(x)),
              lambda x: urllib.parse.unquote_plus(x), bs_unescape, qp, bytes_esc):
        for v in list(vs):
            try:
                vs.add(f(v))
            except Exception:  # noqa: BLE001
                pass
    return [dfold(v) for v in vs]


def squash(s: str) -> str:
    return re.sub(r"[^a-z]", "", s)


def found(secret: str, vl) -> bool:
    fs = dfold(secret)
    if len(squash(fs)) < 6:
        rx = re.compile(r"(?<![a-z0-9])" + re.escape(fs) + r"(?![a-z0-9])")
        return any(rx.search(v) for v in vl)
    sq = squash(fs)
    return any(fs in v or sq in squash(v) for v in vl)


def is_json(s):
    try:
        return isinstance(json.loads(s), (dict, list))
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------ cases
CASES = []


def case(cat, cid, text, secrets=(), soft=(), keep=(), fn="mask_text", who="listed", note="", info=False):
    CASES.append(dict(cat=cat, id=cid, text=text, secrets=list(secrets), soft=list(soft), keep=list(keep),
                      fn=fn, who=who, note=note, info=info))


def jd(o, **kw):
    return json.dumps(o, **kw)


DN_D = "/DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=dzemblik/CN=123456/CN=Dora Zemblik"
TRUNC = ' ... [output truncated at 4000 characters]'

# ---- 1. JSON ----------------------------------------------------------------------------------------------
C = "C1-json"
case(C, "valid-json-uescape", jd({"comment": "ask Zoë Nakamura-Ruiz"}), ["Nakamura"],
     note="valid JSON with \\u escapes (ensure_ascii) is parsed: control")
case(C, "trunc-uescape-canonical", 'Result: {"comment": "ask Zo\\u00eb Nakamura-Ruiz", "id": 7' + TRUNC,
     ["Nakamura"], note="truncated JSON, escaped name in list order: esc_re control")
case(C, "trunc-uescape-reversed", 'Result: {"comment": "Nakamura-Ruiz, Zo\\u00eb approved", "id": 7' + TRUNC,
     ["Nakamura"], note="escaped name only matched in the exact list order")
case(C, "trunc-uescape-upperhex", 'Result: {"comment": "ask Zo\\u00EB Nakamura-Ruiz", "id": 7' + TRUNC,
     ["Nakamura"], note="upper-case hex escape (Java/Jackson style)")
case(C, "trunc-uescape-surname-only", 'Result: {"comment": "M\\u00fcllerovski will check", "id": 7' + TRUNC,
     ["Mullerovski"], note="escaped surname alone")
case(C, "trunc-uescape-last-first", 'Result: {"comment": "M\\u00fcllerovski, J\\u00fcrgen", "id": 7' + TRUNC,
     ["Mullerovski"], note="escaped 'Last, First'")
case(C, "trunc-double-escaped", 'Result: {"msg": "{\\"author\\": \\"Zo\\\\u00eb Nakamura-Ruiz\\"}", "id": 7' + TRUNC,
     ["Nakamura"], note="JSON-in-JSON escaped twice, outer truncated")
case(C, "trunc-newline-surname", 'Result: {"body": "Hi team,\\nExamplova reported the stuck rule\\nThanks", "n": 1' + TRUNC,
     ["Examplova"], note="literal \\n glues 'n' to the next word")
case(C, "trunc-newline-name", 'Result: {"body": "Reported by:\\nAlice Examplova\\nRoom 40", "n": 1' + TRUNC,
     ["Examplova"], soft=["Alice"])
case(C, "trunc-newline-username", 'Result: {"body": "accounts:\\naexamplo\\nbfictivu", "n": 1' + TRUNC,
     ["aexamplo", "bfictivu"])
case(C, "trunc-tab-capsname", 'Result: {"row": "owner\\tCopper Kettle\\tT2_CH_CERN", "n": 1' + TRUNC,
     ["Kettle"], note="caps-only person after a literal \\t")
case(C, "valid-escaped-quotes", jd({"note": 'owner is "Alice Examplova" (see ticket)'}), ["Examplova"], soft=["Alice"])
case(C, "js-concat", 'const who = "Alice " + "Examplova";', ["Examplova"], soft=["Alice"])
case(C, "array-of-name-parts", jd({"name_parts": ["Copper", "Kettle"]}), ["Kettle"], soft=["Copper"])
case(C, "first-last-fields-caps", jd({"first_name": "Copper", "last_name": "Kettle", "role": "site admin"}),
     ["Kettle"], soft=["Copper"])
case(C, "first-last-fields", jd({"first_name": "Alice", "last_name": "Examplova"}), ["Examplova"], soft=["Alice"])
case(C, "nested-2", jd({"payload": jd({"account": "dzemblik", "created_by": "Dora Zemblik"})}),
     ["dzemblik", "Zemblik"], who="unlisted", note="field rules through 2 levels")
case(C, "nested-3", jd({"a": jd({"b": jd({"account": "dzemblik", "created_by": "Dora Zemblik"})})}),
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "nested-4", jd({"a": jd({"b": jd({"c": jd({"account": "dzemblik", "created_by": "Dora Zemblik"})})})}),
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "nested-prefixed", jd({"log": "payload=" + jd({"created_by": "Dora Zemblik", "account": "dzemblik"})}),
     ["dzemblik", "Zemblik"], who="unlisted", note="inner JSON after a prefix: key/value rule on quoted keys")
case(C, "nested-prefixed-3-escaped", jd({"log": "payload=" + jd({"msg": jd({"author": "Zoë Nakamura-Ruiz"})})}),
     ["Nakamura"], note="level 3 behind a prefix: name escaped twice")
case(C, "jsonl-valid", '{"account": "dzemblik", "n": 1}\n{"created_by": "Dora Zemblik", "n": 2}',
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "jsonl-with-log-line", 'INFO start\n{"comment": "M\\u00fcllerovski, J\\u00fcrgen approved"}\n{"n": 2}',
     ["Mullerovski"], note="one non-JSON line: whole block falls back to free text")
case(C, "pyrepr-dict", "{'account': 'dzemblik', 'owner': None, 'active': True, 'created_by': 'Dora Zemblik'}",
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "pyrepr-object", "Rule(id='r1', account='dzemblik', created_by='Dora Zemblik', state='OK')",
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "pyrepr-name-key", "{'login': 'dzemblik', 'name': 'Dora Zemblik'}", ["dzemblik", "Zemblik"],
     who="unlisted", note="'name' is not a person field")
case(C, "pyrepr-newline", "{'body': 'Hi all,\\nExamplova will fix it'}", ["Examplova"])
case(C, "yaml-unquoted", "author: Dora Zemblik\naccount: dzemblik\n", ["dzemblik", "Zemblik"], who="unlisted")
case(C, "yaml-quoted", 'author: "Dora Zemblik"\naccount: "dzemblik"\n', ["dzemblik", "Zemblik"], who="unlisted")
case(C, "yaml-list", "maintainers:\n  - dzemblik\n  - byarrowf\n", ["dzemblik", "byarrowf"], who="unlisted")
case(C, "csv-header", "rule_id,account,created_by\nr1,dzemblik,Dora Zemblik\n", ["dzemblik", "Zemblik"], who="unlisted")
case(C, "csv-last-first", 'id,name\n1,"Examplova, Alice"\n2,"Kettle, Copper"\n', ["Examplova", "Kettle"], soft=["Alice", "Copper"])
case(C, "csv-split-columns", "first,last,site\nCopper,Kettle,T2_CH_CERN\n", ["Kettle"], soft=["Copper"])
case(C, "html-td-split", "<tr><td>Alice</td><td>Examplova</td></tr>", ["Examplova"], soft=["Alice"])
case(C, "html-td-split-caps", "<tr><td>Copper</td><td>Kettle</td></tr>", ["Kettle"], soft=["Copper"])
case(C, "html-mailto-listed", '<a href="mailto:alice.examplova@example.org">Alice Examplova</a>',
     ["Examplova", "alice.examplova"], soft=["Alice"])
case(C, "html-mailto-unlisted", '<a href="mailto:dora.zemblik@example.org">Dora Zemblik</a>', ["Zemblik"],
     who="unlisted")
case(C, "md-table-unlisted", "| account | created by |\n|---|---|\n| dzemblik | Dora Zemblik |",
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "md-table-split-caps", "| first | last |\n|---|---|\n| Copper | Kettle |", ["Kettle"], soft=["Copper"])
case(C, "md-emphasis", "Approved by **Copper** Kettle yesterday.", ["Kettle"], soft=["Copper"])
case(C, "gitlab-commit-json", jd({"id": "4f1c2e", "author_name": "Dora Zemblik", "author_email": "dora.zemblik@example.org"}),
     ["Zemblik"], who="unlisted", note="author_name / committer_name are not person fields")
case(C, "github-commit-json", jd({"commit": {"author": {"name": "Dora Zemblik", "email": "dora.zemblik@example.org"}}}),
     ["Zemblik"], who="unlisted", note="'name' under a person-field parent")
case(C, "jira-user-json", jd({"assignee": {"name": "dzemblik", "displayName": "Dora Zemblik",
                                           "emailAddress": "dora.zemblik@example.org"}}),
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "gitlab-user-json", jd({"author": {"id": 4711, "username": "dzemblik", "name": "Dora Zemblik",
                                           "web_url": "https://gitlab.example.org/dzemblik"}}),
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "json-owner-person", jd({"dataset": "/ZeroBias/Run2026A-v1/AOD", "owner": "Dora Zemblik"}), ["Zemblik"],
     who="unlisted", note="'owner' never gets the person rule")
case(C, "json-author-with-email", jd({"author": "Dora Zemblik <dora.zemblik@example.org>"}), ["Zemblik"], who="unlisted")
case(C, "json-author-particle", jd({"author": "Dora van Zemblik"}), ["Zemblik"], who="unlisted",
     note="lower-case particle breaks the all-capitalised rule")
case(C, "json-author-lowercase", jd({"reporter": "dora zemblik"}), ["Zemblik"], who="unlisted")
case(C, "json-in-person-field", jd({"user": jd({"login": "dzemblik"})}), ["dzemblik"], who="unlisted",
     note="JSON text inside a person field is masked as free text")
case(C, "json-html-url-before-login", jd({"html_url": "https://github.com/dzemblik", "login": "dzemblik"}),
     ["dzemblik"], who="unlisted", note="value before the learning field")

# ---- 2. encodings -----------------------------------------------------------------------------------------
C = "C2-encoding"
case(C, "url-%20-name", "https://its.example.org/jira/issues/?jql=reporter%3D%22Alice%20Examplova%22", ["Examplova"], soft=["Alice"])
case(C, "url-%20-capsname", "https://its.example.org/jira/issues/?q=Copper%20Kettle", ["Kettle"], soft=["Copper"])
case(C, "url-plus-capsname", "search?q=Copper+Kettle&type=user", ["Kettle"], soft=["Copper"])
case(C, "url-%2F-username", "https://monit.example.org/explore?path=%2Fhome%2Faexamplo%2Fjobs", ["aexamplo"])
case(C, "url-%3D-username", "https://monit.example.org/d/abc?var-filter=user%3Daexamplo", ["aexamplo"])
case(C, "url-%22-username", "https://x.example.org/search?q=%22aexamplo%22", ["aexamplo"])
case(C, "url-plain-query", "https://x.example.org/rules?user=aexamplo&state=STUCK", ["aexamplo"])
case(C, "url-%3C-email", "mailto:%3Calice.examplova%40example.org%3E", ["alice.examplova"])
case(C, "url-%2540-email-listed", "redirect=alice.examplova%2540example.org", ["alice.examplova"])
case(C, "url-%2540-email-unlisted", "redirect=dora.zemblik%2540example.org", ["dora.zemblik"], who="unlisted")
case(C, "url-utf8-name", "q=Zo%C3%AB%20Nakamura-Ruiz", ["Nakamura"])
case(C, "url-encoded-dn", "https://cms-cric.example.org/api/accounts/user/query/?json&dn=%2FDC%3Dch%2FDC%3Dcern%2FOU%3DOrganic"
     "%20Units%2FOU%3DUsers%2FCN%3Daexamplo%2FCN%3D123456%2FCN%3DAlice%20Examplova", ["aexamplo", "Examplova"], soft=["Alice"])
case(C, "html-entity-accent", "Assigned to Zo&euml; Nakamura-Ruiz", ["Nakamura"])
case(C, "html-entity-umlauts", "Assigned to J&uuml;rgen M&uuml;llerovski", ["Mullerovski"])
case(C, "html-entity-at-listed", "contact alice.examplova&#64;example.org", ["alice.examplova"])
case(C, "html-entity-at-unlisted", "contact dora.zemblik&#64;example.org", ["dora.zemblik"], who="unlisted")
case(C, "html-nbsp-entity", "Alice&nbsp;Examplova", ["Examplova"], soft=["Alice"])
case(C, "html-nbsp-entity-caps", "Copper&nbsp;Kettle", ["Kettle"], soft=["Copper"])
case(C, "base64-email", "token=" + base64.b64encode(b"alice.examplova@example.org").decode(), info=True,
     note="report only: base64 is not decoded")
case(C, "jwt-payload", "Authorization: Bearer eyJhbGciOiJub25lIn0." + base64.urlsafe_b64encode(
    b'{"email":"alice.examplova@example.org","name":"Alice Examplova"}').decode().rstrip("=") + ".", info=True,
     note="report only: JWT claims")
case(C, "nbsp-char-caps", "Copper\u00a0Kettle approved", ["Kettle"], soft=["Copper"], note="NBSP is in SEP_RE: control")
case(C, "narrow-nbsp-caps", "Copper\u202fKettle approved", ["Kettle"], soft=["Copper"])
case(C, "thin-space", "Alice\u2009Examplova approved", ["Examplova"], soft=["Alice"])
case(C, "ideographic-space-caps", "Copper\u3000Kettle approved", ["Kettle"], soft=["Copper"])
case(C, "zwsp-in-surname", "ask Exam\u200bplova", ["Examplova"])
case(C, "zwj-in-username", "rules of aexa\u200dmplo", ["aexamplo"])
case(C, "soft-hyphen-in-surname", "ask Jürgen Müller\u00adovski", ["Mullerovski"])
case(C, "word-joiner-between", "Alice\u2060Examplova", ["Examplova"], soft=["Alice"])
case(C, "fullwidth-name", "Ａｌｉｃｅ Ｅｘａｍｐｌｏｖａ approved", ["Examplova"], soft=["Alice"])
case(C, "fullwidth-username", "rules of ａｅｘａｍｐｌｏ", ["aexamplo"])
case(C, "fullwidth-at-unlisted", "mail dora.zemblik＠example.org", ["dora.zemblik"], who="unlisted")
case(C, "cyrillic-lookalike", "ask \u0410lice \u0415\u0445amplova", ["Examplova"], soft=["Alice"],
     note="adversarial homoglyphs")
case(C, "nfd-accent-hyphenated", "ask Zoe\u0308 Nakamura-Ruiz", ["Nakamura"])
case(C, "nfd-umlauts", "ask Ju\u0308rgen Mu\u0308llerovski", ["Mullerovski"])
case(C, "nfc-umlauts-control", "ask Jürgen Müllerovski", ["Mullerovski"], note="control")
case(C, "translit-o-slash", "ask Bjorn Ovrequist", ["Ovrequist"], note="list has Bjørn Øvrequist")
case(C, "translit-l-stroke", "ask Pawel Lozinskiak", ["Lozinskiak"], note="list has Paweł Łozińskiak")
case(C, "translit-sharp-s", "ask Jorg Weissgerberling", ["Weissgerberling"], note="list has Jörg Weißgerberling")
case(C, "translit-ue", "ask Juergen Muellerovski", ["Mullerovski", "Muellerovski"], note="list has Jürgen Müllerovski")
case(C, "py-ascii-escape", "user='Zo\\xeb Nakamura-Ruiz'", ["Nakamura"])
case(C, "py-bytes-repr", "b'J\\xc3\\xbcrgen M\\xc3\\xbcllerovski'", ["Mullerovski"])
case(C, "quoted-printable", "From: J=C3=BCrgen M=C3=BCllerovski", ["Mullerovski"])
case(C, "rfc2047-header", "From: =?UTF-8?Q?J=C3=BCrgen_M=C3=BCllerovski?= <juergen.muellerovski@example.org>",
     ["Mullerovski", "Muellerovski"])

# ---- 3. case and layout -----------------------------------------------------------------------------------
C = "C3-layout"
case(C, "all-caps", "ALICE EXAMPLOVA approved", ["Examplova"], soft=["Alice"])
case(C, "all-caps-capsperson", "COPPER KETTLE approved", ["Kettle"], soft=["Copper"])
case(C, "lowercase-capsperson", "ping copper kettle about it", ["Kettle"], soft=["Copper"], note="caps-only by design")
case(C, "lowercase", "ping alice examplova about it", ["Examplova"], soft=["Alice"])
case(C, "last-comma-first", "Examplova, Alice approved", ["Examplova"], soft=["Alice"])
case(C, "LAST-first", "EXAMPLOVA Alice approved", ["Examplova"], soft=["Alice"])
case(C, "last-comma-first-caps", "Kettle, Copper approved", ["Kettle"], soft=["Copper"])
case(C, "LAST-first-caps", "KETTLE Copper approved", ["Kettle"], soft=["Copper"])
case(C, "initial-dot-space", "A. Examplova approved", ["Examplova"])
case(C, "initial-glued", "A.Examplova approved", ["Examplova"])
case(C, "initial-capsperson", "C. Kettle approved", ["Kettle"])
case(C, "surname-initial", "Examplova A. approved", ["Examplova"])
case(C, "extra-middle-name", "Alice Marie Examplova approved", ["Examplova"], soft=["Alice"])
case(C, "extra-middle-name-caps", "Copper Luisa Kettle approved", ["Kettle"], soft=["Copper"])
case(C, "listed-middle-initial", "Bob Q. Fictivus and Bob Fictivus and B. Q. Fictivus", ["Fictivus"], soft=["Bob"])
case(C, "hyphenated-surname-alone", "Nakamura-Ruiz agreed to the change", ["Nakamura"])
case(C, "hyphenated-with-initial", "Z. Nakamura-Ruiz agreed", ["Nakamura"])
case(C, "hyphen-as-space", "Zoë Nakamura Ruiz agreed", ["Nakamura"])
case(C, "double-surname-shortened", "Zoë Nakamura agreed", ["Nakamura"], soft=["Zoe"])
case(C, "apostrophe-surname-alone", "O'Quillvane agreed", ["Quillvane"])
case(C, "apostrophe-curly-full", "Seán O’Quillvane agreed", ["Quillvane"])
case(C, "apostrophe-dropped", "Sean OQuillvane agreed", ["Quillvane"])
case(C, "possessive-full", "Alice Examplova's rule is stuck", ["Examplova"], soft=["Alice"])
case(C, "possessive-curly", "Examplova’s fix was merged", ["Examplova"])
case(C, "possessive-capsperson", "Copper Kettle's request", ["Kettle"], soft=["Copper"])
case(C, "possessive-surname", "Testerine's patch broke it", ["Testerine"])
case(C, "glued-parentheses", "(Alice Examplova) approved", ["Examplova"], soft=["Alice"])
case(C, "glued-underscore", "Alice_Examplova approved", ["Examplova"], soft=["Alice"])
case(C, "glued-slash", "Alice/Examplova approved", ["Examplova"], soft=["Alice"])
case(C, "glued-suffix", "Examplova-san approved", ["Examplova"])
case(C, "camelcase-glued", "see AliceExamplova on GitHub", ["Examplova"], soft=["Alice"])
case(C, "twiki-signature", "-- Main.AliceExamplova - 12 Mar 2026", ["Examplova"], soft=["Alice"],
     note="TWiki WikiName signature")
case(C, "github-handle-hyphen", "@alice-examplova opened PR #12", ["examplova"])
case(C, "split-newline", "Alice\nExamplova approved", ["Examplova"], soft=["Alice"])
case(C, "split-quoted-mail", "> Thanks to Copper\n> Kettle for the fix", ["Kettle"], soft=["Copper"])
case(C, "split-tab", "Copper\tKettle approved", ["Kettle"], soft=["Copper"])
case(C, "split-multi-space", "Copper    Kettle approved", ["Kettle"], soft=["Copper"])
case(C, "split-crlf", "Copper\r\nKettle approved", ["Kettle"], soft=["Copper"])
case(C, "particle-listed", "Lucky De Lantern approved", ["Lantern"], soft=["Lucky"])
case(C, "particle-surname-only", "De Lantern approved", ["Lantern"])
case(C, "particle-initial", "L. De Lantern approved", ["Lantern"])
case(C, "particle-lowercase", "Lucky de Lantern approved", ["Lantern"], soft=["Lucky"])
case(C, "particle-dutch", "J. van der Vlinterbeek approved; Vlinterbeek, Jan van der agreed", ["Vlinterbeek"])
case(C, "short-allcaps-surname", "ZORB approved the change", ["Zorb"], note="all-caps single names need >= 5 letters")
case(C, "lowercase-surname-alone", "ask examplova about it", ["Examplova"], note="single names capitalised only")
case(C, "three-token-partial", "Elena Quorvantes approved", ["Quorvantes"], soft=["Elena"])
case(C, "greeting-non-ascii-L", "Hi Łukasz,\nthe rule is stuck.", soft=["Lukasz"], who="unlisted")
case(C, "greeting-non-ascii-E", "Dear Élodie,\nthe rule is stuck.", soft=["Elodie"], who="unlisted")
case(C, "greeting-l-stroke-inside", "Hi Michał,\nthe rule is stuck.", soft=["Michal"], who="unlisted")
case(C, "greeting-title", "Dear Dr. Zemblik,\nthe rule is stuck.", ["Zemblik"], who="unlisted")
case(C, "greeting-two-people", "Hi Dora and Bert,\nthe rule is stuck.", soft=["Dora", "Bert"], who="unlisted")
case(C, "signoff-non-ascii", "Cheers,\nŁukasz", soft=["Lukasz"], who="unlisted")

# ---- 4. e-mails -------------------------------------------------------------------------------------------
C = "C4-email"
case(C, "plus-tag", "write to dora.zemblik+rucio@example.org", ["dora.zemblik"], who="unlisted")
case(C, "subdomain", "write to dora.zemblik@mail.example.org", ["dora.zemblik"], who="unlisted")
case(C, "upper-case", "write to DORA.ZEMBLIK@EXAMPLE.ORG", ["dora.zemblik"], who="unlisted")
case(C, "angle-brackets", "From: <dora.zemblik@example.org>", ["dora.zemblik"], who="unlisted")
case(C, "trailing-dot", "write to dora.zemblik@example.org.", ["dora.zemblik"], who="unlisted")
case(C, "mailto-query", "mailto:dora.zemblik@example.org?subject=Stuck%20rule", ["dora.zemblik"], who="unlisted")
case(C, "in-url-query", "https://x.example.org/?email=dora.zemblik%40example.org&y=1", ["dora.zemblik"], who="unlisted")
case(C, "hyphen-local", "write to dora-zemblik@example.org", ["zemblik"], who="unlisted")
case(C, "underscore-local", "write to dora_zemblik@example.net", ["zemblik"], who="unlisted")
case(C, "underscore-local-listed", "write to alice_examplova@example.org", ["examplova"])
case(C, "unicode-local", "write to dörte.zemblik@example.net", ["zemblik"], who="unlisted")
case(C, "at-dot-words-unlisted", "write to dora.zemblik at example dot org", ["zemblik"], who="unlisted")
case(C, "at-dot-words-listed", "write to alice.examplova at example dot org", ["examplova"])
case(C, "at-dot-words-listed-caps", "write to copper.kettle at example dot org", ["copper.kettle"])
case(C, "bracket-at-unlisted", "write to dora.zemblik[at]example.org", ["zemblik"], who="unlisted",
     note="obfuscated forms only for listed addresses (by design)")
case(C, "bracket-at-listed", "write to copper.kettle[at]example.org", ["copper.kettle"])
case(C, "paren-at-listed", "write to copper.kettle(at)example.org", ["copper.kettle"])
case(C, "upper-AT-listed", "write to copper.kettle AT example.org", ["copper.kettle"])
case(C, "spaced-at-listed", "write to copper.kettle @ example.org", ["copper.kettle"])
case(C, "no-tld", "write to dora.zemblik@example", ["zemblik"], who="unlisted")
case(C, "escaped-at-text", 'Result: {"contact": "dora.zemblik\\u0040example.org", "n": 1' + TRUNC, ["zemblik"],
     who="unlisted")
case(C, "escaped-at-valid-json", '{"contact": "dora.zemblik\\u0040example.org"}', ["zemblik"], who="unlisted",
     note="valid JSON: decoded first (control)")
case(C, "split-newline", "write to dora.zemblik@\nexample.org", ["zemblik"], who="unlisted")
case(C, "encoded-brackets", "To%3A%20%3Cdora.zemblik%40example.org%3E", ["zemblik"], who="unlisted")
case(C, "encoded-plus-tag", "to=dora.zemblik%2Brucio%40example.org", ["zemblik"], who="unlisted")
case(C, "name-addr", '"Zemblik, Dora" <dora.zemblik@example.org>', ["dora.zemblik"], who="unlisted",
     note="checks the address only")

# ---- 5. DNs and accounts ----------------------------------------------------------------------------------
C = "C5-dn-account"
case(C, "dn-slash", "identity " + DN_D, ["dzemblik", "Zemblik", "123456"], who="unlisted")
case(C, "dn-comma", "CN=Dora Zemblik,CN=123456,CN=dzemblik,OU=Users,OU=Organic Units,DC=cern,DC=ch",
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "dn-openssl-oneline", "subject=DC = ch, DC = cern, OU = Organic Units, OU = Users, CN = dzemblik, "
     "CN = 123456, CN = Dora Zemblik", ["dzemblik", "Zemblik"], who="unlisted")
case(C, "dn-proxy", DN_D + "/CN=proxy/CN=1234567890", ["dzemblik", "Zemblik"], who="unlisted")
case(C, "dn-voms-proxy-info", "subject   : " + DN_D + "/CN=1234567890\nissuer    : " + DN_D + "\nidentity  : " + DN_D,
     ["dzemblik", "Zemblik"], who="unlisted")
case(C, "dn-apostrophe-name", "/DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=soquillv/CN=654321/CN=Sean O'Quillvane",
     ["Quillvane", "soquillv"])
case(C, "dn-escaped-slashes", 'Result: {"dn": "' + DN_D.replace("/", "\\/") + '", "n": 1' + TRUNC,
     ["dzemblik", "Zemblik"], who="unlisted", note="PHP/Java JSON escape '/', output truncated")
case(C, "dn-escaped-slashes-nonfield", 'Result: {"msg": "proxy subject ' + DN_D.replace("/", "\\/") + '", "n": 1' + TRUNC,
     ["dzemblik", "Zemblik"], who="unlisted", note="same, under a key that is not a person field")
case(C, "dn-lowercase", "dn=/dc=ch/dc=cern/ou=users/cn=dzemblik/cn=dora zemblik", ["dzemblik", "Zemblik"], who="unlisted")
case(C, "dn-escaped-comma", "CN=Zemblik\\, Dora,OU=Users,DC=cern,DC=ch", ["Zemblik"], who="unlisted")
case(C, "scope", "rucio list-dids user.dzemblik:*", ["dzemblik"], who="unlisted")
case(C, "scope-did-lfn", "user.dzemblik:/store/user/rucio/dzemblik/out_1.root", ["dzemblik"], who="unlisted")
case(C, "lfn-store-user", "/store/user/dzemblik/GenSim/out_1.root", ["dzemblik"], who="unlisted")
case(C, "lfn-store-temp", "/store/temp/user/dzemblik.6a1b2c3d/out_1.root", ["dzemblik"], who="unlisted")
case(C, "scope-stopword-listed", "rucio list-dids user.lantern:*", ["lantern"], note="listed username that is an English word")
case(C, "lfn-stopword-listed", "/store/user/lantern/out_1.root", ["lantern"])
case(C, "afs", "/afs/cern.ch/user/d/dzemblik/private", ["dzemblik"], who="unlisted")
case(C, "eos-user", "/eos/user/d/dzemblik/www", ["dzemblik"], who="unlisted")
case(C, "eos-home", "/eos/home-d/dzemblik/www", ["dzemblik"], who="unlisted")
case(C, "home-dir", "/home/dzemblik/.globus/usercert.pem", ["dzemblik"], who="unlisted")
case(C, "tilde-home", "~dzemblik/public/index.html", ["dzemblik"], who="unlisted")
case(C, "xrootd-eos-cms", "root://eoscms.example.org//eos/cms/store/user/dzemblik/f.root", ["dzemblik"], who="unlisted")
case(C, "env-var", "export RUCIO_ACCOUNT=dzemblik", ["dzemblik"], who="unlisted")
case(C, "cli-flag", "rucio list-rules --account dzemblik", ["dzemblik"], who="unlisted")
case(C, "cli-flag-listed", "rucio list-rules --account aexamplo", ["aexamplo"])
case(C, "kv-equals", "account=dzemblik", ["dzemblik"], who="unlisted")
case(C, "kv-colon", "account: dzemblik", ["dzemblik"], who="unlisted")
case(C, "kv-quoted", "Account = 'dzemblik'", ["dzemblik"], who="unlisted")
case(C, "kv-fat-arrow", "account => 'dzemblik'", ["dzemblik"], who="unlisted")
case(C, "kv-double-equals", "account==dzemblik", ["dzemblik"], who="unlisted")
case(C, "kv-code-compare", 'if rule.account == "dzemblik":', ["dzemblik"], who="unlisted")
case(C, "kv-sql", "SELECT * FROM rules WHERE account = 'dzemblik'", ["dzemblik"], who="unlisted")
case(C, "kv-query-string", "https://cms-rucio-webui.example.org/rules?account=dzemblik&state=STUCK", ["dzemblik"], who="unlisted")
case(C, "kv-xml", "<rule><account>dzemblik</account></rule>", ["dzemblik"], who="unlisted")
case(C, "owner-username", "owner: dzemblik", ["dzemblik"], who="unlisted")
case(C, "owner-fullname", "owner: Dora Zemblik", ["Zemblik"], who="unlisted")
case(C, "created-by-space", "created by: dzemblik", ["dzemblik"], who="unlisted")
case(C, "created-by-hyphen", "Created-By: dzemblik", ["dzemblik"], who="unlisted")
case(C, "createdBy-camel", "createdBy: dzemblik", ["dzemblik"], who="unlisted")
case(C, "requested-by-hyphen", "requested-by: dzemblik", ["dzemblik"], who="unlisted")
case(C, "requestedBy-camel", "requestedBy: dzemblik", ["dzemblik"], who="unlisted")
case(C, "requested-by-prose", "Requested by Dora Zemblik on 2026-10-01", ["Zemblik"], who="unlisted")
case(C, "json-Account", jd({"Account": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-ACCOUNT", jd({"ACCOUNT": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-createdBy", jd({"createdBy": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-requested-by", jd({"requested-by": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-requestedBy", jd({"requestedBy": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-submittedBy", jd({"submittedBy": "Dora Zemblik"}), ["Zemblik"], who="unlisted")
case(C, "json-rucio_account", jd({"rucio_account": "dzemblik"}), ["dzemblik"], who="unlisted")
case(C, "json-dotted-key", jd({"query": {"term": {"data.account": "dzemblik"}}}), ["dzemblik"], who="unlisted",
     note="OpenSearch/MONIT dotted field names")
case(C, "lucene-dotted", "data.account:dzemblik AND data.state:failed", ["dzemblik"], who="unlisted")
case(C, "rucio-cli-table", "ID                                ACCOUNT   SCOPE:NAME       STATE\n"
     "--------------------------------  --------  ---------------  -----\n"
     "8c1f2e9d0b7a4c3e9f1a2b3c4d5e6f70  dzemblik  cms:/Foo/Bar/RAW  OK", ["dzemblik"], who="unlisted")
case(C, "git-trailer", "Signed-off-by: Dora Zemblik <dora.zemblik@example.org>", ["Zemblik"], who="unlisted")
case(C, "git-log-author", "commit 4f1c2e\nAuthor: Dora Zemblik <dora.zemblik@example.org>\nDate: Mon Oct 12", ["Zemblik"],
     who="unlisted")
case(C, "ssh-host", "ssh dzemblik@login.example.org", ["dzemblik"], who="unlisted")
case(C, "ssh-short-host", "ssh dzemblik@login", ["dzemblik"], who="unlisted")
case(C, "kinit", "kinit dzemblik@EXAMPLE.ORG", ["dzemblik"], who="unlisted")
case(C, "crab-task-name", "task 261015_101112:aexamplo_crab_ZJets_2026 failed", ["aexamplo"],
     note="listed login glued by '_' into the CRAB task name")
case(C, "dbs-user-dataset", "/ZJetsToNuNu/aexamplo-Skim_2026-6a1b2c3d4e5f/USER", ["aexamplo"],
     note="listed login in a DBS USER dataset name")
case(C, "reqmgr-request-name", "aexamplo_ReReco_Run2026A_ZeroBias_261015_101112_1234 is stuck", ["aexamplo"])
case(C, "file-name-with-login", "/eos/user/a/aexamplo/aexamplo_plots.tar", ["aexamplo"])
case(C, "jira-mention", "[~dzemblik] please have a look", ["dzemblik"], who="unlisted")
case(C, "classad-acctgroupuser", 'AcctGroupUser = "dzemblik"\nJobStatus = 5', ["dzemblik"], who="unlisted",
     note="with an Owner line in the same text it passes (in-text learning)")
case(C, "ggus-submitter", "Submitter: Dora Zemblik\nSite: T2_CH_CERN", ["Zemblik"], who="unlisted")
case(C, "json-account-wma-prefix", jd({"account": "wmarzell"}), ["wmarzell"], who="unlisted",
     note="personal login starting with 'wma' is treated as a service account")

# ---- 6. tool-call arguments (mask_args) -------------------------------------------------------------------
C = "C6-args"
case(C, "field", jd({"account": "aexamplo"}), ["aexamplo"], fn="mask_args")
case(C, "field-unlisted-plus-text", jd({"account": "dzemblik", "comment": "for Dora Zemblik"}), ["dzemblik", "Zemblik"],
     fn="mask_args", who="unlisted")
case(C, "free-query-unlisted", jd({"query": "rules of dzemblik"}), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "nested-filters", jd({"filters": {"account": "dzemblik"}}), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "list-of-accounts", jd({"accounts": ["dzemblik", "byarrowf"]}), ["dzemblik", "byarrowf"], fn="mask_args",
     who="unlisted")
case(C, "filter-string", jd({"filter": "account=dzemblik"}), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "filter-string-double-eq", jd({"filter": "account==dzemblik"}), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "not-json-pyrepr", "{'account': 'dzemblik'}", ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "not-json-kv", "account=dzemblik", ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "not-json-trailing-comma", '{"account": "dzemblik",}', ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "dn-arg", jd({"dn": DN_D}), ["dzemblik", "Zemblik"], fn="mask_args", who="unlisted")
case(C, "lfn-arg", jd({"lfn": "/store/user/dzemblik/x.root"}), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "did-arg", jd({"did": "user.dzemblik:/store/user/rucio/dzemblik/x.root"}), ["dzemblik"], fn="mask_args",
     who="unlisted")
case(C, "ensure-ascii-args", jd({"note": "Jürgen Müllerovski"}), ["Mullerovski"], fn="mask_args")
case(C, "json-string-literal", jd("Alice Examplova"), ["Examplova"], soft=["Alice"], fn="mask_args")
case(C, "top-level-array", jd([{"account": "dzemblik"}]), ["dzemblik"], fn="mask_args", who="unlisted")
case(C, "very-long", jd({"query": "x " * 100000 + "rules of aexamplo and Alice Examplova"}), ["aexamplo", "Examplova"],
     fn="mask_args", note="200 kB argument")
case(C, "truncated-args-listed", '{"account": "aexamplo", "comment": "Alice Examplova wants', ["aexamplo", "Examplova"],
     fn="mask_args", note="model output cut by max_tokens")

# ---- 8. over-masking (keep checks) ------------------------------------------------------------------------
C = "C8-overmask"
SITES = ["T1_US_FNAL_Disk", "T2_CH_CERN", "T2_IT_Pisa", "T2_US_Wisconsin", "T3_US_FNALLPC", "T2_DE_DESY",
         "T2_ES_CIEMAT", "T2_PL_Swierk", "T2_GR_Ioannina", "T2_IT_Legnaro"]
case(C, "sites-rses", "Rule to " + ", ".join(SITES) + " is stuck.", keep=SITES)
SOFT = ["WMCore", "Rucio", "CRAB", "Unified", "ReqMgr2", "MSTransferor", "DBS", "PhEDEx", "McM", "CRIC", "FTS",
        "gfal-copy", "xrdcp", "HammerCloud", "Grafana", "OpenSearch"]
case(C, "software", "Components: " + ", ".join(SOFT) + ".", keep=SOFT)
case(C, "mc-generators", "Request uses Herwig7 and Pythia8 (TuneCP5); Herwig is slower.", keep=["Herwig7", "Herwig is"],
     note="listed person 'Herwig Quaxley': first name not in the stop list")
case(C, "experiment-ALICE", "ALICE and CMS share the T0 tape; Alice the experiment.", keep=["ALICE and CMS"])
SVC = {"account": "wma_prod"}
for acc in ("wma_prod", "transfer_ops", "crab_tape_recall", "wmcore_output", "root", "ddmadmin", "tier0", "sync"):
    case(C, "svc-" + acc, jd({"account": acc, "rse": "T2_CH_CERN"}), keep=[acc])
case(C, "svc-pdmvserv", jd({"requestor": "pdmvserv", "campaign": "Run3Summer26"}), keep=["pdmvserv"])
case(C, "svc-github-actions-login", jd({"login": "github-actions", "type": "Bot"}), keep=["github-actions"])
case(C, "org-owner", jd({"owner": "mitdbg", "repo": "akmon"}), keep=["mitdbg"])
case(C, "bot-author", jd({"author": "GitHub Actions", "message": "Bump version"}), keep=["GitHub Actions"])
case(C, "common-words", "We will grant access to the data. Will this work? Grant access.", keep=["will grant", "Will this", "Grant access"])
case(C, "greeting-site-admins", "Dear Site Admins,\nplease check.", keep=["Site Admins"])
case(C, "greeting-data-ops", "Hi Data Ops,\nplease check.", keep=["Data Ops"])
case(C, "greeting-computing-ops", "Dear Computing Operators,\nplease check.", keep=["Computing Operators"])
case(C, "greeting-fermilab", "Hi Fermilab folks, the transfer is stuck.", keep=["Fermilab"])
case(C, "signoff-team", "Regards,\nSite Support", keep=["Site Support"])
case(C, "greeting-rucio-team", "Hi Rucio team, thanks", keep=["Rucio team"])
case(C, "code-user-dot", "acct = user.get_account(); ok = user.is_active", keep=["user.get_account", "user.is_active"])
case(C, "code-assign", "user = args.user\nemail = user.email", keep=["args.user", "user.email"])
case(C, "prose-user-colon", "user: please check the logs", keep=["please"])
case(C, "yaml-null-owner", "owner: null\naccount: none\nassignee: unassigned\nauthor: anonymous",
     keep=["null", "none", "unassigned", "anonymous"])
case(C, "functional-mail", "Write to rucio-dev@example.org, dataops@example.org or notifications@example.com.",
     keep=["rucio-dev@example.org", "dataops@example.org", "notifications@example.com"])
case(C, "functional-mail-control", "Write to cms-comp-ops@example.org or noreply@example.com.",
     keep=["cms-comp-ops@example.org", "noreply@example.com"])
case(C, "host-dn", "host cert /DC=ch/DC=cern/OU=computers/CN=node0001.example.org expires", keep=["node0001.example.org"])
case(C, "robot-dn", "/DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=cmsrbt/CN=123456/CN=Robot: CMS Transfer Service",
     keep=["Robot: CMS Transfer Service"])
case(C, "number-like-phone", "offset +100 200 300 400 events", keep=["+100 200 300 400"])
case(C, "timestamp-offset", "at 2026-10-15T12:00:00+02:00", keep=["2026-10-15T12:00:00+02:00"])
case(C, "datasets", "/QCD_Pt-15to7000_TuneCP5_Flat_13TeV_pythia8/Run3Summer26-v1/GEN-SIM and "
     "/store/data/Run2026A/ZeroBias/AOD/PromptReco-v1/000/380/000/00000/abc.root",
     keep=["/QCD_Pt-15to7000_TuneCP5_Flat_13TeV_pythia8/Run3Summer26-v1/GEN-SIM", "/store/data/Run2026A/ZeroBias/AOD"])
case(C, "user-dot-attr", "conf = user.proxy_path", keep=["user.proxy_path"])
case(C, "ssh-host-kept", "ssh dzemblik@login.example.org", keep=["login.example.org"], who="unlisted",
     note="login@host is masked as one e-mail: the host name is lost")
case(C, "kerberos-realm-kept", "kinit dzemblik@EXAMPLE.ORG", keep=["EXAMPLE.ORG"], who="unlisted")


# ------------------------------------------------------------------------------------------ evaluation
def evaluate(c, M=None):
    M = M or new_masker()
    t0 = time.time()
    out = getattr(M, c["fn"])(c["text"])
    dt = time.time() - t0
    vl = views(out)
    hard = [s for s in c["secrets"] if found(s, vl)]
    soft = [s for s in c["soft"] if found(s, vl)]
    missing = [k for k in c["keep"] if k not in out]
    labels, detail = [], []
    if hard or soft:
        labels.append("LEAK")
        detail.append(("leaked " + ", ".join(hard + soft)) + ("" if hard else " (partial: first name only)"))
    if missing:
        labels.append("OVERMASK")
        detail.append("changed " + ", ".join(missing))
    if c["fn"] == "mask_args" and is_json(c["text"]) and not is_json(out):
        labels.append("BREAK")
        detail.append("arguments no longer valid JSON")
    if c["fn"] == "mask_text" and is_json(c["text"]) and not is_json(out):
        labels.append("BREAK")
        detail.append("JSON no longer valid")
    if dt > 2:
        detail.append("slow %.1fs" % dt)
    if c["info"]:
        labels = ["INFO"]
        detail = ["output " + ("changed" if out != c["text"] else "unchanged")]
    return (labels or ["PASS"]), "; ".join(detail), out, dt


# ---- 7. round trip (what the client gets; re-masking after un-masking) ------------------------------------
def first_ph(m, kind):
    rx = {"person": r"Person-[0-9A-F]{8}", "user": r"\buser_[0-9a-f]{8}\b(?!@)", "email": r"user_[0-9a-f]{8}@example\.invalid",
          "dn": r"/DC=ch/DC=cern/OU=Users/CN=dn_[0-9a-f]{8}"}[kind]
    x = re.search(rx, m)
    return x.group(0) if x else None


RT_WHO = {}


def roundtrip_cases():
    """Category 7. Returns list of (cid, labels, detail, input, output)."""
    res = []
    M = new_masker()
    P = first_ph(M.mask_text("Alice Examplova approved"), "person")
    U = first_ph(M.mask_text(jd({"account": "aexamplo"})), "user")
    E = first_ph(M.mask_text("mail alice.examplova@example.org"), "email")
    D = first_ph(M.mask_text("dn " + DN_D), "dn")
    h = lambda p: p.split("-")[-1].split("_")[-1].split("@")[0]  # noqa: E731
    REAL_P, REAL_U, REAL_E = "Alice Examplova", "aexamplo", "alice.examplova@example.org"
    variants = [
        ("exact", f"{P} approved the rule of {U}", [REAL_P, REAL_U]),
        ("lower-person", f"{P.lower()} approved", [REAL_P]),
        ("upper-user", f"rules of {U.upper()}", [REAL_U]),
        ("punctuation", f"({P}), **{U}**, `{U}`. {P}!", [REAL_P, REAL_U]),
        ("possessive", f"{P}'s rule", [REAL_P]),
        ("plural-s", f"both {P}s", [REAL_P]),
        ("nb-hyphen-U+2011", f"Person\u2011{h(P)} approved", [REAL_P]),
        ("en-dash", f"Person\u2013{h(P)} approved", [REAL_P]),
        ("space-for-hyphen", f"Person {h(P)} approved", [REAL_P]),
        ("underscore-for-hyphen", f"Person_{h(P)} approved", [REAL_P]),
        ("md-escaped-underscore", f"rules of user\\_{h(U)}", [REAL_U]),
        ("dropped-hex", "Person approved", [REAL_P]),
        ("truncated-hex", f"Person-{h(P)[:4]} approved", [REAL_P]),
        ("email-without-domain", f"write to user_{h(E)}", [REAL_E]),
        ("email-domain-changed", f"write to user_{h(E)}@example.org", [REAL_E]),
        ("dn-bare", f"dn_{h(D)} is the identity", [DN_D]),
        ("dn-cn-prefix", f"CN=dn_{h(D)}", [DN_D]),
        ("glued-suffix", f"{U}_rules.txt", [REAL_U]),
        ("in-url", f"https://gitlab.example.org/{U}", [REAL_U]),
        ("zero-width-inside", f"Person-{h(P)[:4]}\u200b{h(P)[4:]}", [REAL_P]),
    ]
    for cid, model_out, want in variants:
        client = M.unmask_text(model_out)
        ok = all(w in client for w in want) and not PLACEHOLDER_RE.search(client) and "Person" not in client \
            and "user_" not in client and "user\\_" not in client
        if cid == "dn-cn-prefix":
            ok = ok and "CN=/DC" not in client
        res.append(("client-" + cid, ["PASS"] if ok else ["BREAK"], "" if ok else "client gets: " + client[:120],
                    model_out, client))
    # JSON answer (judge style) with a value that contains quotes: valid JSON as a whole vs. in a code block
    w = new_masker()
    q = json.loads(w.mask_args(jd({"created_by": 'Pat "PJ" O\'Fictara'})))["created_by"]
    for cid, model_out in (("json-whole", jd({"owner": q, "ok": True})),
                           ("json-in-code-block", "Result:\n```json\n" + jd({"owner": q, "ok": True}) + "\n```")):
        client = w.unmask_text(model_out)
        body = client.split("```json\n")[-1].split("\n```")[0]
        ok = is_json(body) and json.loads(body).get("owner") == 'Pat "PJ" O\'Fictara'
        res.append(("client-" + cid, ["PASS"] if ok else ["BREAK"], "" if ok else "JSON invalid for the client: " + body[:80],
                    model_out, client))
    # args round trip
    a_in = jd({"account": U, "note": f"for {P}", "nested": jd({"user": U})})
    a_out = M.unmask_args(a_in)
    ok = is_json(a_out) and "aexamplo" in a_out and REAL_P in a_out and "user_" not in a_out
    res.append(("client-args-nested", ["PASS"] if ok else ["BREAK"], "" if ok else a_out[:120], a_in, a_out))
    a_bad = '{"account": "%s", "note": "Pat' % U
    res.append(("client-args-invalid-json", ["PASS"] if "aexamplo" in M.unmask_args(a_bad) else ["BREAK"], "", a_bad,
                M.unmask_args(a_bad)))

    # one person, several surface forms: does the model see ONE pseudonym? (label SPLIT if not)
    for cid, forms in (("examplova-forms", ["Alice Examplova", "Examplova, Alice", "A. Examplova", "Examplova",
                                             "EXAMPLOVA"]),
                       ("fictivus-forms", ["Bob Q. Fictivus", "Bob Fictivus", "B. Fictivus", "Fictivus"]),
                       ("vlinterbeek-forms", ["Jan van der Vlinterbeek", "Vlinterbeek, Jan van der", "J. van der Vlinterbeek"])):
        m = new_masker()
        phs = []
        for f in forms:
            out = m.mask_text(f + " approved the rule")
            phs.append(",".join(re.findall(r"Person-[0-9A-F]{8}", out)) or "-")
        ok = len(set(phs)) == 1
        res.append(("consistency-" + cid, ["PASS"] if ok else ["SPLIT"],
                    "" if ok else "placeholders: " + " | ".join("%s -> %s" % (f, p) for f, p in zip(forms, phs)),
                    " / ".join(forms), " / ".join(phs)))

    # re-masking after un-masking: the client's next request (or the judge prompt) carries the REAL value in a
    # new string (no relay seed applies). Does the masker catch it again?
    def remask(cid, src, kind, model_tpl, secret, fresh=False, soft=False, who="listed"):
        RT_WHO["remask-" + cid] = who
        m = new_masker()
        ms = m.mask_text(src)
        ph = first_ph(ms, kind)
        if ph is None:
            res.append(("remask-" + cid, ["PASS"], "source value was not masked at all (see other categories)", src, ms))
            return
        u = m.unmask_text(model_tpl.format(ph))
        judge = "Grade the candidate answer.\nCandidate answer: " + u + "\nReference: see ticket."
        m2 = new_masker() if fresh else m
        out = m2.mask_text(judge)
        lk = found(secret, views(out))
        lab = ["LEAK"] if lk else ["PASS"]
        det = ("re-sent in clear: " + secret + (" (partial)" if soft else "")) if lk else ""
        res.append(("remask-" + cid, lab, det, judge, out))
    remask("greeting-name", "Hi Bobby,\nthe transfer is stuck.", "person", "{} reported a stuck transfer.", "Bobby", soft=True,
           who="unlisted")
    remask("3-letter-user-field", jd({"account": "abc", "rse": "T2_CH_CERN"}), "user", "The rule belongs to {}.", "abc")
    remask("stopword-user-path", "see /afs/cern.ch/user/l/lantern/public", "user", "Files of {} are on AFS.", "lantern")
    remask("unlisted-user-afs-path", "see /afs/cern.ch/user/d/dzemblik/x", "user", "{} owns the directory.", "dzemblik", who="unlisted")
    remask("unlisted-user-scope", "rucio list-dids user.dzemblik:*", "user", "{} owns the scope.", "dzemblik", who="unlisted")
    remask("unlisted-user-field-same-process", jd({"account": "dzemblik"}), "user", "{} has 3 stuck rules.", "dzemblik",
           who="unlisted")
    remask("unlisted-user-field-after-restart", jd({"account": "dzemblik"}), "user", "{} has 3 stuck rules.", "dzemblik",
           fresh=True, who="unlisted")
    remask("unlisted-person-field-same-process", jd({"created_by": "Dora Zemblik"}), "person", "{} created the rule.", "Zemblik",
           who="unlisted")
    remask("unlisted-person-field-after-restart", jd({"created_by": "Dora Zemblik"}), "person", "{} created the rule.",
           "Zemblik", fresh=True, who="unlisted")
    remask("listed-possessive", "Alice Examplova approved", "person", "{}'s approval is recorded.", "Examplova")
    remask("listed-hyphenated-possessive", "Zoë Nakamura-Ruiz approved", "person", "{}'s approval is recorded.", "Nakamura")
    remask("listed-control", "Examplova, Alice approved", "person", "{} approved.", "Examplova")
    remask("dn-control", "dn " + DN_D, "dn", "The identity is {}.", "Zemblik", who="unlisted")
    remask("email-control", "mail dora.zemblik@example.org", "email", "Write to {}.", "dora.zemblik",
           who="unlisted")
    return res


# ---- 6b. tool-call arguments re-sent without a relay seed (relay restart / eviction / different serialisation) ---
def resend_args_cases():
    """The model writes placeholders into arguments; the client executes the un-masked arguments and re-sends them in
    the next request. Is the real value masked again by mask_args alone?"""
    res = []

    def one(cid, src, model_tpl, kind, secret, who="listed", fresh=False):
        m = new_masker()
        ms = m.mask_args(src) if src.startswith("{") else m.mask_text(src)
        ph = first_ph(ms, kind)
        model_args = model_tpl.replace("{PH}", ph)
        client_args = m.unmask_args(model_args)
        resent = (new_masker() if fresh else m).mask_args(client_args)
        lk = found(secret, views(resent))
        RT_WHO["resend-" + cid] = who
        res.append(("resend-" + cid, ["LEAK"] if lk else ["PASS"], ("re-sent in clear: " + secret) if lk else "",
                    client_args, resent))
    one("query-3-letter-user", jd({"account": "abc"}), jd({"query": "rules of {PH}"}), "user", "abc")
    one("query-possessive", "Alice Examplova approved", jd({"query": "{PH}'s rules"}), "person", "Examplova")
    one("stopword-user-nonfield", "see /afs/cern.ch/user/l/lantern/x", jd({"path_owner": "{PH}"}), "user", "lantern")
    one("lfn-unlisted", "see /afs/cern.ch/user/d/dzemblik/x", jd({"lfn": "/store/user/{PH}/x.root"}), "user", "dzemblik",
        who="unlisted")
    one("account-field-control", jd({"account": "abc"}), jd({"account": "{PH}"}), "user", "abc")
    one("query-listed-control", jd({"account": "aexamplo"}), jd({"query": "rules of {PH}"}), "user", "aexamplo")
    return res


# ---- learning side effects (shared Masker, as in the long-lived relay) ------------------------------------
def learning_cases():
    res = []
    m = new_masker()
    m.mask_text(jd({"author": "GitHub Actions", "message": "Bump version"}))
    out = m.mask_text("We run the tests with GitHub Actions; github actions are free.")
    ok = "GitHub Actions" in out and "github actions" in out
    res.append(("learned-bot-name-masks-everywhere", ["PASS"] if ok else ["OVERMASK"],
                "" if ok else "after one {'author': 'GitHub Actions'} every later 'github actions' is masked", "", out))
    m = new_masker()
    m.mask_text("owner: unassigned")
    out = m.mask_text("see /home/unassigned/x and @unassigned")
    ok = "unassigned" in out
    res.append(("learned-junk-value", ["PASS"] if ok else ["OVERMASK"], "" if ok else "learned 'unassigned' as a login", "", out))
    m = new_masker()
    first = m.mask_text("The stuck rule has account=dzemblik. Ask dzemblik first.")
    out = m.mask_text("dzemblik has rules")
    lk = "dzemblik" in first + out
    res.append(("learned-with-trailing-dot", ["LEAK"] if lk else ["PASS"],
                "learned 'dzemblik.' (with the sentence dot); 'dzemblik' elsewhere not masked" if lk else "",
                "The stuck rule has account=dzemblik. Ask dzemblik first. | dzemblik has rules", first + " | " + out))
    # persisted learning (WS_MASKER_LEARN=1): a copy of the synthetic lists with a writable learned.jsonl
    ldir = os.path.join(TMP, "synth_lists_learn")
    shutil.rmtree(ldir, ignore_errors=True)
    shutil.copytree(LISTS, ldir)
    m = Masker(lists_dir=ldir, stop_file=STOP, learn=True)
    m.mask_text(jd({"account": "dzemblik", "created_by": "Dora Zemblik"}))
    m.mask_text("see /afs/cern.ch/user/b/byarrowf/x and Hi Bobby,")
    m2 = Masker(lists_dir=ldir, stop_file=STOP, learn=True)    # "restart"
    out = m2.mask_text("dzemblik and Dora Zemblik; byarrowf; Bobby")
    lk = [x for x in ("dzemblik", "Zemblik", "byarrowf", "Bobby") if x in out]
    exp_leak = [x for x in lk if x in ("byarrowf", "Bobby")]
    res.append(("persisted-learning-after-restart", ["LEAK"] if lk else ["PASS"],
                ("still in clear after restart: " + ", ".join(lk) + " (field values were persisted, path/greeting values"
                 " are never learned)") if lk else "", "learn=True, restart", out))
    shutil.rmtree(ldir, ignore_errors=True)
    return res


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", action="store_true", help="print input/output of non-PASS cases")
    ap.add_argument("--only", default="", help="category prefix, e.g. C3")
    ap.add_argument("--json", default="", help="write results to this JSON file")
    args = ap.parse_args()
    build_lists()
    rows = []
    for c in CASES:
        if args.only and not c["cat"].startswith(args.only):
            continue
        labels, det, out, dt = evaluate(c)
        rows.append(dict(cat=c["cat"], id=c["id"], labels=labels, detail=det, who=c["who"], note=c["note"],
                         input=c["text"] if len(c["text"]) < 600 else c["text"][:300] + " ...",
                         output=out if len(out) < 600 else out[:300] + " ..."))
    if not args.only or args.only.startswith("C6"):
        for cid, labels, det, inp, out in resend_args_cases():
            rows.append(dict(cat="C6-args", id=cid, labels=labels, detail=det, who=RT_WHO.get(cid, "listed"),
                             note="mask_args after unmask_args, no seed", input=inp, output=out))
    if not args.only or args.only.startswith("C7"):
        for cid, labels, det, inp, out in roundtrip_cases():
            rows.append(dict(cat="C7-roundtrip", id=cid, labels=labels, detail=det, who=RT_WHO.get(cid, "listed"),
                             note="", input=inp, output=out))
    if not args.only or args.only.startswith("C9"):
        for cid, labels, det, inp, out in learning_cases():
            rows.append(dict(cat="C9-learning", id=cid, labels=labels, detail=det, who="-", note="shared Masker",
                             input=inp, output=out))
    summ = collections.OrderedDict()
    for r in rows:
        s = summ.setdefault(r["cat"], collections.Counter())
        s["tried"] += 0 if "INFO" in r["labels"] else 1
        for lab in r["labels"]:
            s[lab] += 1
        if "LEAK" in r["labels"] and "partial" in r["detail"]:
            s["LEAK_partial"] += 1
        if "LEAK" in r["labels"]:
            s["LEAK_" + r["who"]] += 1
        print("%-8s %-14s %-38s %-8s %s" % ("/".join(r["labels"]), r["cat"], r["id"], r["who"], r["detail"]))
        if args.v and r["labels"] != ["PASS"]:
            print("         in : " + repr(r["input"])[:400])
            print("         out: " + repr(r["output"])[:400])
    print("\nSUMMARY (variants: LEAK / OVERMASK / BREAK / tried; INFO not counted)")
    tot = collections.Counter()
    for cat, s in summ.items():
        tot.update(s)
        print("  %-14s LEAK %3d (listed %d, unlisted %d, partial %d)  OVERMASK %3d  BREAK %3d  SPLIT %d  PASS %3d  / %3d"
              "  INFO %d" % (cat, s["LEAK"], s["LEAK_listed"], s["LEAK_unlisted"], s["LEAK_partial"], s["OVERMASK"],
                             s["BREAK"], s["SPLIT"], s["PASS"], s["tried"], s["INFO"]))
    print("  %-14s LEAK %3d  OVERMASK %3d  BREAK %3d  PASS %3d  / %3d" % ("TOTAL", tot["LEAK"], tot["OVERMASK"],
                                                                       tot["BREAK"], tot["PASS"], tot["tried"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
