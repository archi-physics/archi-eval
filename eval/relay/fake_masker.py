"""FakeMasker: a synthetic masker for testing the relay. All people below are made up.

Placeholders use the real formats of the production masker:
  persons   Person-1A2B3C4D
  accounts  user_1a2b3c4d
  e-mails   user_1a2b3c4d@example.invalid
  DNs       /DC=ch/DC=cern/OU=Users/CN=user_1a2b3c4d
(one 8-hex id per person, derived from a salted sha256 of the person's key).

Rules (deliberately similar to what a real masker has to do):
* names and e-mails match case-insensitively, DNs and usernames case-sensitively, all on
  word boundaries; longest match wins (a DN beats the username and name inside it);
* JSON-escaped forms (e.g. "Zo\\u00eb" from json.dumps(..., ensure_ascii=True)) are matched too;
* usernames of 3 characters or fewer are NOT masked in free text (too ambiguous), only when a
  JSON string value is exactly that username (tool results, tool-call arguments);
* text that parses as JSON (an object or array) is (un)masked per JSON string token and only
  changed tokens are re-encoded, so the rest of the text keeps its exact formatting;
* mask_args / unmask_args do the same; if the arguments do not parse, they fall back to the text
  rules with JSON-escaping of inserted values.
Each replacement increments `counts[category]` (person, account, email, dn).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

_SALT = "ws-relay-fake-masker-v1"

# key, name, username, e-mail, DN serial
_PEOPLE_RAW = [
    ("P1", "Alice Examplova", "aexamplo", "alice.examplova@example.org", "700001"),
    ("P2", "Bob Fakeman", "bfakeman", "bob.fakeman@example.org", "700002"),
    ("P3", "Zoë Fictiva", "zfictiva", "zoe.fictiva@example.org", "700003"),
    ("P4", "Pia Axelsson-Fake", "pax", "pia.axelsson@example.org", "700004"),
    ("P5", "Carlos Fictorio", "cfictori", "carlos.fictorio@example.net", "700005"),
]
# service accounts (no person behind them)
_ACCOUNTS_RAW = [("S1", "cmsfakeprod")]

SHORT_USERNAME_MAX = 3


def _hex8(key: str) -> str:
    return hashlib.sha256((_SALT + ":" + key).encode()).hexdigest()[:8]


def _build_people() -> List[dict]:
    people = []
    for key, name, user, email, serial in _PEOPLE_RAW:
        h = _hex8(key)
        people.append({
            "key": key,
            "name": name,
            "username": user,
            "email": email,
            "dn": "/DC=ch/DC=cern/OU=Organic Units/OU=Users/CN=%s/CN=%s/CN=%s" % (user, serial, name),
            "ph_name": "Person-" + h.upper(),
            "ph_username": "user_" + h,
            "ph_email": "user_%s@example.invalid" % h,
            "ph_dn": "/DC=ch/DC=cern/OU=Users/CN=user_" + h,
        })
    for key, user in _ACCOUNTS_RAW:
        h = _hex8(key)
        people.append({"key": key, "username": user, "ph_username": "user_" + h})
    return people


PEOPLE: List[dict] = _build_people()
BY_KEY: Dict[str, dict] = {p["key"]: p for p in PEOPLE}

# (field, category, case_insensitive)
_FIELDS = [("dn", "dn", False), ("email", "email", True), ("name", "person", True), ("username", "account", False)]


def real_values() -> List[Tuple[str, str]]:
    """[(label, value)] of every synthetic real value (for leak scans in tests)."""
    out = []
    for p in PEOPLE:
        for field, _cat, _ci in _FIELDS:
            if field in p:
                out.append(("%s.%s" % (p["key"], field), p[field]))
    return out


def placeholders() -> List[Tuple[str, str]]:
    """[(label, placeholder)] of every placeholder."""
    out = []
    for p in PEOPLE:
        for field, _cat, _ci in _FIELDS:
            if "ph_" + field in p:
                out.append(("%s.ph_%s" % (p["key"], field), p["ph_" + field]))
    return out


def _json_escaped(v: str) -> str:
    return json.dumps(v)[1:-1]  # ensure_ascii=True form, without the quotes


_JSON_STR = re.compile(r'"(?:[^"\\]|\\.)*"', re.S)


def _map_json_strings(s: str, fn: Callable[[str], str]) -> str:
    """Apply fn to every JSON string token (keys and values) of the JSON text s.

    Only tokens whose decoded value changes are re-encoded; everything else is kept byte-for-byte.
    """
    out: List[str] = []
    last = 0
    for m in _JSON_STR.finditer(s):
        tok = m.group(0)
        try:
            val = json.loads(tok)
        except ValueError:
            continue
        new = fn(val)
        if new != val:
            out.append(s[last:m.start()])
            out.append(json.dumps(new, ensure_ascii=False))
            last = m.end()
    if not out:
        return s
    out.append(s[last:])
    return "".join(out)


def _looks_like_json(s: str) -> bool:
    t = s.lstrip()
    if not t or t[0] not in "{[":
        return False
    try:
        json.loads(s)
    except ValueError:
        return False
    return True


class FakeMasker:
    """Deterministic, thread-safe (stateless after __init__) synthetic masker."""

    def __init__(self) -> None:
        exact: Dict[str, Tuple[str, str]] = {}
        folded: Dict[str, Tuple[str, str]] = {}
        alts: List[Tuple[str, bool]] = []
        short: Dict[str, Tuple[str, str]] = {}
        unmask: Dict[str, Tuple[str, str, str]] = {}
        for p in PEOPLE:
            for field, cat, ci in _FIELDS:
                if field not in p:
                    continue
                real, ph = p[field], p["ph_" + field]
                unmask[ph] = (real, _json_escaped(real), cat)
                if field == "username" and len(real) <= SHORT_USERNAME_MAX:
                    short[real] = (ph, cat)  # only as an exact JSON string value
                    continue
                for variant in {real, _json_escaped(real)}:
                    if ci:
                        folded[variant.lower()] = (ph, cat)
                    else:
                        exact[variant] = (ph, cat)
                    alts.append((variant, ci))
        alts.sort(key=lambda a: -len(a[0]))
        body = "|".join(("(?i:%s)" % re.escape(v)) if ci else re.escape(v) for v, ci in alts)
        self._mask_re = re.compile(r"(?<!\w)(?:%s)(?!\w)" % body)
        self._exact, self._folded, self._short = exact, folded, short
        phs = sorted(unmask, key=lambda v: -len(v))
        self._unmask_re = re.compile(r"(?<!\w)(?:%s)(?!\w)" % "|".join(re.escape(v) for v in phs))
        self._unmask = unmask

    # ---- free-text rules -------------------------------------------------------------
    def _mask_free(self, s: str, counts: Optional[Counter]) -> str:
        def rep(m: "re.Match[str]") -> str:
            t = m.group(0)
            hit = self._exact.get(t) or self._folded.get(t.lower())
            if hit is None:  # cannot happen (every alternative is in a map); keep the text
                return t
            if counts is not None:
                counts[hit[1]] += 1
            return hit[0]
        return self._mask_re.sub(rep, s)

    def _unmask_free(self, s: str, counts: Optional[Counter], json_escape: bool = False) -> str:
        def rep(m: "re.Match[str]") -> str:
            real, esc, cat = self._unmask[m.group(0)]
            if counts is not None:
                counts[cat] += 1
            return esc if json_escape else real
        return self._unmask_re.sub(rep, s)

    def _mask_value(self, v: str, counts: Optional[Counter]) -> str:
        hit = self._short.get(v)
        if hit is not None:
            if counts is not None:
                counts[hit[1]] += 1
            return hit[0]
        return self._mask_free(v, counts)

    # ---- interface ---------------------------------------------------------------------
    def mask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        if _looks_like_json(s):
            return _map_json_strings(s, lambda v: self._mask_value(v, counts))
        return self._mask_free(s, counts)

    def unmask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        if _looks_like_json(s):
            return _map_json_strings(s, lambda v: self._unmask_free(v, counts))
        return self._unmask_free(s, counts)

    def mask_args(self, s: str, counts: Optional[Counter] = None) -> str:
        try:
            json.loads(s)
        except ValueError:
            return self._mask_free(s, counts)  # placeholders need no JSON escaping
        return _map_json_strings(s, lambda v: self._mask_value(v, counts))

    def unmask_args(self, s: str, counts: Optional[Counter] = None) -> str:
        try:
            json.loads(s)
        except ValueError:
            return self._unmask_free(s, counts, json_escape=True)
        return _map_json_strings(s, lambda v: self._unmask_free(v, counts))
