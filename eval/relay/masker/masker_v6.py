"""Pseudonymizing masker v6: context only. No name lists, no learning across contexts.

Same interface and placeholders as masker.py (v5.1): mask_text / unmask_text / mask_args / unmask_args, keyed HMAC
placeholders Person-1A2B3C4D, user_1a2b3c4d, user_1a2b3c4d@example.invalid, /DC=ch/DC=cern/OU=Users/CN=dn_1a2b3c4d,
phone_1a2b3c4d, and the same robust un-masking. What changes is how a value is FOUND:

1. Position rules (the structural rules of v5.1): person-keyed fields in JSON / key-value / XML / CLI / env, e-mail
   addresses, DNs, /store/user/<x>, /eos/home-x/<x>, ~x, @x mentions, JIRA [~x], Author:/From:/Signed-off-by: lines,
   greetings and sign-offs, "requested by X", user.<login> scopes, CRAB task names (<date>_<time>:<login>_crab_...).
   Code is not a field: `f(account=account, egroup=egroup)` keeps its values.
2. Contextual NER on prose, locally: Presidio + spaCy (en_core_web_lg) and GLiNER (knowledgator/gliner-pii-base-v1.0,
   labels name / first name / last name / username). A span is masked when both models agree, or when GLiNER alone is
   confident and the span has the shape of a name; see _ner_accept. Code blocks are skipped.
3. Nothing is learned and no list of people is read: the lists folder is not opened (only the HMAC key file). A value
   found in one place is masked elsewhere only when that occurrence's own context says it is a person, with one
   deliberate exception: inside ONE mask call (one message, one tool reply, one arguments
   string) every other whole-word occurrence of a found name or login is masked too, and a surname or first name
   alone gets the full name's placeholder when the full name was found in that same call.
4. Speed: NER results are cached by text hash (LRU, in memory only), GLiNER sees at most WS_MASKER_NER_MAX_CHARS of
   prose per call (spaCy sees all of it, up to WS_MASKER_SPACY_MAX_CHARS), one lock per model.

Environment: WS_MASKER_KEY_FILE (else $WS_MASKER_LISTS/secret.key), WS_MASKER_STOP (common English words, public),
WS_MASKER_NER (1; 0 = position rules only), WS_MASKER_GLINER (model folder), WS_MASKER_SPACY (en_core_web_lg),
WS_MASKER_NER_THREADS (6, torch threads), WS_MASKER_NER_POOL (1; GLiNER copies used in parallel),
WS_MASKER_NER_MAX_CHARS (12000), WS_MASKER_NER_MAX_WORDS (1500), WS_MASKER_SPACY_MAX_CHARS (200000),
WS_MASKER_NER_CACHE (50000 entries). Thresholds: WS_MASKER_T_* (see below). No values are logged.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import threading
import unicodedata

try:                                    # loaded as masker.masker_v6 (the relay) or as a top-level module (tests)
    from . import masker as v5
except ImportError:                     # pragma: no cover
    import masker as v5                 # type: ignore

from_v5 = ("fold", "norm_key", "is_person_key", "PLACEHOLDER_RE", "GENERIC", "SERVICE_ACCOUNTS", "ORGS", "NONPERSON",
           "SVC_PREFIX", "GREET_STOP", "TEAM_WORDS", "USERNAME_SHAPE", "SITE_RE", "WORD_RE")
fold = v5.fold
PLACEHOLDER_RE = v5.PLACEHOLDER_RE
GENERIC, SERVICE_ACCOUNTS, ORGS, NONPERSON, SVC_PREFIX = v5.GENERIC, v5.SERVICE_ACCOUNTS, v5.ORGS, v5.NONPERSON, v5.SVC_PREFIX
GREET_STOP, USERNAME_SHAPE, SITE_RE = v5.GREET_STOP, v5.USERNAME_SHAPE, v5.SITE_RE

VERSION = "v6"
USER_DS_RE = re.compile(r"(?<![\w/])/[A-Za-z0-9_\-]+/([a-z][a-z0-9]{1,30})-[A-Za-z0-9_\-]+/USER\b")   # DBS USER datasets
REQ_NAME_RE = re.compile(r"(?<![\w\-])([a-z][a-z0-9]{2,15})_(?=[A-Za-z0-9\-]*[A-Za-z])[A-Za-z0-9_\-]+?_\d{6}_\d{6}_\d{1,5}(?![\w])")
PROSE2_RE = re.compile(r"\b(?:[Cc]reated|[Rr]equested|[Ss]ubmitted|[Rr]eported|[Aa]ssigned|[Aa]pproved|[Oo]wned|[Oo]pened)"
                       r"[ \t]+(?:by|to|for)[ \t]*:[ \t]*([a-z][a-z0-9_\-]{1,30})\b")
MENTION6_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\[,;]))@([A-Za-z0-9][A-Za-z0-9_\-]{0,38}[A-Za-z0-9])(?![\w\-@/.]\w|[\w\-@/])", re.M)
GREET_AND_RE = re.compile(r"\b(?:[Hh]i|[Hh]ello|[Dd]ear|[Hh]ey|[Tt]hanks)[ \t]+[A-Z][a-z]+[ \t]+and[ \t]+([A-Z][a-z'\-]{1,20})\b")
YAML_HEAD_RE = re.compile(r"(?m)^([ \t]*)([A-Za-z][\w \-]{1,30}):[ \t]*$")
YAML_ITEM_RE = re.compile(r"[ \t]*(?:-[ \t]+)?([a-z][a-z0-9_\-]{1,30}|[A-Z][a-z'\-]+(?:[ \t]+[A-Z][a-z'\-]+){1,3})[ \t]*$")
DASH_LINE_RE = re.compile(r"^[ \t]*-{3,}(?:[ \t]+-{3,})+[ \t]*$")
EXTRA_PERSON_KEYS = ("first_name", "last_name", "firstname", "lastname", "given_name", "family_name", "surname",
                     "created_by", "requestor", "requester", "submitted_by", "maintainers", "maintainer")
WEBCERN_RE = re.compile(r"(?<![\w.\-])([a-z][a-z0-9]{1,15})\.web\.cern\.ch\b")          # personal web pages
MERGE_RE = re.compile(r"Merge (?:pull request #\d+ from ([A-Za-z0-9][A-Za-z0-9\-]{0,38})/|branch '([a-z][a-z0-9]{1,15})-(?:master|main|patch))")
COMMITLINE_RE = re.compile(r"· \d{4}-\d{2}-\d{2} · ([^·\n\"]{2,60}?) · \"")              # search tool commit lines
COMMENT_RE = re.compile(r"(?m)(?:^|:\d+:)[ \t]*([^\W\d_][^\n:]{0,60}?) \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
                        r"(?:Z|[+-]\d{2}:?\d{2})?:")                                         # ticket comment author
ATTRIB6_RE = re.compile(r"(?im)^[ \t>*\-]*(?:Author|Committer|Signed-off-by|Co-authored-by|Reviewed-by|From)[ \t]*:[ \t]*"
                        r"([^<\n]{2,60}?)[ \t]*<")
ACTION_RE = re.compile(r"\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?: ([a-z][a-z0-9]{2,15}) (?:created|submitted|"
                       r"assigned|approved|rejected|closed|reopened|resolved|updated|requested|aborted|announced|moved|"
                       r"changed|added|removed)\b")
USERS_PATH_RE = re.compile(r"(?<![\w])/(?:cms/)?users/([a-z][a-z0-9_\-]{1,30})(?=/|\b)")
GITHUB_RE = re.compile(r"\b(gist\.)?(?:github\.com|gitlab\.cern\.ch)/([A-Za-z0-9][A-Za-z0-9\-]{1,38})(?=[/\s\"')\]>]|$)")
LIST_VALUE_RE = re.compile(r"[a-z][a-z0-9_\-]{1,30}(?:[ \t]*[,;][ \t]*[a-z][a-z0-9_\-]{1,30})+")
PERSON_KEY_RE = re.compile(r"(?:^|_)(?:author|committer|creator|owner|reporter|assignee|requester|requestor|submitter|"
                           r"approver|reviewer|maintainer)s?_(?:name|login|username|email|user)s?$")
TSV_KV_RE = re.compile(r"(?:^|(?<=[\t\n\"]))[ ]?([A-Za-z][\w ]{1,30})\t([^\t\n\\\"]{2,80}?)(?=\t|\n|\"|\\|$)")
HEADER_CELL_RE = re.compile(r"[A-Za-z][A-Za-z0-9 _\-/#.()]{0,40}")
CATN_RE = re.compile(r"^\s*\d+\t")          # cat -n / grep -n output: code, not a table
AGENT_NAMED_RE = re.compile(r"(?i)\b(?:agent|assistant|bot|chatbot|tool|system|service|model|program|project|package|"
                            r"library|framework|server|daemon|script|app|application)\s+(?:named|called)\s+$")
DET_BEFORE_RE = re.compile(r"(?i)\b(?:the|a|an|this|that|these|those|each|every|our|their|its|any|no|which|whose)\s+$")
LOGIN_CUE_RE = re.compile(r"(?i)\b(?:ask|ping|contact|cc|by|of|user|account|login|owner|thanks|thank you)[ \t]+$")
NAME_COL = {"name", "full name", "fullname", "display name", "displayname", "real name", "person"}
CRAB_TASK_RE = re.compile(r"\b\d{6}_\d{6}:([a-z][a-z0-9]{1,30})_crab_")
FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
_UP = "A-ZÀ-ÖØ-ÞŁŚŻŹĆŃŠŽČŘ"
_LO = "a-zà-öø-ÿłśżźćńğıšžčřé"
NAME_PART = re.compile(rf"^(?:(?:Mc|Mac|De|Di|Da|Le|La|Van|O['’])?[{_UP}][{_LO}'’]+(?:-[{_UP}]?[{_LO}'’]+)*|[A-Z]\.?|[A-Z]\.[{_UP}][{_LO}'’]+)$")
PARTICLE = {"van", "von", "der", "den", "de", "di", "da", "del", "della", "le", "la", "du", "dos", "das", "ter", "ten",
            "bin", "al", "el", "y", "zu"}
LOGIN_SHAPE = re.compile(r"^[a-z][a-z0-9]{2,15}$")
TITLE_RE = re.compile(r"^(?:Dr|Prof|Mr|Ms|Mrs|Mme|Herr|Frau)\.?\s+")
def _envf0(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


GL_LABELS = ["name", "first name", "last name", "username"]
GL_PERSON = {"name", "first name", "last name"}
# GLiNER score needed alone / together with spaCy, for capitalised names and for lower-case logins
T_ALONE = _envf0("WS_MASKER_T_ALONE", 0.55)
T_WITH_SPACY = _envf0("WS_MASKER_T_WITH_SPACY", 0.30)
T_LOGIN_ALONE = _envf0("WS_MASKER_T_LOGIN_ALONE", 0.80)
T_LOGIN_WITH_SPACY = _envf0("WS_MASKER_T_LOGIN_WITH_SPACY", 0.55)
T_LOGIN_CUE = _envf0("WS_MASKER_T_LOGIN_CUE", 0.50)
T_COMMON_ALONE = _envf0("WS_MASKER_T_COMMON_ALONE", 0.70)
T_CAP_USERNAME = _envf0("WS_MASKER_T_CAP_USERNAME", 0.75)
T_LOWER_NAME = _envf0("WS_MASKER_T_LOWER_NAME", 0.60)


def _env_f(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


CAND_RE = re.compile(r"(?:(?<![\w./\-@])|(?<=\b[A-Z]\.))[A-ZÀ-Þ][a-zà-ÿ'’]+(?:-[A-ZÀ-Þ]?[a-zà-ÿ'’]+)?(?![\w\-/@]|\.\w)")
CUE_LOGIN_RE = re.compile(r"(?i)\b(?:ask|ping|contact|cc|by|of|user|account|login|owner|thanks)[ \t]+[a-z][a-z0-9]{2,15}\b")


class _LRU:
    def __init__(self, n):
        self.n, self.d, self.lock = n, collections.OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.n:
                self.d.popitem(last=False)


class _NER:
    """Lazy Presidio/spaCy + GLiNER. Returns candidate spans (start, end, source, label, score) of one text."""

    def __init__(self):
        self.ok = None
        self.lock_load = threading.Lock()
        self.lock_sp = threading.Lock()
        self.lock_gl = threading.Lock()
        self.cache = _LRU(int(_env_f("WS_MASKER_NER_CACHE", 50000)))
        self.max_gl = int(_env_f("WS_MASKER_NER_MAX_CHARS", 12000))
        self.max_sp = int(_env_f("WS_MASKER_SPACY_MAX_CHARS", 200000))
        self.max_words = int(_env_f("WS_MASKER_NER_MAX_WORDS", 1500))
        self.prefilter = os.environ.get("WS_MASKER_GL_PREFILTER", "0") == "1"   # off: no speed gain once prose counts
        self.stop = set()                     # set by the masker (common English words)
        self.stats = collections.Counter()

    def load(self):
        with self.lock_load:
            if self.ok is not None:
                return self.ok
            try:
                import torch
                torch.set_num_threads(int(_env_f("WS_MASKER_NER_THREADS", 6)))
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider
                sp = os.environ.get("WS_MASKER_SPACY", "en_core_web_lg")
                prov = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                                            "models": [{"lang_code": "en", "model_name": sp}]})
                self.an = AnalyzerEngine(nlp_engine=prov.create_engine(), supported_languages=["en"])
                from gliner import GLiNER
                import queue
                self.gl_pool = queue.Queue()
                for _ in range(max(1, int(_env_f("WS_MASKER_NER_POOL", 1)))):   # copies run in parallel threads
                    g = GLiNER.from_pretrained(os.environ["WS_MASKER_GLINER"], local_files_only=True)
                    g.eval()
                    self.gl_pool.put(g)
                self.ok = True
            except Exception as e:        # noqa: BLE001  - the relay must still start; counted, never silent
                self.ok = False
                self.err = type(e).__name__
                raise
            return self.ok

    @staticmethod
    def _chunks(text, size=1400):
        out, pos, n = [], 0, len(text)
        while pos < n:
            end = min(n, pos + size)
            if end < n:
                cut = max(text.rfind("\n", pos + size // 2, end), text.rfind(". ", pos + size // 2, end))
                if cut <= pos:
                    cut = text.rfind(" ", pos + size // 2, end)
                end = cut + 1 if cut > pos else end
            out.append((pos, text[pos:end]))
            pos = end
        return out

    def _candidate(self, off, chunk, sp_person):
        """Is a chunk worth GLiNER? A spaCy PERSON in it, a capitalised word that is not a common English word,
        or a lower-case word after a login cue (ask / ping / cc / by / of / user / account ...)."""
        end = off + len(chunk)
        if any(a < end and off < b for a, b in sp_person):
            return True
        for m in CAND_RE.finditer(chunk):
            w = m.group(0)
            if w.lower() not in self.stop:
                return True
        if CUE_LOGIN_RE.search(chunk):
            return True
        words = re.findall(r"[A-Za-z]+", chunk)
        if words and sum(w.lower() in self.stop for w in words) >= 0.5 * len(words):     # prose: a rare lower-case word
            return any(LOGIN_SHAPE.match(w) and w not in self.stop and w not in GENERIC for w in words)
        return False

    def spans(self, text):
        k = hashlib.sha1(text.encode("utf-8", "surrogatepass")).digest()
        hit = self.cache.get(k)
        if hit is not None:
            self.stats["cache_hit"] += 1
            return hit
        self.load()
        res = []
        with self.lock_sp:
            art = self.an.nlp_engine.process_text(text[:self.max_sp], "en")
            for r in self.an.analyze(text[:self.max_sp], language="en", entities=["PERSON"], nlp_artifacts=art):
                res.append((r.start, r.end, "spacy", "person", float(r.score)))
            for e in art.entities:
                if e.label_ in ("ORG", "GPE", "LOC", "FAC", "PRODUCT", "NORP", "WORK_OF_ART"):
                    res.append((e.start_char, e.end_char, "spacy_ent", e.label_, 1.0))
        gl_text = text[:self.max_gl]
        chunks, words = [], 0
        sp_person = [(r[0], r[1]) for r in res if r[3] == "person"]
        for c in self._chunks(gl_text):
            if not c[1].strip():
                continue
            if self.prefilter and not self._candidate(c[0], c[1], sp_person):
                self.stats["gl_chunks_skipped"] += 1
                continue
            words += len(c[1].split())
            if words > self.max_words:
                gl_text = gl_text[:c[0]]
                break
            chunks.append(c)
        if chunks:
            g = self.gl_pool.get()
            try:
                outs = g.batch_predict_entities([c[1] for c in chunks], GL_LABELS, threshold=0.25)
            finally:
                self.gl_pool.put(g)
            for (off, _), ents in zip(chunks, outs):
                for e in ents:
                    res.append((off + e["start"], off + e["end"], "gliner", e["label"], float(e["score"])))
        self.stats["ner_calls"] += 1
        self.stats["ner_chars"] += len(text)
        out = (tuple(res), len(gl_text))
        self.cache.put(k, out)
        return out


_NER_SINGLETON = None
_NER_LOCK = threading.Lock()


def get_ner():
    global _NER_SINGLETON
    with _NER_LOCK:
        if _NER_SINGLETON is None:
            _NER_SINGLETON = _NER()
        return _NER_SINGLETON


def is_person_key6(k):
    n = v5.norm_key(k)
    return (v5.is_person_key(k) or n in EXTRA_PERSON_KEYS or n.replace(" ", "_") in EXTRA_PERSON_KEYS
            or bool(PERSON_KEY_RE.search(n)) or n.endswith(("_approvers", "_admins")) or n in ("approvers", "admins"))


NAME_KEYS = {"first_name", "last_name", "firstname", "lastname", "given_name", "family_name", "surname"}


class Masker(v5.Masker):
    """v6: v5.1's rules and placeholders without lists or learning, plus local contextual NER on prose."""

    def __init__(self, lists_dir: str | None = None, stop_file: str | None = None, learn=None, llm=None,
                 ner: bool | None = None, key_file: str | None = None):
        key_file = key_file or os.environ.get("WS_MASKER_KEY_FILE")
        if not key_file:
            d = lists_dir or os.environ.get("WS_MASKER_LISTS")
            if not d:
                raise RuntimeError("masker v6: set WS_MASKER_KEY_FILE (or WS_MASKER_LISTS holding secret.key)")
            key_file = os.path.join(d, "secret.key")
        with open(key_file) as f:                       # the only private file v6 reads
            self.key = bytes.fromhex(f.read().strip())
        stop_file = stop_file or os.environ.get("WS_MASKER_STOP", os.path.join(v5.HERE, "stop_en_top60k.txt"))
        self.stop = set()
        if os.path.exists(stop_file):
            with open(stop_file, encoding="utf-8") as f:
                self.stop = {w.strip().lower() for w in f if w.strip()}
        self.dir = None
        self.learn, self.llm = False, False
        self.not_names = set()
        self.lock = threading.RLock()
        self.rev, self.fwd = {}, {}
        self.names, self.pairs, self.single, self.users = {}, {}, {}, {}
        self.max_name = 2
        self.learned_users, self.emails = set(), set()
        self.load_stats = collections.Counter()
        self.esc_names, self.esc_re = {}, None
        self.use_ner = bool(int(os.environ.get("WS_MASKER_NER", "1"))) if ner is None else ner
        self.ner = get_ner() if self.use_ner else None
        if self.ner is not None and not self.ner.stop:
            self.ner.stop = self.stop
        if self.ner is not None and os.environ.get("WS_MASKER_NER_EAGER") == "1":
            self.ner.load()                 # the relay: load the models before it listens
        self.tl = threading.local()
        self.vstats = collections.Counter()

    # ----------------------------------------------------------------------------- no learning, no lists
    def _learn(self, kind, v, persist=True):
        return None

    def _persist(self, kind, v):
        return None

    # ----------------------------------------------------------------------------- per-call context
    def _ctx(self):
        return getattr(self.tl, "ctx", None)

    def _note(self, surface, kind, canon):
        ctx = self._ctx()
        if ctx is None or kind not in ("person", "username") or not surface:
            return
        surface = surface.strip()
        if len(surface) < 3 or PLACEHOLDER_RE.fullmatch(surface):
            return
        ctx.setdefault(surface, (kind, canon))

    def placeholder(self, kind, canon):
        return super().placeholder(kind, canon)

    def _apply(self, s, spans, counts):
        for a, b, kind, canon in spans:
            if b > a:
                self._note(s[a:b], kind, canon)
        cm = getattr(self.tl, "canon_map", None)
        if cm:
            spans = [(a, b, k, cm.get(c, c) if k == "person" else c) for a, b, k, c in spans]
        return super()._apply(s, spans, counts)

    @staticmethod
    def _canon_map(ctx):
        """Inside one call: 'H. Last', 'Last' and 'First Last' (subset of a longer name) -> the longest full name."""
        names = {c for k, c in ctx.values() if k == "person"}
        full = [c for c in names if len(c.split()) >= 2]
        out = {}
        for c2 in names:
            t2 = [t.strip(".,") for t in c2.split()]
            cands = []
            for c1 in full:
                if c1 == c2:
                    continue
                t1 = [t.strip(".,") for t in c1.split()]
                if len(c1) <= len(c2) or len(t1) < len(t2):
                    continue
                if t2[-1] != t1[-1] and not (len(t2) == 1 and t2[0] in t1):
                    continue
                if len(t2) >= 2 and not all(t in t1 or (len(t) == 1 and any(x[:1] == t for x in t1)) for t in t2[:-1]):
                    continue
                if len(t2) == 1 and len(t2[0]) < 3:
                    continue
                cands.append(c1)
            if cands:
                out[c2] = cands
        res = {c2: cs[0] for c2, cs in out.items() if len(set(cs)) == 1}
        for c2, cs in out.items():                 # 'Last' -> {'D. Last', 'Dora Last'} -> 'Dora Last'
            tgt = {res.get(c, c) for c in cs}
            if len(tgt) == 1:
                res[c2] = tgt.pop()
        return {k: v for k, v in res.items() if k != v}

    def _ctx_spans(self, s):
        """Other whole-word occurrences, in this same call, of names / logins found by a rule or NER."""
        ctx = self._ctx()
        if not ctx:
            return []
        spans = []
        full = {}                                       # name part -> full name canonical (persons, this call)
        for surf, (kind, canon) in ctx.items():
            if kind == "person" and " " in canon:
                for part in canon.split():
                    p = part.strip(".,")
                    if len(p) >= 3 and NAME_PART.match(p) and fold(p) not in GREET_STOP:
                        full.setdefault(p, canon)
        items = [(surf, kind, canon) for surf, (kind, canon) in ctx.items()
                 if not (kind == "username" and surf.lower() in self.stop)]   # an English-word login: only where found
        items += [(p, "person", c) for p, c in full.items() if p not in ctx]
        for surf, kind, canon in items:
            if surf not in s:
                continue
            if kind == "username" and len(surf) >= 4 and not surf.isdigit():
                rx = re.compile(r"(?<![A-Za-z0-9])" + re.escape(surf) + r"(?![A-Za-z0-9])", re.I if surf.islower() else 0)
            elif kind == "username":
                rx = re.compile(r"(?<![\w\-/.@])" + re.escape(surf) + r"(?![\w\-@]|\.\w)", re.I if surf.islower() else 0)
            else:
                rx = re.compile(r"(?<![\w\-])" + re.escape(surf) + r"(?:(?='s\b)|(?![\w\-]))")
            for m in rx.finditer(s):
                spans.append((m.start(), m.end(), kind, canon))
        return spans

    def _with_ctx(self, fn, s, counts):
        """Run fn twice when needed: pass 1 finds values, pass 2 also masks their other occurrences (same call)."""
        if getattr(self.tl, "ctx", None) is not None:   # nested (JSON inside JSON): the outer call owns the context
            return fn(s, counts)
        self.tl.ctx = {}
        self.tl.sites = {fold(p) for m in SITE_RE.finditer(s) for p in m.group(0).split("_")[2:] if len(p) >= 3}
        try:
            c1 = collections.Counter()
            out = fn(s, c1)
            ctx = self.tl.ctx
            cm = self._canon_map(ctx) if ctx else {}
            if ctx and (any(surf in out for surf in ctx) or self._parts_left(ctx, out) or cm):
                self.tl.ctx2 = True
                self.tl.canon_map = cm
                out = fn(s, counts)
                self.vstats["ctx_second_pass"] += 1
            elif counts is not None:
                counts.update(c1)
            return out
        finally:
            self.tl.ctx = None
            self.tl.ctx2 = False
            self.tl.sites = set()
            self.tl.canon_map = None

    @staticmethod
    def _parts_left(ctx, out):
        for surf, (kind, canon) in ctx.items():
            if kind == "person" and " " in canon:
                for part in canon.split():
                    if len(part) >= 3 and part in out:
                        return True
        return False

    KV_RE = re.compile(v5.Masker.KV_RE.pattern.replace(r"(?=[\s,;)\]}<]|$)", r"(?=[\s,;)\]}<&#]|$)"))

    # ----------------------------------------------------------------------------- spans
    def _spans(self, s):
        spans = super()._spans(s)
        for rx in (CRAB_TASK_RE, USER_DS_RE, PROSE2_RE):
            for m in rx.finditer(s):
                self._username_span(spans, m.start(1), m.end(1), m.group(1))
        for m in REQ_NAME_RE.finditer(s):       # ReqMgr request names start with the requestor's login
            u = m.group(1)
            if u not in self.stop and not SVC_PREFIX.match(u + "_"):
                self._username_span(spans, m.start(1), m.end(1), u)
        for m in v5.SCOPE_RE.finditer(s):       # user.<login> scopes: personal whatever the word (not code)
            u = m.group(1).lower()
            if u not in GENERIC and s[m.end():m.end() + 1] != "(":
                self._username_span(spans, m.start(1), m.end(1), u)
        for m in MENTION6_RE.finditer(s):       # @handle (not a decorator line, not @scope/pkg, not a team)
            h = m.group(1)
            ls = s.rfind("\n", 0, m.start()) + 1
            if s[ls:m.start()].strip() == "" and re.match(r"@[\w.]+(?:\(.*\))?[ \t]*$", s[m.start():].split("\n", 1)[0]):
                continue
            k = h.lower()
            if k in GENERIC or k in ORGS or k in SERVICE_ACCOUNTS or NONPERSON.search(k) or k in GREET_STOP \
                    or (k in self.stop and k.isalpha() and len(k) < 5) or k.startswith("cms") or k.isdigit():
                continue
            spans.append((m.start(1), m.end(1), "username", k))
        for m in WEBCERN_RE.finditer(s):
            u = m.group(1)
            if not (u in GENERIC or u in ORGS or u in SERVICE_ACCOUNTS or u.startswith("cms") or u in self.stop):
                self._username_span(spans, m.start(1), m.end(1), u)
        for m in MERGE_RE.finditer(s):
            g = 1 if m.group(1) else 2
            u = m.group(g)
            if not (u.lower() in ORGS or u.lower().startswith("cms") or u.lower() in GENERIC):
                self._username_span(spans, m.start(g), m.end(g), u)
        for rx in (COMMITLINE_RE, COMMENT_RE, ATTRIB6_RE):
            for m in rx.finditer(s):
                v = m.group(1).strip()
                if any(fold(t) in GENERIC or fold(t) in ORGS for t in v.split()) or NONPERSON.search(v):
                    continue
                if LOGIN_SHAPE.match(v) or USERNAME_SHAPE.fullmatch(v):
                    if v not in self.stop:
                        self._username_span(spans, m.start(1), m.start(1) + len(v), v)
                elif all(NAME_PART.match(t) or t.lower() in PARTICLE for t in v.split()) or \
                        re.fullmatch(r"[^\W\d_][^\W\d_'’.\-]*(?:[ \-][^\W\d_][^\W\d_'’.\-]*){1,4}", v):
                    a = m.start(1) + (len(m.group(1)) - len(m.group(1).lstrip()))
                    spans.append((a, a + len(v), "person", " ".join(v.split())))
        for m in ACTION_RE.finditer(s):
            u = m.group(1)
            if u not in self.stop and u not in GENERIC:
                self._username_span(spans, m.start(1), m.end(1), u)
        for m in USERS_PATH_RE.finditer(s):
            u = m.group(1)
            if u not in self.stop and u not in GENERIC:
                self._username_span(spans, m.start(1), m.end(1), u)
        for m in GITHUB_RE.finditer(s):
            u = m.group(2)
            k = u.lower()
            if k in ORGS or k in GENERIC or k.startswith("cms") or k in SERVICE_ACCOUNTS:
                continue
            if m.group(1) or (LOGIN_SHAPE.match(u) and k not in self.stop):
                self._username_span(spans, m.start(2), m.end(2), u)
        for m in GREET_AND_RE.finditer(s):
            if v5.fold(m.group(1)) not in GREET_STOP:
                spans.append((m.start(1), m.end(1), "person", m.group(1)))
        s_lines = s.replace("\\n", " \n").replace("\\t", " \t") if "\\n" in s or "\\t" in s else s   # same length
        spans += self._yaml_spans(s_lines) + self._table_spans(s_lines)
        for m in TSV_KV_RE.finditer(s_lines):    # "owner<TAB>Copper Kettle<TAB>..."
            if is_person_key6(m.group(1)):
                self._field_span(spans, m.group(1), m.group(2), m.start(2))
        if self.use_ner:
            spans += self._ner_spans(s)
        if getattr(self.tl, "ctx2", False):
            spans += self._ctx_spans(s)
        drop = set()
        for m in v5.GREET_RE.finditer(s):       # "using Hey Tool": a greeting only at a line or sentence start
            pre = s[:m.start()].rstrip(" \t")
            if pre and pre[-1] not in ".!?:>\n*-(\"'":
                drop.add(m.start(1))
        if drop:
            spans = [sp for sp in spans if not (sp[2] == "person" and sp[0] in drop)]
        sites = [(m.start(), m.end()) for m in SITE_RE.finditer(s)]
        if sites:
            spans = [sp for sp in spans if sp[2] not in ("username", "person")
                     or not any(a <= sp[0] and sp[1] <= b for a, b in sites)]
        return spans

    def _kv_spans(self, s):
        spans = []
        for m in self.KV_RE.finditer(s):
            if not v5.is_person_key(m.group(2)):
                continue
            quoted = m.group(4) is not None
            val = m.group(5) if quoted else m.group(6)
            if val is None:
                continue
            after = s[m.end():m.end() + 1]
            if not quoted:
                if after == "(" or ("." in val and "@" not in val):
                    continue                  # code: user.get_account(), args.user
                if val.lower() in self.stop and not val[:1].isupper():
                    continue                  # prose: "user: please ..."
                if v5.norm_key(val) == v5.norm_key(m.group(2)) or self._in_call(s, m.start()):
                    continue                  # code: f(account=account, egroup=egroup), sync(user=login)
                if m.group(3).strip() == "=" and re.match(r"[A-Za-z_]\w*\s*[,)]", s[m.start(6):]) and \
                        re.search(r"[(,]\s*$", s[max(0, m.start() - 40):m.start()]):
                    continue
            start = m.start(5) if quoted else m.start(6)
            if quoted and LIST_VALUE_RE.fullmatch(val.strip()):
                for im in re.finditer(r"[a-z][a-z0-9_\-]{1,30}", val):
                    self._field_span(spans, m.group(2), im.group(0), start + im.start())
                continue
            self._field_span(spans, m.group(2), val, start)
        return spans

    @staticmethod
    def _in_call(s, pos):
        """Is pos inside an unclosed '(' on its own line (keyword arguments of a call)?"""
        ls = s.rfind("\n", 0, pos) + 1
        depth = 0
        for ch in s[ls:pos]:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
        return depth > 0

    def _field_kind(self, key, v):
        v0 = v.strip()
        if v5.norm_key(key) in NAME_KEYS and re.fullmatch(r"[A-ZÀ-Þ][^\W\d_]+(?:[-' ][A-ZÀ-Þ]?[^\W\d_]+)*", v0):
            self._note(v0, "person", v0)
            return ("person", v0)
        fk = super()._field_kind(key, v)
        if fk and fk[0] == "username" and fk[1] == v5.norm_key(key):
            return None                       # {"account": "account"}
        if fk:
            self._note(v.strip().rstrip(".,;"), fk[0], fk[1])
        return fk

    def _list_item(self, key, v, counts):
        fk = self._field_kind(key, v)
        if not fk:
            return v
        if counts is not None:
            counts[fk[0]] += 1
        return self.placeholder(fk[0], fk[1])

    def _yaml_spans(self, s):
        """'maintainers:' / 'accounts:' followed by one value per line (YAML list or plain lines)."""
        spans = []
        if ":" not in s:
            return spans
        for m in YAML_HEAD_RE.finditer(s):
            if not is_person_key6(m.group(2).strip()):
                continue
            pos = m.end() + 1
            while pos < len(s):
                e = s.find("\n", pos)
                e = len(s) if e < 0 else e
                line = s[pos:e]
                im = YAML_ITEM_RE.fullmatch(line)
                if not im or not line.strip():
                    break
                self._field_span(spans, m.group(2), im.group(1), pos + im.start(1))
                pos = e + 1
        return spans

    def _table_spans(self, s):
        """Columns named like a person field in CSV / TSV / markdown / fixed-width (rucio CLI) tables."""
        spans = []
        if "\n" not in s:
            return spans
        lines = s.split("\n")
        offs, o = [], 0
        for ln in lines:
            offs.append(o)
            o += len(ln) + 1
        i = 0
        while i < len(lines) - 1:
            head = lines[i]
            cols = None
            for sep in ("|", "\t", ","):
                if head.count(sep) >= 1 and not CATN_RE.match(head):
                    cells = [c.strip() for c in (head.strip().strip("|").split(sep) if sep == "|" else head.split(sep))]
                    if sum(1 for c in cells if c) < 2 or not all(HEADER_CELL_RE.fullmatch(c) for c in cells if c):
                        continue
                    pk = [j for j, c in enumerate(cells) if c and (is_person_key6(c.replace(" ", "_")) or c.lower() in NAME_COL)]
                    if pk and len(cells) >= 2:
                        cols = (sep, len(cells), pk)
                        break
            if cols is None and i + 1 < len(lines) and DASH_LINE_RE.match(lines[i + 1]):
                dl = lines[i + 1]
                bounds = [(m.start(), m.end()) for m in re.finditer(r"-+", dl)]
                names = [head[a:b + 1].strip() for a, b in bounds]
                pk = [j for j, c in enumerate(names) if c and is_person_key6(c.replace(" ", "_"))]
                if pk:
                    k = i + 2
                    while k < len(lines) and lines[k].strip():
                        for j in pk:
                            a, b = bounds[j]
                            cell = lines[k][a:b + 2] if j + 1 < len(bounds) else lines[k][a:]
                            m = re.search(r"\S+(?:[ ][A-Z][a-z'\-]+){0,3}", cell)
                            if m:
                                self._field_span(spans, names[j], m.group(0), offs[k] + a + m.start())
                        k += 1
                    i = k
                    continue
            if cols is None:
                i += 1
                continue
            sep, n, pk = cols
            k = i + 1
            while k < len(lines) and lines[k].strip():
                ln = lines[k]
                if sep == "|" and re.fullmatch(r"[\s|:\-]+", ln):
                    k += 1
                    continue
                body = ln
                base = offs[k]
                if sep == "|":
                    lead = len(ln) - len(ln.lstrip())
                    body = ln.strip()
                    base += lead
                    if body.startswith("|"):
                        body, base = body[1:], base + 1
                    if body.endswith("|"):
                        body = body[:-1]
                parts = body.split(sep)
                if sep == "," and len(parts) > n:          # a quoted cell with a comma: "Last, First"
                    merged, buf = [], None
                    for ptxt in parts:
                        if buf is not None:
                            buf += "," + ptxt
                            if ptxt.rstrip().endswith('"'):
                                merged.append(buf)
                                buf = None
                        elif ptxt.lstrip().startswith('"') and not ptxt.rstrip().endswith('"'):
                            buf = ptxt
                        else:
                            merged.append(ptxt)
                    if buf is None:
                        parts = merged
                if len(parts) != n or CATN_RE.match(ln):
                    break
                pos = 0
                for j, cell in enumerate(parts):
                    if j in pk:
                        v = cell.strip().strip('"')
                        hname = None
                        if v and self._name_cell(v):
                            spans.append((base + pos + cell.find(v), base + pos + cell.find(v) + len(v), "person",
                                          " ".join(v.split())))
                        elif v:
                            self._field_span(spans, "account", v, base + pos + cell.find(v))
                    pos += len(cell) + 1
                k += 1
            i = k
        return spans

    @staticmethod
    def _name_cell(v):
        """'Last, First' / 'First Last' (2-4 name parts) in a name / person column."""
        parts = [p for p in re.split(r"[ ,]+", v) if p]
        return 2 <= len(parts) <= 4 and all(NAME_PART.match(p) or p.lower() in PARTICLE for p in parts) \
            and not any(fold(p) in GENERIC or fold(p) in ORGS for p in parts)

    def _walk_mask(self, o, counts, key=None, person_parent=False):
        """v5.1's JSON walk, with the v6 person keys (first_name, last_name, maintainers ...)."""
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                nk = self._mask_free(k, counts) if isinstance(k, str) else k
                pk = isinstance(k, str) and (is_person_key6(k) or (person_parent and v5.norm_key(k) in v5.NAME_CHILD_KEYS))
                out[nk] = self._walk_mask(v, counts, k if pk else None, bool(pk) and isinstance(v, (dict, list)))
            return out
        if isinstance(o, list):
            return [self._walk_mask(v, counts, key, person_parent) for v in o]
        if isinstance(o, str):
            if key is not None and LIST_VALUE_RE.fullmatch(o.strip()):
                return re.sub(r"[a-z][a-z0-9_\-]{1,30}", lambda m: self._list_item(str(key), m.group(0), counts), o)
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

    # ----------------------------------------------------------------------------- NER
    @staticmethod
    def _prose_regions(s):
        """(start, end) regions of s worth NER: outside ``` fences, and not lines that look like code or data."""
        regs = []
        pos = 0
        for m in FENCE_RE.finditer(s):
            if m.start() > pos:
                regs.append((pos, m.start()))
            pos = m.end()
        if pos < len(s):
            regs.append((pos, len(s)))
        return regs

    def _ner_text(self, s):
        """s with code fences blanked (positions kept), or None if there is nothing for NER."""
        if len(s) < 4 or not re.search(r"[^\W\d_]{2,}", s):
            return None
        if not re.search(r"[A-ZÀ-Þ][a-zà-ÿ]|\b[a-z][a-z0-9]{2,15}\b", s):
            return None
        if " " not in s.strip() and len(s) < 40:
            return None                       # a bare token (an id, a path): the position rules decide
        if re.search(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000\t\uff01-\uff5e]", s):
            s = "".join(" " if ch in "\u00a0\u202f\u205f\u3000\t" or "\u2000" <= ch <= "\u200a" else
                        (unicodedata.normalize("NFKC", ch) if "\uff01" <= ch <= "\uff5e" else ch) for ch in s)
        if re.search(r"\b[A-Z]{3,}[ \t]+[A-Z]{2,}", s):     # "ALICE EXAMPLOVA approved": NER sees "Alice Examplova"
            def tc(m):
                ln_a = s.rfind("\n", 0, m.start()) + 1
                ln_b = s.find("\n", m.end())
                line = s[ln_a:ln_b if ln_b >= 0 else len(s)]
                up = sum(ch.isupper() for ch in line)
                low = sum(ch.islower() for ch in line)
                if low < up or any(fold(w) in GENERIC or fold(w) in ORGS for w in m.group(0).split()):
                    return m.group(0)
                return re.sub(r"[A-Z]+", lambda w: w.group(0)[0] + w.group(0)[1:].lower(), m.group(0))
            s = re.sub(r"\b[A-Z]{3,}(?:[ \t]+[A-Z]{2,}){1,2}\b", tc, s)
        if "```" in s:
            regs = self._prose_regions(s)
            buf = [" "] * len(s)
            for a, b in regs:
                buf[a:b] = s[a:b]
            s = "".join(buf)
        return s

    def _ner_spans(self, s):
        t = self._ner_text(s)
        if t is None:
            return []
        try:
            cands, gl_cov = self.ner.spans(t)
        except Exception:                     # noqa: BLE001  - NER down: position rules only, counted
            self.vstats["ner_error"] += 1
            return []
        return self._ner_accept(t, cands, gl_cov)

    def _ner_accept(self, s, cands, gl_cov):
        sp = [c for c in cands if c[2] == "spacy"]
        gl = [c for c in cands if c[2] == "gliner"]
        sp_ents = [c for c in cands if c[2] == "spacy_ent"]
        out = []
        seen = set()

        def gl_score(a, b, labels):
            best = 0.0
            for ga, gb, _, lab, sc in gl:
                if lab in labels and ga < b and a < gb:
                    best = max(best, sc)
            return best

        # candidate spans: spaCy PERSON spans and GLiNER spans (merged: adjacent first + last name -> one span)
        items = []
        for a, b, _, _, sc in sp:
            items.append((a, b, "sp"))
        merged = sorted((c for c in gl if c[3] in GL_PERSON), key=lambda c: c[0])
        i = 0
        while i < len(merged):
            a, b = merged[i][0], merged[i][1]
            j = i + 1
            while j < len(merged) and re.fullmatch(r",?[ \t]+(?:[A-Z]\.?[ \t]+)?", s[b:merged[j][0]] or "x"):
                b = merged[j][1]
                j += 1
            items.append((a, b, "gl"))
            i = j
        for ga, gb, _, lab, sc in gl:
            if lab == "username":
                items.append((ga, gb, "glu"))
        for a, b, src in items:
            a, b = self._trim(s, a, b)
            if b <= a or (a, b) in seen:
                continue
            surf = s[a:b]
            covered = a < gl_cov
            if AGENT_NAMED_RE.search(s[max(0, a - 40):a]):
                continue                      # "an agent named X": a program, not a person
            if src != "glu" and self._spacy_place(sp_ents, a, b) and not any(x[0] < b and a < x[1] for x in sp) \
                    and gl_score(a, b, GL_PERSON) < 0.85:
                continue                      # spaCy: an organisation / place, no PERSON; GLiNER not sure
            if src in ("sp", "gl"):
                kind = self._person_shape(s, a, b)
                if kind == "person":
                    g = gl_score(a, b, GL_PERSON)
                    has_sp = any(x[0] < b and a < x[1] for x in sp)
                    multi = len(surf.split()) >= 2
                    ok = (g >= T_ALONE) or (has_sp and g >= T_WITH_SPACY) or (has_sp and not covered and multi)
                    if ok and not multi and DET_BEFORE_RE.search(s[max(0, a - 12):a]):
                        ok = False            # "the Vanderbilt removal": a name used as a modifier names a thing
                    sites = getattr(self.tl, "sites", None) or set()
                    if ok and sites and all(fold(p) in sites for p in surf.split()):
                        ok = False            # "Vanderbilt" next to T2_US_Vanderbilt in the same call: a place
                    if ok and not multi and fold(surf) in self.stop and not (has_sp or g >= T_COMMON_ALONE):
                        ok = False            # a single common word ("Will", "Grant", "Unified"): needs both models
                    if ok:
                        canon = " ".join(TITLE_RE.sub("", surf).split())
                        out.append((a, b, "person", canon))
                        seen.add((a, b))
                        self.vstats["ner_person"] += 1
                    continue
                if kind is None and src == "sp" and re.fullmatch(r"[a-z]{3,}(?: [a-z]{3,}){1,2}", surf) and \
                        not all(w in self.stop for w in surf.split()) and \
                        gl_score(a, b, GL_PERSON) >= T_LOWER_NAME and self._person_shape(s, a, a + surf.find(" ")) == "login":
                    out.append((a, b, "person", surf))       # "ping alice examplova": both models, lower case
                    seen.add((a, b))
                    self.vstats["ner_person_lower"] += 1
                    continue
                if kind == "login" and src == "sp":
                    g = gl_score(a, b, {"username"} | GL_PERSON)
                    if g >= T_LOGIN_WITH_SPACY and self._login_ok(s, a, b):
                        out.append((a, b, "username", surf.lower()))
                        seen.add((a, b))
                        self.vstats["ner_login"] += 1
                continue
            shape = self._person_shape(s, a, b)
            if shape == "person" and len(surf.split()) == 1 and fold(surf) not in self.stop:
                if gl_score(a, b, {"username"}) >= T_CAP_USERNAME:      # "Testerine's patch": GLiNER says username
                    out.append((a, b, "person", surf))
                    seen.add((a, b))
                    self.vstats["ner_person_capuser"] += 1
                continue
            # GLiNER "username" alone: a lower-case login shape in prose, high score, not a common word
            if shape == "login" and self._login_ok(s, a, b):
                g = gl_score(a, b, {"username"})
                has_sp = any(x[0] < b and a < x[1] for x in sp)
                cue = bool(LOGIN_CUE_RE.search(s[max(0, a - 14):a]))
                if g >= T_LOGIN_ALONE or (has_sp and g >= T_LOGIN_WITH_SPACY) or (cue and g >= T_LOGIN_CUE):
                    out.append((a, b, "username", surf.lower()))
                    seen.add((a, b))
                    self.vstats["ner_login"] += 1
        return [self._extend(s, sp_, gl_score) if sp_[2] == "person" else sp_ for sp_ in out]

    def _extend(self, s, span, gl_score):
        """A first name right before / a surname right after an accepted name joins it (same line, one space)."""
        a, b, kind, canon = span
        for _ in range(2):
            m = re.search(r"(?:^|(?<=[\s(\[\"',]))([A-ZÀ-Þ][^\W\d_'’\-]*(?:[-'’][^\W\d_]+)?)[ ]$", s[max(0, a - 40):a])
            if not m:
                break
            tok = m.group(1)
            ta = a - len(m.group(0))
            if not self._joinable(tok, gl_score(ta, ta + len(tok), GL_PERSON)):
                break
            a = ta
        m = re.search(r"(?:^|(?<=[\s(\[\"']))([A-ZÀ-Þ][^\W\d_'’\-]+|[A-ZÀ-Þ]{3,})(,?[ ])$", s[max(0, a - 40):a])
        if m and (m.group(2) == ", " or m.group(1).isupper()):     # "Examplova, Alice", "EXAMPLOVA Alice"
            ta = a - len(m.group(0))
            if gl_score(ta, ta + len(m.group(1)), GL_PERSON) >= 0.25 and fold(m.group(1)) not in GENERIC \
                    and fold(m.group(1)) not in GREET_STOP:
                a = ta
        for _ in range(2):
            m = re.match(r"[ ]([A-ZÀ-Þ][^\W\d_'’\-]*(?:[-'’][^\W\d_]+)?)(?=$|[\s,.;:)\]\"'])", s[b:b + 40])
            if not m:
                break
            tok = m.group(1)
            if not self._joinable(tok, gl_score(b + 1, b + 1 + len(tok), GL_PERSON)):
                break
            b = b + len(m.group(0))
        if (a, b) != span[:2]:
            self.vstats["ner_person_extended"] += 1
            return (a, b, kind, " ".join(TITLE_RE.sub("", s[a:b]).split()))
        return span

    def _joinable(self, tok, g):
        f = fold(tok)
        if not NAME_PART.match(tok) or len(tok) < 2 or f in GREET_STOP or f in GENERIC or f in ORGS or \
                f in SERVICE_ACCOUNTS or NONPERSON.search(tok):
            return False
        return g >= 0.2 or f not in self.stop

    @staticmethod
    def _spacy_place(ents, a, b):
        return any(ea < b and a < eb for ea, eb, _, lab, _ in ents)

    @staticmethod
    def _trim(s, a, b):
        while a < b and not s[a].isalnum():
            a += 1
        while b > a and not (s[b - 1].isalnum() or s[b - 1] == "."):
            b -= 1
        if s[a:b].endswith("'s") or s[a:b].endswith("’s"):
            b -= 2
        if b > a and s[b - 1] == "." and not re.search(r"(?:^|\s)[A-Z]\.$", s[a:b]):
            b -= 1
        return a, b

    def _person_shape(self, s, a, b):
        """'person' for a capitalised name (1-4 parts), 'login' for a lower-case login token, else None."""
        surf = s[a:b]
        pb = s[a - 1] if a > 0 else " "
        nb = s[b] if b < len(s) else " "
        initial = pb == "." and a >= 2 and s[a - 2].isupper() and (a == 2 or not s[a - 3].isalnum())
        if (pb.isalnum() or pb in "_/\\.-@:=$%#&<{[`") and not initial or nb.isalnum() or nb in "_/\\-@(`[{":
            return None
        if nb == "." and b + 1 < len(s) and s[b + 1].isalnum():
            return None                       # a.b identifiers, hosts, file names
        if nb == ":" and b + 1 < len(s) and s[b + 1] not in " \n\t":
            return None
        line_a = s.rfind("\n", 0, a) + 1
        line = s[line_a:s.find("\n", b) if s.find("\n", b) >= 0 else len(s)]
        if re.match(r"\s*(?:\$|>>>|#!|import |from \S+ import|def |class |[A-Za-z_][\w.]*\s*\()", line):
            return None                       # a shell / Python line
        if LOGIN_SHAPE.match(surf):
            return "login"
        parts = surf.split()
        if not (1 <= len(parts) <= 5) or len(surf) > 60:
            return None
        caps = 0
        for p in parts:
            if p.lower() in PARTICLE:
                continue
            if not NAME_PART.match(p):
                return None
            caps += 1
        if caps == 0:
            return None
        if all(len(p.rstrip(".")) <= 1 for p in parts):
            return None
        if any(fold(p.rstrip(".")) in GREET_STOP or fold(p) in GENERIC or fold(p) in ORGS or
               fold(p) in SERVICE_ACCOUNTS for p in parts if len(p) > 2):
            return None
        if NONPERSON.search(surf):
            return None
        return "person"

    def _login_ok(self, s, a, b):
        k = s[a:b].lower()
        if k in GENERIC or k in SERVICE_ACCOUNTS or k in ORGS or k in self.stop or SVC_PREFIX.match(k) \
                or NONPERSON.search(k) or k.isdigit():
            return False
        if re.search(r"\d", k) and not re.fullmatch(r"[a-z]{3,}\d{0,2}", k):
            return False                       # run3, el9, cmssw12: versions and releases, not logins
        return True

    # ----------------------------------------------------------------------------- interface
    def mask_text(self, s, counts=None):
        if not isinstance(s, str) or not s:
            return s
        return self._with_ctx(lambda x, c: self._mask_str(x, c), s, counts)

    def mask_args(self, s, counts=None):
        if not isinstance(s, str) or not s:
            return s
        return self._with_ctx(lambda x, c: v5.Masker.mask_args(self, x, c), s, counts)

    def stats(self):
        st = {"version": VERSION, "placeholders": len(self.rev), **{f"v6_{k}": v for k, v in self.vstats.items()}}
        if self.ner is not None:
            st.update({f"ner_{k}": v for k, v in self.ner.stats.items()})
            st["ner_loaded"] = self.ner.ok
        return st
