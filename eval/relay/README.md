# Pseudonymizing relay

The relay sits between an LLM agent (or a grader) and an OpenAI-compatible model
provider. In every request it replaces personal data (people's names, usernames,
e-mail addresses, certificate DNs, phone numbers) with placeholders before the
request leaves your machine, and it puts the real values back into the reply and
into the model's tool calls. The provider sees only placeholders. The agent, its
tools, the graders and the stored results see the real values.

It speaks the OpenAI Chat Completions and Responses APIs, streaming or not, and
its log holds counts only: never text, arguments, headers or keys.

## How it masks (masker v6, the default)

`masker/masker_v6.py` decides from context only. It reads no list of people and
learns nothing from one request for the next.

- **Position rules.** A value is personal because of where it stands: a person
  field in JSON, YAML, CSV / markdown / fixed-width tables, `key=value`, XML, CLI
  flags or environment variables (`account`, `created_by`, `owner`,
  `first_name` ...), URL query fields, e-mail addresses, certificate DNs, phone
  numbers after "tel" or "phone", home and storage paths (`/store/user/<login>`,
  `/eos/home-x/<login>`, `~<login>`), `user.<login>` scopes, `@mentions`,
  `Author:` / `From:` / `Signed-off-by:` lines, greetings and sign-offs,
  "requested by X", ticket comment authors, and some CMS-specific shapes (CRAB
  task names, DBS user datasets, request names, personal web pages). Code is not
  a field: `f(account=account)` stays as it is.
- **Local name finders on prose.** Presidio with spaCy `en_core_web_lg`, and
  GLiNER `knowledgator/gliner-pii-base-v1.0` (labels name, first name, last
  name, username), both running on your machine. A span is masked when both
  agree, or when GLiNER alone is confident and the span has the shape of a name.
  Context filters keep places and things: a name next to its CMS site name, "the
  X removal", "an agent named X", spaCy's organisations and places. Code blocks
  are skipped. Nothing leaves the machine for this step.
- **Inside one call.** A value found once is masked at every other whole-word
  occurrence in the same message, tool reply or arguments string, and a surname
  alone gets the full name's placeholder. Nothing carries over to the next call.
- **Consistent placeholders.** Each placeholder is a keyed hash
  (HMAC-SHA256) of the value: `Person-1A2B3C4D`, `user_1a2b3c4d`,
  `user_1a2b3c4d@example.invalid`, `/DC=ch/DC=cern/OU=Users/CN=dn_1a2b3c4d`,
  `phone_1a2b3c4d`. The same value gets the same placeholder in every request
  and every run with the same key, so the model can still tell people apart.
- **Restore.** Every placeholder in a reply becomes the real value again,
  including in tool-call arguments, so tools get real values and keep working.
  When a conversation is resent, the model's earlier output goes back exactly as
  the model wrote it (while the relay keeps running). For streamed Responses,
  the relay holds back each piece of text until it is complete, so a placeholder
  is never cut in half.
- **Places stay.** Nothing inside a CMS site or storage name (`T2_XX_Name`,
  `T1_XX_Name_Disk`) is masked.

## Set it up

Do this on the machine that runs the agent. Keep the key and the relay log
outside any git checkout.

1. **Install.** Python 3.10 or newer, `pip install -r requirements.txt`
   (aiohttp). For the name finders, install torch, transformers and spaCy, then
   the pinned packages and `en_core_web_lg` from
   [`masker/requirements_v6.txt`](masker/requirements_v6.txt). Download the
   GLiNER model `knowledgator/gliner-pii-base-v1.0` to a local folder.
2. **Create a secret key** and keep it for the whole evaluation (a new key gives
   everyone new placeholders):

   ```bash
   python3 -c 'import secrets; print(secrets.token_hex(32))' > <private>/secret.key
   chmod 600 <private>/secret.key
   ```
3. **Make the common-word file** (see [Common English words](#common-english-words)).
4. **Start the relay** on `127.0.0.1` and check `/healthz`:

   ```bash
   cd eval/relay
   RELAY_MASKER=masker.masker_v6:Masker \
   WS_MASKER_KEY_FILE=<private>/secret.key WS_MASKER_STOP=<path>/stop_en_top60k.txt \
   WS_MASKER_GLINER=<gliner model folder> WS_MASKER_NER_EAGER=1 \
   RELAY_INLINE_BYTES=0 RELAY_LOG=<private>/relay.jsonl \
   RELAY_UPSTREAM_OPENAI=https://api.openai.com/v1 \
   RELAY_UPSTREAM_OPENROUTER=https://openrouter.ai/api/v1 \
   python3 relay.py
   curl -s 127.0.0.1:8795/healthz      # {"ok": true}; /stats gives counts
   ```

   `WS_MASKER_NER_EAGER=1` loads the name finders before the relay listens, so
   it refuses to start when they are missing. Without the name finders
   (`WS_MASKER_NER=0`, or not installed) v6 masks with the position rules only.

| Setting | Default | Meaning |
|---|---|---|
| `RELAY_MASKER` | none: it refuses to start | `masker.masker_v6:Masker`. `fake_masker:FakeMasker` knows only made-up people and is for tests. |
| `RELAY_UPSTREAM_OPENAI`, `RELAY_UPSTREAM_OPENROUTER`, `RELAY_UPSTREAM_AIGW` | unset: that route answers 503 | The provider's `/v1` address behind `/openai/v1/...`, `/openrouter/v1/...` and `/aigw/v1/...` (any other OpenAI-compatible service, such as your organisation's AI gateway). Each route serves `/responses`, `/chat/completions` and `/models`. |
| `RELAY_HOST`, `RELAY_PORT` | `127.0.0.1`, `8795` | Where it listens. Keep it on localhost. |
| `RELAY_LOG` | `logs/relay.jsonl` here | The counts-only log. |
| `RELAY_INLINE_BYTES`, `RELAY_WORKERS` | `16384`, `8` | Bodies larger than this are masked in worker threads. Use `0` with v6, so masking never blocks the event loop. |
| `RELAY_UPSTREAM_TIMEOUT_S`, `RELAY_CONNECT_TIMEOUT_S`, `RELAY_KEEPALIVE_S` | `900`, `30`, `10` | Timeouts, and the keep-alive interval for streaming clients. |
| `RELAY_RETRIES`, `RELAY_RETRY_BACKOFF_S`, `RELAY_RETRY_AFTER_MAX_S` | `2`, `3,10`, `30` | Retries, only after a stream to the client has started (before that, the client retries itself). |
| `RELAY_CACHE_ENTRIES`, `RELAY_CACHE_MB`, `RELAY_MAX_BODY_MB`, `RELAY_MAX_CONNS` | `200000`, `512`, `256`, `512` | Mask cache, largest request, connections to providers. |
| `RELAY_CA_FILE`, `RELAY_TRUST_ENV` | certifi's bundle (else the system's), `0` | A CA file for the provider's TLS; `1` uses `HTTPS_PROXY`. |
| `RELAY_FORWARD_HEADERS` | none | More request headers to pass on (comma list). `Authorization` and OpenAI's headers always pass. |
| `RELAY_DEBUG` | `0` | `1` keeps aiohttp's error log, which can quote request text. Never with real data. |
| `WS_MASKER_KEY_FILE` | `$WS_MASKER_LISTS/secret.key` | The secret key, the only private file v6 reads. |
| `WS_MASKER_STOP` | `masker/stop_en_top60k.txt`, if there | Common English words. |
| `WS_MASKER_NER`, `WS_MASKER_NER_EAGER` | `1`, unset | Name finders on or off; load them at start. |
| `WS_MASKER_GLINER`, `WS_MASKER_SPACY` | none, `en_core_web_lg` | The GLiNER model folder; the spaCy model. |
| `WS_MASKER_NER_POOL`, `WS_MASKER_NER_THREADS` | `1`, `6` | GLiNER copies run in parallel; torch threads. |
| `WS_MASKER_NER_MAX_WORDS`, `WS_MASKER_NER_MAX_CHARS`, `WS_MASKER_SPACY_MAX_CHARS` | `1500`, `12000`, `200000` | How much prose of one call the name finders read. |
| `WS_MASKER_NER_CACHE`, `WS_MASKER_T_*` | `50000`, see `masker_v6.py` | Cached name-finder results; score thresholds. |

## Point a client at it

Set the client's base URL to the relay route and keep the API key in the client.
The relay passes `Authorization` on and never stores or logs it.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8795/openai/v1")      # or /openrouter/v1, /aigw/v1
```

LangChain: `ChatOpenAI(base_url="http://127.0.0.1:8795/openai/v1", ...)`.
Archi: set `base_url` of each provider in its configuration to the same
address. Point both the agent and the grader at the relay. A client in a Docker
container on the default bridge network cannot reach the host's `127.0.0.1`:
start the relay with `RELAY_HOST` set to the bridge address and check that the
host firewall lets the container reach the port.

Never let anyone else reach the relay: it turns placeholders back into real
values for whoever calls it. Any route of the agent that is not pointed at the
relay (a second model for summaries, a built-in provider) still goes out
directly, so check `/stats` after one question: masked counts above zero, no
errors.

## Leak audit

`audit/` counts what masking leaves on your own text. Use only a model hosted
inside your organisation for it: it reads the raw text.

1. Export the text your agent can read as JSON lines, `{"id": ..., "text": ...}`,
   and optionally a types file `{"<id>": "<type>"}` (ticket, doc, code ...).
2. Hold out a sample: `python3 -I audit/leak_audit.py sample --chunks chunks.jsonl --chunk-types types.json --out <private>/ids.txt`.
3. Count with your in-house model, before and after masking (counts only, per
   1,000 chunks):

   ```bash
   python3 -I audit/leak_audit.py model --chunks chunks.jsonl --chunk-types types.json \
       --ids <private>/ids.txt --endpoint <in-house chat-completions URL> --model <name> --key-file <file, mode 600>
   python3 -I audit/leak_audit.py ner --chunks chunks.jsonl --ids <private>/ids.txt     # spaCy; overcounts
   ```
4. Spot check: `python3 -I audit/spot_check.py make --chunks chunks.jsonl --ids <private>/ids.txt`
   writes about 40 short masked snippets for the person responsible for the
   data, who ticks what is left; `audit/spot_check.py count` counts the ticks.

The audit tools mask with the list-based masker v5.1 (`masker.masker`, see
[below](#list-based-masker-v51)) and need `WS_MASKER_LISTS`, a private folder
holding `secret.key`; name lists in it are optional. Their numbers describe
v5.1, not v6. The v6 figure in the paper was counted differently, with scripts
that are not in this folder: an in-house model labeled the people in the
original text (1,265 mentions in 800 corpus passages and tool replies), and 38
of them were still visible after v6 had masked the text.

## Limits

- **Pseudonymization, not anonymization.** The provider can link everything said
  about one placeholder, and the context (a role, a site, a date) may still
  point to a person. Anyone with the key can check a guessed value.
- **The name finders miss some names** in running text, especially single
  names that are common words, names split across table cells or JSON fields,
  look-alike characters (Cyrillic, full-width), rare encodings and names glued
  inside identifiers.
- **Context does not carry over.** A name found only from its context (a first
  name after "Hi", a login after `account=`) is not masked in a later call that
  quotes it without that context, for example a grader prompt quoting an answer.
- **Fields it does not read** go out unchanged: tool descriptions, JSON schemas,
  `user`, `metadata`, a message's `name`, images and files, and the items of a
  provider's own built-in tools. See [What is masked](#what-is-masked).
- **Do not restart it during a run.** The relay keeps in memory how to give the
  model its earlier text back. After a restart, resent history is masked by the
  rules alone, and values found only from context can go out in clear.
- **Only clients pointed at it** are covered.
- **Some rules are CMS-specific** (site names, CRAB, DBS and request names; the
  DN placeholder). Another deployment may need its own.
- **Cost.** The name finders take CPU time on every call. Results are cached by
  text, and `WS_MASKER_NER_POOL` runs several GLiNER copies in parallel.

## What is masked

Requests (only these fields; everything else is forwarded unchanged):

- Chat Completions: each message's `content` (text, or each part's `text` and
  `refusal`), `reasoning_content`, `reasoning`, `refusal`, the `text` and
  `summary` of OpenRouter's `reasoning_details`, and tool-call `arguments`.
- Responses: `instructions`, `input` (text, message parts), `function_call`
  arguments, tool outputs, the text of `reasoning` items, `custom_tool_call`
  input.

Replies: every string is un-masked, except opaque values (`encrypted_content`,
`signature`, ids). Chat calls go to the provider without streaming; a streaming
client gets the reply as a stream made by the relay.

## Common English words

The masker reads a list of common English words, one per line, from
`WS_MASKER_STOP`. A one-word name that is such a word ("Will", "Grant") is
masked only when spaCy agrees or GLiNER is very sure, and a login that is such a
word is masked only where it was found. Without the list the masker masks more. The file is not
included (wordfreq's data is CC BY-SA 4.0). To make the tested file
(sha256 `230d267a816be53ed9f4d3e46fd532bbb624e57ff5e56072ec4ca036f256e86c`):

```bash
pip install wordfreq==3.1.1
python3 -c "import wordfreq; print('\n'.join(wordfreq.top_n_list('en', 60000)))" > stop_en_top60k.txt
```

The tests use `masker/test_common_words.txt` instead: the 1,142 words of that
list that the tests contain, which gives the same results as the full list.

## Tests

The tests use made-up people, a stand-in provider on this machine and a dummy
key. They call no model.

```bash
cd eval/relay
python3 -m masker.test_masker_v6              # masker v6; name-finder tests run when WS_MASKER_GLINER is set
python3 masker/test_masker.py                 # masker v5.1, nothing to install
python3 tests/test_tools.py                   # list builders and audit tools, stand-in model; needs git
python3 tests/redteam/redteam_cases.py        # masker red team (v5.1; WS_REDTEAM_MASKER=v6 needs the name finders)
pip install -r tests/requirements.txt
python3 tests/run_all.py                      # relay unit and integration tests (about 2 minutes)
python3 tests/redteam/relay_cases.py          # relay red team
```

`LEAK` lines of the red teams are known gaps, not failures. The relay tests
need the pinned client versions in `tests/requirements.txt`; they start local
servers on free ports between 18800 and 19899 and write their logs to
`tests/_out/` (or `RELAY_TEST_OUT`).

## List-based masker v5.1

`masker/masker.py` (`RELAY_MASKER=masker.masker:Masker`) is the older masker
that v6 builds on. It masks every word on a list of people wherever it appears,
and learns new values from fields while it runs, so a word that names a person
in one place is masked everywhere. It needs `WS_MASKER_LISTS`, a private folder
with `secret.key` and the lists (`persons.jsonl`, `usernames.jsonl`,
`emails.jsonl`, one `{"v": ...}` per line; optional `persons_llm.jsonl`,
`usernames_llm.jsonl`, `not_names.txt`; `learned.jsonl` unless
`WS_MASKER_LEARN=0`). `lists/` builds them: `structured_lists.py` from exports
and git history, `llm_names.py` with an in-house model, `not_names.py` for
words that are never names. The audit tools use this masker.

## Files

| File | What it is |
|---|---|
| `relay.py` | The relay (aiohttp). |
| `masker/masker_v6.py` | Masker v6, context only (`masker.masker_v6:Masker`). |
| `masker/masker.py` | Masker v5.1, list-based; v6 builds on its rules. |
| `masker_interface.py` | The four methods a masker must have. |
| `audit/` | Leak audit and spot check. |
| `lists/` | List builders for v5.1; `llm_names.py` is also the audit's model client. |
| `fake_masker.py`, `mock_upstream.py` | A masker with made-up people and a stand-in provider, for the tests. |
| `masker/test_*.py`, `tests/` | Tests and red teams. |
