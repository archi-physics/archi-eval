# Evaluation harness

This folder is the evaluation harness behind the paper "Evaluating Operational AI Agents with Archi". An agent
answers real operational questions with a given set of tools (a setup). An LLM judge then checks, for each
question, which reference facts the answer states, omits or contradicts. The scores are fact recall, wrong-fact
rate and failure rates per setup, with 95% bootstrap confidence intervals.

Words used here:

- **Question set:** the questions and their reference facts (the code says "golden set"). A fact is an "atom".
- **Setup:** one way of answering, such as "vector search" or "no tools" (the code says "arm"; the paper's setups
  are "variants" of one config file).
- **Try:** one answer to one question (the code says "attempt").

## Install

Python 3.12. From this folder:

    python3.12 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt

The shell setups also need Linux with bubblewrap (`/usr/bin/bwrap`). A local Qwen3-Embedding-4B server
(`qwen3_embed.py`) also needs `torch` and `transformers`. Tests: `python -m pytest -q -p no:cacheprovider tests`
(no network, no model, no question set).

## The setups

`../../examples/compops/paper-rerun.toml` defines the paper's setups as variants. Each prompt in `prompts/` differs
from the others only in its paragraph on the knowledge-store tools.

| Variant | Setup | Tools |
|---|---|---|
| `paper-none` | none | no tools, the base prompt only |
| `paper-vector` | vector | vector search over the corpus (1,000-character chunks, top 5) and whole-document reads; live tools |
| `paper-grep` | grep | file search (grep) and whole-document reads; live tools |
| `paper-hybrid` | hybrid | vector search, grep and whole-document reads; live tools |
| `paper-vector-only` | vector-only | vector search, no document reads; live tools |
| `paper-grep-only` | grep-only | grep (matching lines only), no document reads; live tools |
| `paper-graph` | graph | a running knowledge-graph (OKG) MCP server: its six read tools and `run`; live tools |
| `paper-shell` | shell | a sandboxed bash over the corpus folder (read-only, no network); live tools |
| `paper-shell-nolive` | shell-nolive | the shell setup without live tools |
| `paper-live-only` | live-only | the live tools alone |

"Live tools" are read-only MCP servers queried at run time (in the paper, Rucio and DBS), listed in a live-tools
file (`examples/compops/live-tools-rucio-dbs.toml`). The harness's own agent loop (`answer.py`) answers every
setup. `backends.py` can also drive two outside agents (Pi over OpenRouter, Archi), which the paper did not use.

## Inputs

- **Question set:** a folder with `benchmark.json` and `labels.json` (`loader = "export_dir"`, `export_dir.py`).
  `benchmark.json` is a list of items `{id, question, answer, category, expected_atoms: [{id, text, required}]}`.
  `labels.json` maps each item id to `{tier, time_sensitive, atoms: [{id, answer_source, implicit}], ...}`. Every
  atom needs a boolean `required`. The set stays private: keep it outside any repository. Other loaders:
  `json_cases.py` (one JSON file per case, driven by a small config) and `golden.py` (the paper's CMS bundle, a
  zip: `CMS_BUNDLE_ROOT` names its question-set folder and `CMS_BUNDLE_ANSWER_KEYS` its sha256 digests).
- **Corpus:** a read-only folder of plain-text files, one document per file (or per record). `corpus_from_graph.py`
  exports a knowledge graph's text to such a folder, so the graph and the corpus hold the same text, and
  `parity_check.py` checks that the graph, the folder and the vector index match.
- **Vector index** (vector and hybrid setups): `build_index.py` chunks the corpus and embeds it. The paper used
  Qwen3-Embedding-4B served by `qwen3_embed.py` (`--model Qwen/Qwen3-Embedding-4B --dimensions 2560 --query-prefix
  qwen3`, see `build_index.py --help`); `corpus_index.py` also knows `sentence-transformers/all-MiniLM-L6-v2`.
- **Live tools:** a live-tools file whose URLs and token file come from the environment.
- **Keys:** each key is read from a mode-600 file named by an environment variable: `OPENAI_API_KEY_FILE` (the
  `openai-direct` route), `OPENROUTER_KEY_FILE` (OpenRouter), `COMPAT_KEY_FILE` or `--compat-key-file` (an
  OpenAI-compatible endpoint). Keys never go on a command line or into a record.

## Run a paper-style evaluation

1. Copy `examples/compops/` and edit it: the system prompts, the live-tools file, `[spend]` and `[judge]`. Private
   paths stay `${VARIABLES}` set in the environment (`CMS_PAPER_KEY_DIR` for the question set, `CMS_EVAL_HOME`
   for the spend ledger, `CMS_LIVE_*` for the live tools).
2. Answer. One run per variant and model. The config sets every locked flag; the command line gives only per-run
   flags:

       python run.py --config ../../examples/compops/paper-rerun.toml --variant paper-hybrid \
           --run-id hybrid-luna --code-rev none --private-dir PRIV --out results/hybrid-luna.json \
           --corpus CORPUS --corpus-index INDEX --embed-url http://127.0.0.1:8811/v1/embeddings \
           --embed-ledger embed-ledger.jsonl --embed-cap 0 --attempts 5

   `--answerer MODEL --answerer-effort EFFORT` replaces the variant's model for one run. The graph setup takes
   `--okg-url`, `--okg-token-file` and `--generation` instead of the corpus flags. The shell setups take
   `--corpus` and `--sandbox-bind DIR` (a read-only folder mounted in the sandbox, for example one holding a static
   ripgrep that `--sandbox-path` puts on the PATH). `--dry-run` checks everything and calls no model. A run
   resumes where it stopped; `launch.py` runs many run configs across hosts (`run-examples/`).
3. Grade. The paper's config answers only (`judge = "after"`), and `score.py` grades with the config's judge:

       python score.py --config ../../examples/compops/paper-rerun.toml --variant paper-hybrid \
           --run agent=golden-bench:PRIV/hybrid-luna --run-id hybrid-luna-j1 --scores facts \
           --private-dir SCORE-PRIV --out results/hybrid-luna.score.json

4. Report. `paper_csv.py` writes one CSV row per graded try and judge pass. `paper_metrics.py` computes the
   scores, 95% CIs and paired comparisons from it:

       python paper_csv.py --runs-root PRIV --pass 1=SCORE-PRIV,results/hybrid-luna.score.json --out results.csv
       python -I paper_metrics.py results.csv > metrics.md

`--private-dir` folders hold answers, tool replies and judge rationales: private, never committed. `--out` files
hold ids, settings and numbers only.

## Model routes and the relay

A model id picks the route: `openai-direct/<model>` calls OpenAI's Responses API (`openai_direct.py`, cost
computed from its price table); `compat/<model>` calls any OpenAI-compatible chat endpoint given by
`--compat-base-url` (`openai_compat.py`); any other id goes to OpenRouter (`llm.py`). Every call is charged to a
spend ledger and refused past the config's cap. To send every call through the pseudonymizing relay
(`../relay`), point `OKG_EVAL_OPENAI_URL` (OpenAI) or `OKG_EVAL_OPENROUTER_URL` (OpenRouter) at it, or give its
URL as `--compat-base-url`. Records name the route and the relay address.

## The judge and the metrics

The facts judge (`judge.py`) uses Archi's answer-comparator prompt (version 3, MIT licence, copied verbatim). For
each reference fact it returns entailed, omitted or contradicted. The paper's judge is GPT-6 Luna at xhigh effort
through `openai-direct`, one pass. Fact recall is, per try, the share of required facts entailed (a failed try
counts 0), averaged over tries, then over questions. The wrong-fact rate is the share of answered tries that
contradict at least one fact. The 95% CIs are percentile bootstraps over questions, and paired comparisons use the
questions both setups answered. `rejudge.py` grades stored answers again, `cross_judge.py` measures how often two
judges agree, and `compare.py` gives a paired interval for two `run.py` results. `rubric.py` (answer quality) and
`citations.py` (source checks) are optional scores of `score.py`.

## Privacy scan

Before committing results, run `scan_private.py`:

    python scan_private.py --bundle QUESTION-SET --loader export_dir --results results/*.json

It fails when a file holds 8 consecutive words of any question, reference answer or fact, and (with `--results`)
when a result holds a key outside the allow-list or private text. `trace_stats.py` reads a knowledge-graph
server's own call log (tool latency and bytes) for a run.
