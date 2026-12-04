# Archi agent evaluation: harness and pseudonymizing relay

This repository holds the code behind the paper *Evaluating Operational AI Agents with Archi*
(preprint link to be added). It contains:

- `eval/golden-bench/`: the evaluation harness. It runs an agent on a set of benchmark questions with one
  retrieval interface (none, vector search, grep, vector search + grep, a knowledge graph, or a sandboxed shell)
  and optional read-only live tools, grades each answer fact by fact with an LLM judge, and computes fact recall,
  contradiction rate, cost and paired bootstrap confidence intervals.
- `eval/relay/`: the pseudonymizing relay. It sits between the agent and the model provider, replaces personal data
  in every request with consistent placeholders and restores the real values in replies and tool calls.
- `examples/compops/`: the configuration of the paper's CompOps runs, with private locations replaced by
  placeholders. The other deployments used the same harness with their own question sets and corpora.

Start with `eval/golden-bench/README.md` and `eval/relay/README.md`.

## What is not here

The benchmark questions, reference answers, knowledge-base exports, live-service credentials and run outputs
contain internal operational data and stay private. You run the harness on your own questions and corpus.
The knowledge graph setup needs Akmon (https://github.com/mitdbg/akmon). Archi is at
https://github.com/archi-physics/archi.

## Version

This is the code version used for the paper's runs, published as one snapshot without the development history.

## Licence

MIT (see `LICENSE`). Third-party material and credits are listed in `NOTICE`.

## Citation

To be added with the preprint.
