# Reproduce Griddly Spiders Exp 1

## Verify the evidence release

Download the whole [`griddly/exp1/v0`](https://huggingface.co/datasets/honinglab/exp1-data/tree/fe2bcd1fe5a22175a2bdaadc95e037b547e69850/griddly/exp1/v0) directory of `honinglab/exp1-data` with a Hugging Face account
that has Honing Lab access. From the downloaded `v0` directory, run the verifier with Python 3.10 or newer and a
checkout of this repository.

```bash
python3 verify.py --honing /path/to/llm-honing
```

It checks every file against `SHA256SUMS`, recomputes the hindsight summary with `summarize.py`, and recomputes
the regret, the choices and the frozen warm-up with `regret_scored.py`, comparing each with the release's
`results/`. The release's README describes the files.

## Recompute the results from this directory

`summarize.py` needs only Python. `regret_scored.py` imports `honing.campaign`, so run it from an environment
where this repository is installed. Set `release` to the downloaded `v0` directory.

```bash
python3 summarize.py "$release/records" --out out
python3 regret_scored.py --tables "$release/records" --system2 "$release/system2" \
  --system2-gpu-usd "$release/system2/system2-gpu-usd.json" --out out
```

`regret_scored.py` writes `regret.json`, `regret.md`, `choices.json` and `warmup.json`, and it prices GPU time at
$1 per server GPU-hour and $0.25 per laptop GPU-hour unless `--server-gpu-hour-usd` and `--laptop-gpu-hour-usd`
say otherwise. [`choices.json`](choices.json) and [`warmup.json`](warmup.json) here are its output at those
prices.

## How the run was made

The scored run used this directory's scripts with the Griddly and NanoJev backend changes of
[#315](https://github.com/HectorHHZ/llm-honing/pull/315). Training, gates, reports and the probes ran on a shared GPU server. GEPA, Meta-Harness and every
LLM call ran on the owner's machine, through the owner's Claude Code login, so no API key went onto the server.

1. Starts. The three start checkpoints are in the Honing Lab dataset under [`griddly/exp1/starts`](https://huggingface.co/datasets/honinglab/exp1-data/tree/fe2bcd1fe5a22175a2bdaadc95e037b547e69850/griddly/exp1/starts), each with the
   `checkpoint.json` that names its weights by SHA-256. `pilot.py starts` links them into a work directory and
   refuses weights that do not match. The harness start is the clean checkpoint under
   [`harnesses/no-spiders`](harnesses/no-spiders), and the warm-up's gem-hidden start the clean checkpoint under
   [`harnesses/no-gem`](harnesses/no-gem).
2. Server queues. [`run-groups.sh`](run-groups.sh) sets up each work directory, its plan, suites, starts and
   teacher data, and then runs its GPU stages with [`run-pilot.sh`](run-pilot.sh): SFT, direction_edit and GRPO
   from each start, every gate, and the reports of the candidates that pass. Its usage is
   `run-groups.sh "<gpu-index> ..." <root> <directory> ...`, with the directories named as in the release:
   `warmup`, `warmup-gem`, `g1` to `g8` and `g1-harness` to `g8-harness`. Each queue holds one GPU at a time, and
   several queues ran at once on different GPUs.

3. Harness methods. [`run-harness-methods.sh`](run-harness-methods.sh) runs GEPA and Meta-Harness from each of a
   group's starts on the owner's machine, with the configs in [`configs/`](configs) pointed at that group's
   suites. [`import-harness-runs.sh`](import-harness-runs.sh) takes the finished runs onto the server as cells,
   and the queue gates and reports their candidates like any other.
4. Tables. `pilot.py --work <directory> table` writes each directory's `table.json` from its records.
5. System 2. [`run-system2.sh`](run-system2.sh) plays each start's diagnostic episodes on the server and writes
   the blinded inputs and the probes with [`system2.py`](system2.py). The diagnosis ran on the owner's machine,
   in WSL, for each group:

   ```bash
   python scripts/system2/diagnose.py --mode probe \
     --chat-factory honing.harness.claude_cli:chat_model \
     --chat-args '{"model": "claude-opus-5-5", "timeout_seconds": 900}' \
     --prompt integrations/_shared/exp0/diagnosis_prompt_probe_variant.txt \
     --schema integrations/_shared/exp0/diagnosis_schema.json \
     --inputs "$group/inputs.jsonl" --probes "$group/probe-inputs.jsonl" \
     --forbidden-terms integrations/griddly/exp1/v0/diagnosis-forbidden-terms.txt \
     --max-usd 15 --out "$group/diagnosis-probe"
   ```

   The diagnoser reads only `inputs.jsonl` and `probe-inputs.jsonl`. `key.json`, which says which start played
   each episode, stays beside them for scoring.
6. Results. `summarize.py` and `regret_scored.py`, as above.

A stage that finds its result already there is skipped, so a queue can be stopped and started again. An
attempt that stops without a result is kept beside the new one as `<name>.failed-<time>`.

## Full archive

The episodes' step and decision logs, about 24 GB, are kept off the release. `archive-sha256.txt` in the
release lists the SHA-256 of every file of the full archive, those logs included. The candidates' weights were
deleted once their gates and reports were done, and their cells keep each one's hash.
