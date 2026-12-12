# Reproduce REA-Issac Exp 1

The version descriptor is `issue290-delivery-2026-12-12`. The complete bundle is held locally during review. The archive layout and checksums below identify the exact data for the eventual release. The repository keeps the frozen inputs, protocol, and scorer.

## Recompute the formal result offline

Run from this directory with Python 3.10 or newer. Set `bundle` to the local or downloaded delivery directory.

```bash
bundle=/path/to/issue290-delivery-2026-12-12
score_dir=$(mktemp -d)
tar -xzf "$bundle/results/score-inputs.tar.gz" -C "$score_dir"
cp comparison-manifest.json choices.json warmup.json "$score_dir/"
cp "$bundle/results/warmup-evidence.json" "$score_dir/"
python3 score-comparison.py "$score_dir" --manifest "$score_dir/comparison-manifest.json"
```

The scorer writes the recomputed report to `$score_dir/report.json`. Compare it with `results/report.json` in the bundle. `python3 "$bundle/verify.py"` on Python 3.12 or newer also verifies the file checksums, separate report pins, and final SFT paired score. [Formal result](RESULTS.md) · [Extended-time follow-up](FOLLOW_UP.md)

## Serve the pinned baseline

Use Linux with CUDA and the fixed base model revision `1001bb4d826a52d1f399e183466143f4da7b741b` of `Qwen/Qwen3.5-4B-Base` cached in the serving environment. The measured environment used Python 3.12.13, torch 2.8.0, transformers 5.22.1, peft 0.21.2 and RTX A6000. The bundle's `REPRODUCE.md` lists the remaining dependency versions and portable match command.

```bash
work=$(mktemp -d)
tar -xzf "$bundle/artifacts/honing-source.tar.gz" -C "$work"
tar -xzf "$bundle/artifacts/pilot-and-setup.tar.gz" -C "$work"
tar -xzf "$bundle/artifacts/starting-checkpoints.tar.gz" -C "$work"
git -C "$work/honing" apply "$PWD/renderer-overlay.patch"
git clone "$bundle/artifacts/kev-source.bundle" "$work/kev"
git -C "$work/kev" checkout --detach 45923b7a3460b6d36358e2e143455902c1eb856b
python3 "$bundle/serve-kev.py" --work-dir "$work" --kev-source "$work/kev" \
  --arm clean --gpu 0 --port 8765 --check-only
python3 "$bundle/serve-kev.py" --work-dir "$work" --kev-source "$work/kev" \
  --arm clean --gpu 0 --port 8765
```

The first invocation checks the source hashes and both the adapter and pointer-head weights of the clean checkpoint. Changing `--arm` to `weights` selects the fixed trained start. The batch runner used `formal-prep/run-formal.sh` under a verified UCSD GPU lease. Its source and exact invocation are archived, along with the follow-up dispatchers and the local reflection relay.

## Archive receipt

| Archive | Evidence and SHA-256 |
| --- | --- |
| `initial-preflight.tar.gz` | Original two games and door audit. `8869262a51a92b3ee6f31d05d418c798236aeb70ba5062cb60390e7d793c2675` |
| `pilot-and-setup.tar.gz` | Development pilot, same-state probes, qualification, smoke gates, labels, frozen scripts and `formal-prep/formal.log`. `bfee00ea8151f41571106ff88af12ecbf83f2f50aafd48eabac32a5359d626b0` |
| `formal-run.tar.gz` | Formal report, full replays, warm-up, reflections, checkpoints, attempt logs and CPU timeout audit. `87f3b5f22a30099d997fb476f92fa1005963c0929458b16dc12aee90e8bb7f04` |
| `supplement-runs.tar.gz` | Two extended-time report directories, individual attempt logs, and `supplement.log` and `final-episode.log`. `ae677057f40352ea28bd8ec66fe36589444c7fb2c942730830ff81e24c57a71b` |
| `starting-checkpoints.tar.gz` | Clean and weights trained layers. `f552e3d4727a225e7fe4ed2f99faa9cac121e44fccf9042ef2941b73ae4c86c6` |
| `honing-source.tar.gz` | Honing at `ce0f515cfe077b875afe11f3cd2dd0d356fa5381`. `791af17ce2b700fb1289aa40c650029fe38a4ed2b00a912ae2e7817c53bb8199` |
| `kev-source.bundle` | Kev at `45923b7a3460b6d36358e2e143455902c1eb856b`. `102b21b6d74c79c1c22cbd96c2fa3ea01455cc49f7fa30241ba028d2f8463b56` |

Archive paths are relative to the experiment root. Formal records are under `formal-prep/comparison-20261210T211646Z-Z7f3eT/`. Follow-up records are under `formal-prep/supplement-20261212T000055Z-oafrqzgx/` and `formal-prep/final-episode-20261212T120309Z-7e22u72i/`. If a GPU preemption arrived before the attempt receipt, a resumed command could reuse that attempt number. The retained raw interruption directories and scheduler logs cover such interruptions. The formal scorer charges costs for written receipts.

The issue handoff links this directory and the versioned release from [#290](https://github.com/HectorHHZ/llm-honing/issues/290) and reports the REA-Issac result and its limitations in [#180](https://github.com/HectorHHZ/llm-honing/issues/180).
