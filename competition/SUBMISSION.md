# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf` <!-- for example opt-gemma or ft-gpt-oss -->
- Model: `Qwen/Qwen3-4B-Instruct-2507` <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, lovable <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @ishitab02 <!-- @github-handle -->
- Branch of the public fork that holds the final code: `investigating-pager` <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Investigating Pager is Qwen3-4B-Instruct-2507 trained with Halo LoRA SFT to work an on-call page. It reads logs, metrics, events and the dependency map through four tools, at most 8 calls, then names the root cause as `service|fault` and cites the log lines that prove it. The base model rarely finishes this task in the required format. The training data is 1,740 rows: simulated incidents investigated by a gpt-oss-120b teacher or a scripted demonstrator, 95 rows of real OpenRCA Bank telemetry, and 261 UltraChat rows to hold general ability. Every simulated label comes from the simulator, and a teacher trajectory is kept only when a deterministic checker confirms its answer and its evidence. No Halo code changed: the work is configs, scripts, data and tests under `scripts/grounded_pager/`, `examples/sft/qwen3/` and `tests/cpu/grounded_pager/`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Grounded-correct on the test split (the answer is right and the cited lines prove it), 100 incidents, mean of 3 sampling seeds: base 1.7%, trained 90.7%. Sampling at temperature 0.7, top_p 0.8, top_k 20, 1,024 new tokens per turn; 1x H100; training seed 42.

| Point | Base | Trained |
|---|---:|---:|
| test, 100 incidents, grounded-correct % | 1.7 | 90.7 |
| heldout split, 200 incidents of two fault families never trained on, grounded-correct % | 3.0 | 46.8 |
| heldout, 500 incidents, grounded-correct % | 1.9 | 48.1 |
| realworld, 30 incidents drafted from public postmortems and human-reviewed, grounded-correct % | 3.3 | 82.2 |
| fresh test, 100 new-seed incidents, grounded-correct % | 0.7 | 91.3 |
| fresh heldout, 200 new-seed incidents, grounded-correct % | 0.8 | 50.7 |
| OpenRCA Market, real system never trained on, root component right % | 2.7 | 25.5 |
| general check, 80 prompts, greedy, 1 run, prompts passed | 75 | 73 |

## How to reproduce

```bash
# the one command from run.command in submission.yaml
bash scripts/grounded_pager/train_investigating_pager.sh /tmp/investigating-pager
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

One H100, inside the Halo image from the checkout root. It trains the LoRA from `examples/sft/qwen3/qwen3-4b-investigating-pager-sft-lora.yaml` on the HuggingFace dataset `investigating-pager/investigating-pager-sft-v5b` and merges it into `/tmp/investigating-pager/merged`. To score a model, base or trained:

```bash
python scripts/grounded_pager/investigation_eval_local.py --model investigating-pager/investigating-pager-qwen3-4b --seeds 0 1 2 --out /tmp/investigating-pager-eval
```

Add `--item_seed_offset <n>` for fresh items.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [OpenRCA](https://github.com/microsoft/OpenRCA) (Microsoft; Xu et al., ICLR 2025): Bank telemetry and labels for 95 training rows, and the Bank, Telecom and Market data of the real-system evals. Our OpenRCA adapter follows its task design. Telemetry and labels are CC BY-NC 4.0.
- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k): 261 general-chat rows copied unchanged into the training data. MIT.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- On the 30 realworld incidents the trained model scores below an earlier checkpoint of ours (82.2 against 95.6).
- A scripted rule with no model (read metrics, name the service whose metric crosses a fault threshold) scores 76.7 on those 30 incidents, so realworld mostly tests reading metrics.
- On OpenRCA Market most of the score comes from the overview line: its first service alone is right on 19.4% of incidents, and the model beats that rule by 6.1 points, not significantly. Every correct answer is a host-level fault; pod and service faults are never found.
- The two fault families held out of training split sharply on heldout-500: clock_skew 89.8%, queue_consumer_stall 8.1%; on queue_consumer_stall the scripted demonstrator alone reaches 34.5%.
- The OpenRCA setup is guided (a half-hour window, an overview line, the list of possible causes) and is not comparable with the official OpenRCA leaderboard.
- The 95 OpenRCA rows in the training data are CC BY-NC 4.0.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ishitab02, 2026-12-03
- Rules read and accepted by: @PoulavBhowmick03, 2026-12-04
