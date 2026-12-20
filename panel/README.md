# More passing patches, fewer passing choices

A coding agent gets two more chances to propose a fix. Why did the system start choosing worse patches? We can separate two changes that usually happen together. An extra patch can become the answer. It can also influence which answer wins.

This replay uses the [SWE-TaskFlow trajectories](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958) released by Igor Slinko, Yaroslav Golubev and Sergey Titov. It uses their verifier outcomes. It makes no model calls and never runs the patches.

## What changed

I started with one patch each from GPT-5.6 Luna, GPT-5.6 Terra, GPT-5.4 mini and Gemini 3.7 Flash. I added two more outputs from Luna, the cheapest model in the recorded runs. The selector picks the patch with the highest total similarity to the proposals that get a vote.

```text
Across 700 tasks in 11 repositories               One prompt  Three successive prompts
Four candidates, at least one passes                  66.29%                    67.02%
Six candidates, at least one passes                   66.87%                    68.42%
Four candidates, four votes, chosen patch passes      53.04%                    50.80%
Six candidates, six votes, chosen patch passes        50.89%                    47.68%
Six candidates, only the original four vote           53.02%                    50.79%
Six candidates, each model has total weight one       54.36%                    52.97%
One model chosen on the other ten repositories        59.90%                    53.52%
```

The split-prompt result illustrates the problem. In 7.00% of draws a passing choice became a failure. The reverse happened in 3.88%. Keeping the extra candidates eligible while withholding their votes removed almost the entire loss. This last comparison was a follow-up after seeing the initial result.

The cheaper option matters. When a single model and a voting rule competed on the other ten repositories, the single model won every fold. Giving every model equal weight also hurt when the extra outputs came from Gemini. The practical decision is whether the agent should use a panel at all.

## Run it

Use Python 3.12, curl and about 4 GB of free disk space for the source data. Review the [dataset terms](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories#intended-use-and-terms) before downloading. Only the analysis and aggregate results are in this package.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python check.py
.venv/bin/python fetch.py work
.venv/bin/python panel.py work
.venv/bin/python independent.py work
.venv/bin/python compare.py work
```

The download checks all 24 files against the pinned SHA-256 digests. The main run writes task-level counts to `work/panel.csv`. A second implementation reads the original files with DuckDB, rebuilds the Luna comparison for each task and checks selected successes, availability, gains and losses. It writes `work/stress.csv` and `work/findings.json`. The final command compares those results with the packaged numbers and checks the direction of the four model substitutions.

## Counting votes

Each task has three recorded runs per model and prompt condition. The four-model panel has 81 possible starting draws. For each draw I add the remaining two runs of one model. I average over the draws within each task, then over the 700 tasks. Both prompt conditions cover the same issues. The 81 combinations share observations.

A patch is a set of signed, trimmed, nonblank changed lines keyed by the diff file header. Similarity is intersection size divided by union size. Scores include self-similarity. I round scores to 12 decimal places and break ties by the lowest SHA-256 digest of the original text, then by a fixed run index. Nonempty edits with no recognizable changed lines match only by digest. Identical edit sets cast one vote in the deduplication check.

A selected patch counts as passing only if its submission is nonempty and its recorded reward equals one. An empty submission cannot vote or win. With no candidates the task scores zero. These rates can differ from the dataset's headline solve rates. The analysis assumes that selecting a submitted patch preserves its recorded outcome. It does not establish that applying it in a fresh checkout will pass.

## What might reverse this result?

The raw loss survived deduplication, reversing the tie order, token overlap in place of whole lines, and excluding tasks with any missing patch or failed execution. It also survived dropping any single repository. The repository bootstrap in `expected.json` resamples 11 repositories, with replacement, 20,000 times. These intervals describe sensitivity to this small set of repositories.

Adding two outputs from another model can reverse the result. The raw change, in percentage points, was as follows.

```text
Extra outputs from  One prompt  Three prompts
Luna                     -2.15          -3.12
Terra                    +1.54          +4.00
Mini                     -2.01          -3.48
Gemini                   +6.28          +5.31
```

I knew the models' average pass rates and costs before the panel comparison. This was an exploratory replay on one benchmark. The selector uses text overlap. It does not represent the full voting systems in [Trae Agent](https://arxiv.org/abs/2507.23370) or [Risa](https://arxiv.org/abs/2608.22191). See the [source paper](https://arxiv.org/abs/2610.09633) for the task construction.

In `expected.json`, each cross-validation choice lists the held-out repository, panel policy, single model and overall choice. Indices 0 through 3 mean four votes, six votes, deduplicated six and model-balanced six. Indices 4 through 7 mean Luna, Terra, mini and Gemini.
