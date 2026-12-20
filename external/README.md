# A second benchmark with different agents

I repeated the selection test with the [artifacts](https://huggingface.co/datasets/ASSERT-KTH/agentic-evals-artifacts/tree/5db0c4b69382d160a313d7ceaded915398c63e13) released by Bjarni Haukur Bjarnason, André Silva and Martin Monperrus for [On Randomness in Agentic Evals](https://arxiv.org/abs/2602.07150). The source is marked CC BY 4.0. This analysis uses the published scores and proposed patches for 500 SWE-bench Verified tasks. The source data are downloaded separately.

I gave one vote each to Qwen3-32B, DeepSWE-preview and Devstral-2. Then I added two Qwen outputs. Qwen had the lowest average pass rate in the source paper. This tests adding more outputs from a weaker generator. The source does not establish which model was cheapest.

```text
Choice or availability                              nano-agent, temperature 0  R2E-Gym, default temperatures
At least one of three passes                                           65.29%                         50.63%
At least one of five passes                                            65.74%                         53.73%
Winner of three votes passes                                           39.86%                         33.97%
Winner of five votes passes                                            29.99%                         31.13%
Five candidates, original three vote                                   39.54%                         33.85%
Five candidates, one total vote per model                              44.23%                         36.11%
Single model picked on other repositories and runs                     63.82%                         34.36%
Policy picked on other repositories and runs                           63.82%                         36.11%
```

The best response changed with the agent. With nano-agent the policy picked Devstral alone in every fold. With R2E-Gym the policy capped each model's vote. The latter used more samples than one model. The difference in pass rates cannot establish a cost advantage. Both settings improved under ordinary voting when the extra proposals came from Devstral instead of Qwen.

## Reproduce

Run from the package root after installing the dependencies in `panel/requirements.txt`. The two experiments use separate working directories.

```sh
.venv/bin/python external/source.py heldout
.venv/bin/python external/outside.py heldout
.venv/bin/python external/validate.py heldout
```

The first command checks all 120 score files against the pinned repository objects. It compares means, minima and maxima to Table 1 of the paper. Those statistics match in all 12 settings. The DeepSWE score filenames in the default nano-agent and zero-temperature R2E-Gym folders identify a different scaffold. I excluded both three-model groups as planned. The names alone do not establish that the scores were misassigned.

The remaining 60 prediction files have 29,991 rows. One R2E-Gym run has 491 submitted predictions and nine missing. A missing submission cannot vote or win. Every resolved ID had a nonempty proposal. A separate implementation checks a fixed subset of 60 groups, 750 draws each. The final script also matches the aggregate counts for each generator against `totals.json`.

## How the agent gets feedback

I split ten runs per model into two blocks of five. Within each block, there are 125 ways to draw one run per model and six ways to add two of the remaining four runs from a given model. Each task has the same weight. I hold out a repository and one run block. The policy picks the rule with the highest pass rate on the other repositories in the other block, then uses it on the held-out repository. I reverse the blocks and repeat. The single-model control chooses among the three individual models in the same way.

The model choices and votes are a replay of published attempts. This experiment tests a finite menu of decisions. It does not demonstrate that an agent can invent a better policy or that these choices will transfer to a new codebase.
