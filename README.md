# When does an extra patch deserve a vote?

A coding agent can produce a useful alternative and still make the final choice worse. In two public datasets, I replayed the same selection decision twice. I let the extra patches compete for selection both times. In one replay they could also vote.

```text
Published runs                                       Original panel  Extra candidates only  Extra candidates and votes
SWE-TaskFlow, single prompt                                  53.04%                 53.02%                      50.89%
SWE-TaskFlow, split prompt                                   50.80%                 50.79%                      47.68%
SWE-bench Verified, nano-agent at zero temperature           39.86%                 39.54%                      29.99%
SWE-bench Verified, R2E-Gym at default temperatures          33.97%                 33.85%                      31.13%
```

The percentages are the share of choices with a recorded passing result and a nonempty patch. Each task has equal weight. A vote measures agreement on changed lines. Two extra runs came from Luna in the first dataset and Qwen3-32B in the second. Changing the extra generator can reverse the effect.

For an agent adjusting its own sampling policy, the useful check is whether the patch it would actually return passes. In the split-prompt replay, more candidates raised the chance of having a passing patch from 67.02% to 68.42%. A harness optimizing that metric alone would have rewarded a change that cost the final selector 3.12 percentage points.

## Replication

Use Python 3.12, curl and uv. Run from the directory containing this file. The downloads use about 4 GB. Both datasets are public. Read their terms before use. Neither experiment executes generated code.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r panel/requirements.txt
.venv/bin/python panel/check.py
.venv/bin/python panel/fetch.py work
.venv/bin/python panel/panel.py work
.venv/bin/python panel/independent.py work
.venv/bin/python panel/compare.py work
.venv/bin/python external/source.py heldout
.venv/bin/python external/outside.py heldout
.venv/bin/python external/validate.py heldout
.venv/bin/python control/checks.py
.venv/bin/python control/matched.py heldout
.venv/bin/python control/audit.py heldout
```

- [First replay and controls](panel/README.md) uses 16,800 records for 700 tasks from [Slinko, Golubev and Titov](https://arxiv.org/abs/2610.09633). It includes a check against choosing one model on other repositories.
- [Second replay and exclusions](external/README.md) uses 500 tasks from [Bjarnason, Silva and Monperrus](https://arxiv.org/abs/2602.07150). It tests whether the policy chosen from other repositories and runs transfers to the remaining tasks.
- [Five calls either way](control/README.md) tests an alternative I initially missed. On R2E-Gym, a vote split across models beat one call to a single model, 36.11% to 34.36%. Giving one model all five attempts raised the pass rate to 37.40%. The model choice used other repositories and runs.

The first two rows share tasks, as do the last two. These are retrospective comparisons. The published tests were not rerun. The voting policy is an experimental text selector, and the underlying agents did not use it during data collection.
