# What if all five attempts go to one model?

In the first comparison on R2E-Gym, giving each model one vote raised the pass rate from 34.36% with a single call to 36.11% with five. I added this check after seeing that result. With the same number of attempts, one model beat the mixed vote in both settings.

```text
Policy                                                                      nano-agent  R2E-Gym
One call to the model with the best single-run record                           63.82%   34.36%
Five calls to that model, then vote                                             65.80%   36.60%
Five calls to the model with the best five-run vote                             65.80%   37.40%
One vote per model, three Qwen attempts and two others                          44.23%   36.11%
Only other models can support a patch, extra model chosen on training runs      49.56%   37.61%
```

Each model choice uses five separate runs on the other repositories, as in the [second replay](../external/README.md). In a five-run vote, I choose the patch with the highest sum of similarities to the other four. The fourth row divides one vote among each model's nonempty patches. The last row also removes support from a candidate's own model. The two mixed policies use the same procedure as the first replay to break ties.

Excluding one repository at a time from the test totals, the fourth row trailed the third by 0.43 to 1.76 percentage points on R2E-Gym. The last row beat the third by just 0.21 points overall on R2E-Gym and trailed it by 16.24 points on nano-agent. The models and token counts vary. Five calls can carry very different costs.

Run the three commands below from the package root after the second replay.

```sh
.venv/bin/python control/checks.py
.venv/bin/python control/matched.py heldout
.venv/bin/python control/audit.py heldout
```

The audit checks the earlier results and the training choices for all 2,000 task blocks. It also recomputes 56 blocks independently. For each allocation there are 250 distinct sets of five attempts. Each appears three times among the original 750 draws, once for each possible first attempt by the repeated model.
