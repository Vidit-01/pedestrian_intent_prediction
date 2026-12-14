| Cue | Peak location (by train CV) | Val AUC [95% clip CI] | Shuffle null at peak (mean / max of 20) | Same location at l=0 | Model's own yes/no score, val AUC |
|---|---|---|---|---|---|
| walking | final_own, l=25 | 0.759 [0.610, 0.838] | 0.605 / 0.692 | 0.500 | 0.655 [0.553, 0.706] |
| looking | final_own, l=18 | 0.593 [0.518, 0.676] | 0.481 / 0.583 | 0.500 | 0.565 [0.496, 0.658] |
| crosswalk | person_pool, l=23 | 0.879 [0.820, 0.931] | 0.615 / 0.700 | 0.851 | 0.801 [0.702, 0.884] |
| signal | final_own, l=30 | 0.937 [0.900, 0.970] | 0.657 / 0.755 | 0.500 | 0.791 [0.703, 0.881] |
| intersection | scene, l=17, t=7 | 0.838 [0.736, 0.918] | 0.593 / 0.720 | 0.841 | 0.850 [0.777, 0.909] |

Best location within each token group (by train CV), val AUC [95% clip CI]:

| Cue | person tokens, one temporal group | scene tokens, one temporal group | person tokens pooled over time | scene tokens pooled over time | person tokens, 8 groups concatenated | last position, own cue prompt | last position, crossing prompt |
|---|---|---|---|---|---|---|---|
| walking | l=36, t=6: 0.736 [0.660, 0.774] | l=34, t=7: 0.705 [0.601, 0.768] | l=17: 0.733 [0.604, 0.816] | l=34: 0.723 [0.621, 0.778] | l=14: 0.679 [0.582, 0.738] | l=25: 0.759 [0.610, 0.838] | l=24: 0.768 [0.648, 0.844] |
| looking | l=20, t=5: 0.656 [0.577, 0.767] | l=22, t=5: 0.571 [0.477, 0.701] | l=25: 0.638 [0.574, 0.724] | l=18: 0.496 [0.389, 0.634] | l=12: 0.573 [0.467, 0.715] | l=18: 0.593 [0.518, 0.676] | l=33: 0.639 [0.570, 0.752] |
| crosswalk | l=19, t=5: 0.868 [0.808, 0.924] | l=33, t=7: 0.923 [0.877, 0.965] | l=23: 0.879 [0.820, 0.931] | l=34: 0.941 [0.904, 0.977] | l=24: 0.862 [0.792, 0.924] | l=21: 0.905 [0.868, 0.948] | l=23: 0.910 [0.870, 0.952] |
| signal | l=36, t=6: 0.862 [0.804, 0.922] | l=36, t=6: 0.948 [0.908, 0.978] | l=34: 0.861 [0.801, 0.919] | l=34: 0.931 [0.883, 0.969] | l=36: 0.882 [0.816, 0.947] | l=30: 0.937 [0.900, 0.970] | l=21: 0.920 [0.873, 0.962] |
| intersection | l=17, t=7: 0.791 [0.703, 0.878] | l=17, t=7: 0.838 [0.736, 0.918] | l=1: 0.764 [0.676, 0.858] | l=17: 0.840 [0.749, 0.917] | l=2: 0.778 [0.691, 0.870] | l=4: 0.810 [0.719, 0.892] | l=6: 0.821 [0.736, 0.901] |

Number of decodable locations (val CI lower bound > 0.5 and val AUC ≥ shuffle AUC + 0.05), out of all locations per cue:

| Cue | decodable / total | of which at l = 0 |
|---|---|---|
| walking | 724 / 759 | 19 / 21 |
| looking | 302 / 759 | 7 / 21 |
| crosswalk | 757 / 759 | 19 / 21 |
| signal | 757 / 759 | 19 / 21 |
| intersection | 757 / 759 | 19 / 21 |

Pre-specified contrasts (dynamic = walking, looking; static = crosswalk, signal, intersection), Holm over the two:

| Contrast | Estimate [95% CI] | Holm p (one-sided) |
|---|---|---|
| D1 region: (person − scene pooled AUC, mean over layers 1–36), dynamic − static | 0.072 [-0.026, 0.153] | 0.172 |
| D2 temporal gain: (8-group concat − person pooled, even layers), dynamic − static | -0.021 [-0.053, 0.026] | 0.837 |

D3 (descriptive), train-CV peak layer of person tokens pooled: walking 17, looking 25, crosswalk 23, signal 34, intersection 1
