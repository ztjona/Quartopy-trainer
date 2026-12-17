# Summary — Zb_trap

Generated: 2026-10-05 15:34
Parameter varied: `TRAP`
Runs: 2 (+ 10 baselines)

Final metrics = mean over the last 10% of epochs. `Peak` = max of the smoothed win-rate curve reached at any point during training. `Trend` = OLS slope (pp per 1000 epochs) on the smoothed back half of the WR curve, decimated to the smoothing window for approximate independence; `↑` marks slopes whose 95% CI is strictly positive (i.e. the curve was still climbing at the end of training).

`champYb` for runs trained before the per-epoch champion contest comes from `tools/eval_vs_champion.py` (one point per saved checkpoint, both sides T=0.1): final = mean of the last 10% of checkpoints, peak = max of a 3-checkpoint rolling mean, no trend.

## Experiment runs

| Run                        | Param       | Epochs | Final loss | Final vs champYb | Peak vs champYb | Trend vs champYb | Final vs bot_random | Peak vs bot_random | Trend vs bot_random |
|----------------------------|-------------|--------|------------|------------------|-----------------|------------------|---------------------|--------------------|---------------------|
| Zb_trap(2)0930_TRAP_1.0_s5 | TRAP=1.0_s5 | 10000  | 0.4481     | 45.7%            | 49.7%           | —                | 96.9%               | 97.8%              | +0.2↑               |
| Zb_trap(1)0930_TRAP_1.0_s7 | TRAP=1.0_s7 | 10000  | 0.4269     | 47.8%            | 52.5%           | —                | 96.7%               | 97.7%              | +0.1↑               |

## Baselines

| Run                                          | Param                | Epochs | Final loss | Final vs champYb | Peak vs champYb | Trend vs champYb | Final vs bot_random | Peak vs bot_random | Trend vs bot_random |
|----------------------------------------------|----------------------|--------|------------|------------------|-----------------|------------------|---------------------|--------------------|---------------------|
| ME_endgame(2)0429_ENDGAME_FRACTION_0.5       | ENDGAME_FRACTION=0.5 | 5000   | 0.1987     | —                | —               | —                | 85.8%               | 86.9%              | +1.8↑               |
| LA_mcSelect(1)0422_N_LAST_STATES_INIT_2      | N_LAST_STATES_INIT=2 | 5000   | 0.0326     | —                | —               | —                | 80.9%               | 82.5%              | +0.8↑               |
| MA_tempRegresive(1)0424_N_LAST_STATES_INIT_2 | N_LAST_STATES_INIT=2 | 5000   | 0.3143     | —                | —               | —                | 72.8%               | 74.4%              | +0.8↑               |
| Ta_minimaxSelect(1)0514_DEPTH_2              | DEPTH=2              | 4000   | 0.0739     | —                | —               | —                | 90.2%               | 90.9%              | +2.1↑               |
| Yb_hotChamp(2)0612_HOT_1.0                   | run_i=2              | 10000  | 0.1241     | 52.5%            | 58.0%           | —                | 97.4%               | 98.1%              | +0.1↑               |
| JA_final(2)0420_N_LAST_STATES_INIT_3         | N_LAST_STATES_INIT=3 | 5000   | 0.1149     | —                | —               | —                | 71.9%               | 74.0%              | +1.0↑               |
| Yb_hotChamp(3)0612_HOT_1.0_seedB             | run_i=3              | 10000  | 0.1266     | 50.0%            | 55.3%           | —                | 97.5%               | 98.3%              | +0.1↑               |
| MA_tempRegresive(3)0424_N_LAST_STATES_INIT_4 | N_LAST_STATES_INIT=4 | 5000   | 0.4200     | —                | —               | —                | 70.7%               | 72.9%              | +0.7↑               |
| Aa_replay(2)0226_NUM_EPOCHs_BUFFER_8         | NUM_EPOCHs_BUFFER=8  | 5000   | 0.1094     | —                | —               | —                | 81.0%               | 82.5%              | +1.1↑               |
| Wa_oracleStates(1)0525_N_LAST_STATES_8       | N_LAST_STATES=8      | 10000  | 0.0356     | —                | —               | —                | 93.3%               | 94.5%              | +0.4↑               |

## Best runs (experiments only)

- Lowest final loss: **Zb_trap(1)0930_TRAP_1.0_s7** — 0.4269
- Highest final WR vs champYb: **Zb_trap(1)0930_TRAP_1.0_s7** — 47.8%
- Highest final WR vs bot_random: **Zb_trap(2)0930_TRAP_1.0_s5** — 96.9%
