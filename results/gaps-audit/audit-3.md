# Audit 3: the trained detector's gaps, judged from their crops (2026-12-10)

    python scripts/audit3_sample.py --det results/det/test_cloud_float.json --sheets results/gaps-audit/audit-3-sheets

400 random test photos that audits 1 and 2 did not use (seed 13). The rule on the trained detector's
boxes (confidence 0.3) gave 936 gaps between products that the emptiness check kept and 938 that it
rejected. 48 kept and 24 rejected were shuffled into numbered crops (the cyan box is the gap); the
command above draws them again. Two AI raters judged them separately, without the key (`audit-3-key.json`), each
other's answers or the edge density: `audit-3.csv`, `audit-3-second-rater.csv`, compared in
`audit-3-summary.json`. Neither is a person who knows the store.

| Rater | Kept: empty / not / can't tell | Share of kept that is empty | Rejected: empty / not / can't tell |
|---|---|---|---|
| First | 26 / 17 / 5 | 0.60 | 5 / 17 / 2 |
| Second | 27 / 18 / 3 | 0.60 | 3 / 20 / 1 |
| Both agree (else can't tell) | 25 / 15 / 8 | 0.63 | 2 / 16 / 6 |

They agree on 58 of the 63 crops both could judge (Cohen's kappa 0.84). The five disagreements
(42, 49, 56, 58, 67) are a dark fridge slot, a shelf end and three pusher or tray slots.

- Where the false alarms come from (first rater): 8 of the 17 are fridge-door frames, pillars or cooler
  glass (14, 24, 43, 50, 52, 53, 62, 69). The rest are products in plain packaging (0, 2, 4, 11, 55,
  65, 66) or a thin strip over hanging stock (19, 39).
- The empty slots the check rejects are mostly pusher or tray slots (34, 47, 67).
