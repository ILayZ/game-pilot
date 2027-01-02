# GP-42 / #103 — historical index coverage

This diagnostic reads only the #105 exported attempt index. It does not read video, run the game, fit a policy, or choose independent holdout sessions. BZ/Astra own the #106 split and independent labels. The existing `series.py --report` remains the authoritative source for v2 paired provenance when manifests are available; this tool does **not** substitute coarse exported metadata for that provenance.

Reproduce with Python stdlib from a local authorized copy of the exact recordings index ([pinned source](https://github.com/ILayZ/game-pilot-recordings/blob/9a16c84d88353992ca2e89974cdb1fd6f6fb1d32/series/index.csv)):

```bash
python calibration_coverage.py --index /path/to/series/index.csv --sha256 fbe9632322416577b16f6f464b3e94a2867ff6796285f71ffc167d38b271f703 --route b2_to_stairs --nodes 811
python -m unittest tests.test_calibration_coverage
```

Measured on 2027-01-02: 1,038 rows; 58 invalid excluded first; 511 other-route/length and 1 mid-route start excluded. 468 remaining starts are proxy starts, not verified positions. 36 have published frames and checked start room. 36 have missing series/arm/version fields and stay inventory-only; 432 rows fall into 34 date/version/series/arm coverage strata. No pooled outcome comparisons across these strata. Missing configuration fingerprints mean none can be declared verified A/B from this index alone.

Milestone reach uses recorded `max_place` and terminal range uses `last_place`; both are estimated route coordinates, not physical positions or independently confirmed game objectives. Historical logs and frame selection may be biased; a stratum is not automatically an experiment, and the reported metrics are not a calibration or policy improvement. The entire input has already been inspected for coverage; do not describe it as an untouched independent holdout.

No input rows or media are copied into Game Pilot. The CLI writes aggregates to stdout only. Tests exercise schema/guard logic using synthetic rows, not a synthetic substitute for gameplay.
