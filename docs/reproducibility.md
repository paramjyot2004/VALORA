# Reproducibility

Each training, calibration, and evaluation run should persist a run manifest containing:

- VALORA revision or source commit, Python version, direct dependency pins, and resolved transitive lock hash.
- Versioned configuration and a cryptographic hash of the effective configuration.
- Input dataset snapshot IDs, source-manifest hashes, extraction/as-of timestamps, and label-quality filters.
- Target definition, chronological split cutoffs, embargo choice, random seed, estimator parameters, and preprocessing fit scope.
- Calibration method and nominal alpha, plus the test evaluation protocol and sample counts.

Training, calibration, and test partitions are strictly chronological. Hyperparameter selection and preprocessing fit only on training data. Conformal calibration uses the calibration partition only. The test partition remains untouched until final evaluation; do not use test results to select features, thresholds, or models. Record empirical interval coverage and average interval width with sample counts and label-quality breakdowns. Do not claim nominal conformal coverage as an unconditional guarantee under temporal dependence or distribution shift.

The exact direct pins in `pyproject.toml` do not lock transitive dependencies. Generate and commit a resolver-produced lock file before relying on byte-for-byte environment reproduction. Deterministic settings and seeds improve repeatability but may not guarantee identical results across hardware, library builds, or parallel backends; record those environment details.
