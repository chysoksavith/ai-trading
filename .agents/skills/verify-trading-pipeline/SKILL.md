---
name: verify-trading-pipeline
description: >-
  Use this skill to run the project verification harness (pytest unit tests,
  config checks, and pipeline smoke tests) after any code or config change.
---

# Verification Harness

Run this checklist after editing code in `src/` or `configs/`:

1. **Run Unit Tests**:
   ```bash
   .venv/bin/python -m pytest -v
   ```
2. **Verify Zero-Volume Safety**:
   Confirm `add_indicators` and `add_labels` do not drop all rows when `volume` is `0` (common in spot `XAU/USD`).
3. **Verify Config Integrity**:
   Confirm `configs/config.yaml` loads cleanly and has valid `market`, `paths`, `features`, and `risk` keys.
4. **Report Exact Results**:
   Only report tests as passing if `.venv/bin/python -m pytest` exited with code `0` after the final edit.
