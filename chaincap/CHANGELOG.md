# Changelog

## 0.2.0 — NDSS major-revision source release

- Updated the core interceptor and three framework adapters to the revision implementation.
- Added bounded source and evidence excerpts, workflow-stage progress tracking, and corrected token-cap accounting.
- Clarified that `cost_star` is the benign-cost reference for the progress gate, while the older `beta * cost_star` check is only a fixed-budget diagnostic. It is not the paper's analytical amplification bound.
- Kept experimental defense levels available for local component comparisons.

The public source release does not include episode records or manual-review data.

## 0.1.0 — extracted as a standalone package

First public cut of the interception layer as an installable package.

- `interceptor.ChainCap` — the two-boundary interception layer (LLM + MCP).
- `invariants` — the retention invariant and its zero-config schema derivation, as pure
  functions (previously inlined in the ChainCap class).
- `bound` — cost model + the `Cost(tau) <= beta * Cost*` check, self-contained (no longer
  importing the experiment harness's price table).
- `attack.template` — local tool-return fixture construction.
