# External Holdout Reranker Stress Report

This benchmark freezes the deterministic shard grammar, neural transition specialist, hybrid reranker, calibrated recovery consumer, and full-fusion stack. It does not retrain or retune any model.

- Recommendation: `keep_neural_reranker_optional_only`
- Failure rows: `715`

## Shard-Level External Suites

### strict_external_proxy
- `deterministic`: n `1718`, top-1 `0.810826542491269`, top-5 `0.9994179278230501`, transition `0.4540162980209546`, same-seq miss ``
- `neural`: n `1718`, top-1 `0.8044237485448196`, top-5 `0.9912689173457508`, transition `0.5518044237485448`, same-seq miss ``
- `hybrid`: n `1718`, top-1 `0.810826542491269`, top-5 `0.9994179278230501`, transition `0.5518044237485448`, same-seq miss ``
- Best shard path by top-5: `deterministic`

### unseen_sequence_family
- `deterministic`: n `1715`, top-1 `0.8110787172011662`, top-5 `0.9994169096209913`, transition `0.45481049562682213`, same-seq miss ``
- `neural`: n `1715`, top-1 `0.8058309037900875`, top-5 `0.993002915451895`, transition `0.5510204081632653`, same-seq miss ``
- `hybrid`: n `1715`, top-1 `0.8110787172011662`, top-5 `0.9994169096209913`, transition `0.5510204081632653`, same-seq miss ``
- Best shard path by top-5: `deterministic`

### unseen_transition_family
- `deterministic`: n `3`, top-1 `0.6666666666666666`, top-5 `1.0`, transition `0.0`, same-seq miss ``
- `neural`: n `3`, top-1 `0.0`, top-5 `0.0`, transition `1.0`, same-seq miss ``
- `hybrid`: n `3`, top-1 `0.6666666666666666`, top-5 `1.0`, transition `1.0`, same-seq miss ``
- Best shard path by top-5: `deterministic`

### external_fold_switch_family
- `deterministic`: n `11`, top-1 `1.0`, top-5 `1.0`, transition `1.0`, same-seq miss ``
- `neural`: n `11`, top-1 `0.0`, top-5 `0.0`, transition `1.0`, same-seq miss ``
- `hybrid`: n `11`, top-1 `1.0`, top-5 `1.0`, transition `1.0`, same-seq miss ``
- Best shard path by top-5: `deterministic`

### external_same_sequence_transition_family
- `deterministic`: n `1704`, top-1 `0.8098591549295775`, top-5 `0.9994131455399061`, transition `0.45129107981220656`, same-seq miss `0.0005868544600938967`
- `neural`: n `1704`, top-1 `0.8110328638497653`, top-5 `0.9994131455399061`, transition `0.5481220657276995`, same-seq miss `0.0005868544600938967`
- `hybrid`: n `1704`, top-1 `0.8098591549295775`, top-5 `0.9994131455399061`, transition `0.5481220657276995`, same-seq miss `0.0005868544600938967`
- Best shard path by top-5: `deterministic`

### combined_hard_holdout
- `deterministic`: n `1718`, top-1 `0.810826542491269`, top-5 `0.9994179278230501`, transition `0.4540162980209546`, same-seq miss ``
- `neural`: n `1718`, top-1 `0.8044237485448196`, top-5 `0.9912689173457508`, transition `0.5518044237485448`, same-seq miss ``
- `hybrid`: n `1718`, top-1 `0.810826542491269`, top-5 `0.9994179278230501`, transition `0.5518044237485448`, same-seq miss ``
- Best shard path by top-5: `deterministic`

### all_external_holdout
- `deterministic`: n `5303`, top-1 `0.6060720346973412`, top-5 `0.8651706581180464`, transition `0.4378653592306242`, same-seq miss ``
- `neural`: n `5303`, top-1 `0.5996605694889685`, top-5 `0.8151989439939656`, transition `0.6979068451819724`, same-seq miss ``
- `hybrid`: n `5303`, top-1 `0.6060720346973412`, top-5 `0.8651706581180464`, transition `0.6979068451819724`, same-seq miss ``
- Best shard path by top-5: `deterministic`

## Occupancy/Fusion External Reference

The calibrated recovery consumer and full-fusion rows come from the frozen release-candidate external benchmark. They report basin-level top-k, JS, Brier, and CSI, not shard next-token scores.

- `calibrated_recovery_consumer` on `strict_external_proxy`: top-1 `0.594170403587444`, top-3 `0.9910313901345291`, JS `0.06050060902417606`, Brier `0.014938472471307602`, CSI `0.033841715551760236`
- `full_fusion` on `strict_external_proxy`: top-1 `0.5896860986547086`, top-3 `0.9910313901345291`, JS `0.060796293037610576`, Brier `0.015010338282339357`, CSI `0.033855253648427314`
- `calibrated_recovery_consumer` on `unseen_context_family`: top-1 `0.570281124497992`, top-3 `0.9919678714859438`, JS `0.05966663909168572`, Brier `0.014722464115937218`, CSI `0.03329426095904395`
- `full_fusion` on `unseen_context_family`: top-1 `0.5662650602409639`, top-3 `0.9919678714859438`, JS `0.059857712122261236`, Brier `0.014769730234243534`, CSI `0.033318047049093566`
- `calibrated_recovery_consumer` on `unseen_sequence_family`: top-1 `0.6379310344827587`, top-3 `0.9942528735632183`, JS `0.05643418319767027`, Brier `0.014042959310154446`, CSI `0.03081906464561137`
- `full_fusion` on `unseen_sequence_family`: top-1 `0.6379310344827587`, top-3 `0.9942528735632183`, JS `0.05683416743176132`, Brier `0.0141451449478`, CSI `0.030359560489278913`
- `calibrated_recovery_consumer` on `combined_hard_holdout`: top-1 `0.44642857142857145`, top-3 `1.0`, JS `0.06098889548647922`, Brier `0.015054558032402438`, CSI `0.030981127708630613`
- `full_fusion` on `combined_hard_holdout`: top-1 `0.44642857142857145`, top-3 `1.0`, JS `0.06108945901863253`, Brier `0.01506288966296906`, CSI `0.03152996664074771`

## Decision

The neural specialist is useful where it is gated into same-sequence or transition-like cases, but the external proxy suite is still not strong enough to justify default promotion. Deterministic grammar remains the safest default; neural reranking remains optional.
