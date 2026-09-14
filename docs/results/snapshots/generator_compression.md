# Geometry Generator Compression Report

## Summary

- Raw generators: `11040`
- Compressed families: `22`
- Subfamilies: `98`
- Shards represented: `389931`
- Generator-to-family compression ratio: `501.82x`
- Top 10 generator shard coverage: `0.233`

## Coverage Curves

| Top N | Shard Coverage | Protein Coverage | Context Coverage | Basin Coverage |
|---:|---:|---:|---:|---:|
| 10 | 0.233 | 0.155 | 0.667 | 0.006 |
| 50 | 0.435 | 0.407 | 1.000 | 0.030 |
| 100 | 0.547 | 0.530 | 1.000 | 0.052 |
| 500 | 0.815 | 0.823 | 1.000 | 0.193 |
| 1000 | 0.895 | 0.914 | 1.000 | 0.340 |

## Dominant Families

- `family_5530694215` `ligand_facing_generator:secondary_pending:ligand_supported`: `123802` shards, `1534` generators, context feature `ligand_support`.
- `family_3870858192` `metal_coordination_generator:secondary_pending:metal_supported`: `76589` shards, `2313` generators, context feature `metal_support`.
- `family_8397154683` `backbone_hbond_generator:helix:context_unspecified`: `48310` shards, `417` generators, context feature `baseline_geometry_support`.
- `family_1512978305` `turn_inversion_or_closure_generator:turn:context_unspecified`: `36654` shards, `433` generators, context feature `baseline_geometry_support`.
- `family_4452298952` `generic_local_geometry_generator:secondary_pending:interface_supported`: `30582` shards, `409` generators, context feature `interface_support`.
- `family_5334407822` `backbone_hbond_generator:strand:context_unspecified`: `25738` shards, `508` generators, context feature `baseline_geometry_support`.
- `family_5792293175` `beta_sheet_pairing_generator:sheet_pair:context_unspecified`: `12577` shards, `898` generators, context feature `baseline_geometry_support`.
- `family_1390721431` `generic_local_geometry_generator:secondary_pending:unliganded_or_dry`: `10676` shards, `3` generators, context feature `baseline_geometry_support`.
- `family_1279889122` `generic_local_geometry_generator:secondary_pending:water_supported`: `7700` shards, `7` generators, context feature `water_support`.
- `family_7553967059` `sheet_extension_generator:strand:context_unspecified`: `5992` shards, `122` generators, context feature `baseline_geometry_support`.

## Compression Benchmark

This first compression is lossless at the shard-assignment level: every raw generator maps to one subfamily and one family.
Occupancy, CSI, basin swap, and diversity discrimination are currently evaluated as proxy preservation metrics because no learned retraining pass has been run on the compressed taxonomy yet.
The benchmark criterion for this stage is therefore whether the compressed hierarchy preserves generator coverage and carries context features into transition records.

- Generator transition rows retained: `2`
- Report directory: `data\psibelius_generator_compression`

## Caveat

The atlas still mixes coordinate-backed shards with metadata/context shards. As more full coordinate records are materialized, metadata proxies should be replaced by torsion/contact/context-graph shards.
