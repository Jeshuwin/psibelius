# Fold-Switch Generator Grammar Report

This atlas projects fold-switching residue ranges into PEG geometry shards and compressed generator families. Range-only rows are explicit fallbacks where the current shard atlas lacks residue-window coverage for the fold-switch PDB chain.

## Summary

- Fold-switch pairs: `93`
- Generator transitions: `93`
- Projection statuses: `{'range_only_projection': 145, 'chain_metadata_projection': 41}`

## Top Switching Generators

- `family_8397154683`: frequency `63`, partners `family_8397154683:46;family_3870858192:4;family_5530694215:4;family_1390721431:4;family_4452298952:3;family_1279889122:2`
- `family_4452298952`: frequency `54`, partners `family_4452298952:32;family_5530694215:7;family_1390721431:6;family_3870858192:5;family_8397154683:3;family_1279889122:1`
- `family_3870858192`: frequency `27`, partners `family_3870858192:14;family_4452298952:5;family_8397154683:4;family_1390721431:2;family_5530694215:1;family_1279889122:1`
- `family_5530694215`: frequency `23`, partners `family_5530694215:10;family_4452298952:7;family_8397154683:4;family_1390721431:1;family_3870858192:1`
- `family_1390721431`: frequency `15`, partners `family_4452298952:6;family_8397154683:4;family_1390721431:2;family_3870858192:2;family_5530694215:1`
- `family_1279889122`: frequency `4`, partners `family_8397154683:2;family_4452298952:1;family_3870858192:1`

## Top Grammar Rules

- `Helix Generator -> Helix Generator`: frequency `23`, contexts `geometry_only:23`, basin-shift rate `0.000`
- `Ligand-Facing Generator -> Ligand-Facing Generator`: frequency `21`, contexts `ligand_binding:21`, basin-shift rate `0.857`
- `Generic Local Geometry Generator -> Interface-Stabilized Generator`: frequency `15`, contexts `interface_change:15`, basin-shift rate `0.667`
- `Metal-Coordinated Generator -> Metal-Coordinated Generator`: frequency `15`, contexts `metal_coordination:15`, basin-shift rate `0.933`
- `Generic Local Geometry Generator -> Ligand-Facing Generator`: frequency `5`, contexts `ligand_binding:5`, basin-shift rate `1.000`
- `Generic Local Geometry Generator -> Generic Local Geometry Generator`: frequency `4`, contexts `geometry_only_secondary_shift:2;geometry_only:2`, basin-shift rate `0.500`
- `Generic Local Geometry Generator -> Metal-Coordinated Generator`: frequency `3`, contexts `metal_coordination:3`, basin-shift rate `1.000`
- `Helix Generator -> Generic Local Geometry Generator`: frequency `2`, contexts `geometry_only_secondary_shift:2`, basin-shift rate `1.000`
- `Helix Generator -> Ligand-Facing Generator`: frequency `2`, contexts `ligand_binding:2`, basin-shift rate `1.000`
- `Helix Generator -> Metal-Coordinated Generator`: frequency `2`, contexts `metal_coordination:2`, basin-shift rate `1.000`
- `Helix Generator -> Interface-Stabilized Generator`: frequency `1`, contexts `interface_change:1`, basin-shift rate `1.000`

## Transition Recovery

- `current_transition_recovery`: top-1 `0.129`, top-5 `0.527`, recall `0.591`, miss `0.409`
- `generator_level_transition_recovery`: top-1 `0.495`, top-5 `0.882`, recall `0.946`, miss `0.054`

## Interpretation Boundary

- `range_overlap_shard` rows are direct residue-window projections into existing geometry shards.
- `chain_metadata_projection` rows use an existing PDB/chain shard without residue-window coordinates.
- `range_only_projection` rows use the supplied fold-switch range plus torsion/context summaries to map into the compressed generator alphabet.
