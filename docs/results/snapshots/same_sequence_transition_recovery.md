# Same-Sequence Transition Recovery Report

This layer ranks same-sequence shard, generator-family, and basin transition candidates before fusion. It is an upstream candidate selector; the PEG front door remains unchanged.

## Recommendation

- `use_transition_recovery_as_optional_upstream_candidate_selector`

## Recovery Benchmark

- `all`: top-1 `0.586`, top-5 recall `0.868`, miss `0.132`, downstream top-1 `0.592`, JS/Brier `0.0581` / `0.0136`.
- `same_sequence_explorer`: top-1 `0.586`, top-5 recall `0.868`, miss `0.132`, downstream top-1 `0.592`, JS/Brier `0.0581` / `0.0136`.
- `fold_switchers`: top-1 `0.902`, top-5 recall `0.995`, miss `0.005`, downstream top-1 `0.926`, JS/Brier `0.0508` / `0.0092`.
- `apo_holo_pairs`: top-1 `0.538`, top-5 recall `0.893`, miss `0.107`, downstream top-1 `0.548`, JS/Brier `0.0573` / `0.0138`.
- `hard_benchmark`: top-1 `0.493`, top-5 recall `0.690`, miss `0.310`, downstream top-1 `0.465`, JS/Brier `0.0693` / `0.0155`.
- `unseen_context_family`: top-1 `0.562`, top-5 recall `0.870`, miss `0.130`, downstream top-1 `0.600`, JS/Brier `0.0575` / `0.0145`.
- `unseen_sequence_family`: top-1 `0.586`, top-5 recall `0.977`, miss `0.023`, downstream top-1 `0.638`, JS/Brier `0.0568` / `0.0141`.

## Misread Error Types

- `bad_retrieval_order`: `244`
- `basin_mismatch`: `160`
- `context_shift_ignored`: `28`
- `overconfident_fusion`: `19`

## Example Recovered Transitions

- `H3C1` / `acidic_endosomal_recycling`: `B->B` ranked `B>B>B>B>B`; target `C`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.473; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C15` / `acidic_endosomal`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.454; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C1` / `intracellular`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.455; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C15` / `intracellular`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=0; basin_support=0.460; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C15` / `intracellular`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=0; basin_support=0.456; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C15` / `intracellular`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=0; basin_support=0.454; family_match=1.00; label=likely_meaningful_context_shift`.
- `IAPP` / `halophile_like`: `B->B` ranked `B>B>B>B>B`; target `A`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.509; family_match=0.20; label=likely_meaningful_context_shift`.
- `H3C15` / `acidic_endosomal_recycling`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=0; basin_support=0.463; family_match=1.00; label=likely_meaningful_context_shift`.
- `H3C15` / `acidic_endosomal_recycling`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=0; basin_support=0.450; family_match=1.00; label=likely_meaningful_context_shift`.
- `IAPP` / `high_ph_engineering_test`: `B->B` ranked `B>B>B>B>B`; target `A`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.490; family_match=0.20; label=likely_meaningful_context_shift`.
- `IAPP` / `high_ph_engineering_test`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.488; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `high_ph_engineering_test`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.512; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `high_ph_engineering_test`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.505; family_match=0.20; label=likely_meaningful_context_shift`.
- `IAPP` / `halophile_like`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.480; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `antibody_antigen_facing`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.500; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `antibody_antigen_facing`: `B->B` ranked `B>A>B>B>B`; target `A`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.499; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `antibody_antigen_facing`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.493; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `default_cellular`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.504; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `antibody_antigen_facing`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.501; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidophile_like`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.507; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `lysosomal`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.500; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `high_ph_engineering_test`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.469; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `lysosomal`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.498; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `antibody_antigen_facing`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.491; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `membrane_like`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.501; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidophile_like`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.503; family_match=0.20; label=likely_meaningful_context_shift`.
- `BAX` / `deep_sea_like`: `B->B` ranked `B>B>B>B>B`; target `B`, widened `True`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.505; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidophile_like`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.500; family_match=0.20; label=likely_meaningful_context_shift`.
- `B2M` / `antibody_antigen_facing`: `A->A` ranked `A>B>A>A>A`; target `A`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.513; family_match=0.20; label=likely_meaningful_context_shift`.
- `SNAP25` / `lysosomal`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.472; family_match=0.20; label=likely_meaningful_context_shift`.
- `CLIC1` / `crowded_protein_rich`: `A->A` ranked `A>B>A>A>A`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.526; family_match=0.20; label=likely_meaningful_context_shift`.
- `CLIC1` / `crowded_protein_rich`: `A->A` ranked `A>B>A>A>A`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.524; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidic_endosomal_recycling`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.498; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidic_endosomal_recycling`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.497; family_match=0.20; label=likely_meaningful_context_shift`.
- `XCL1` / `acidic_endosomal_recycling`: `B->B` ranked `B>A>B>B>B`; target `B`, widened `False`, routing `full_fusion`, reason `scope=exact_context; exact_context=1; context_family_match=1; driver_match=1; basin_support=0.497; family_match=0.20; label=likely_meaningful_context_shift`.

## Integration Notes

- Feed `candidate_support_*` and `transition_confidence` into generator-family shift fusion as optional upstream support.
- Use `candidate_set_widened` to decide whether routing should keep alternate basins open.
- Use `transition_misread_error_analysis.csv` to prioritize better retrieval and context parsing.
- Do not replace calibrated occupancy probabilities with recovered candidates directly.
