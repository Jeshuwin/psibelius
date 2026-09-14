# Reversible Shard-State Groupoid Audit

## Result

This audit does not infer a group from the finite token vocabulary. It asks whether the observed state data contain the reversible, composable transformations needed for an empirical groupoid.

## Measurements

- `finite_object_set`: `supported` (200) - The observed context-labelled state objects are finite in this corpus.
- `measured_forward_arrows`: `measured` (4696) - Forward transition evidence is present.
- `measured_reverse_arrows`: `not_observed` (0) - Requires A/context-1 -> B/context-2 and B/context-2 -> A/context-1.
- `reverse_arrow_fraction`: `measured` (0.0) - Only exact state-and-context reversals count; token reversals are not physical inverses.
- `observed_composable_paths`: `supported` (81668) - A composable pair has an exactly matching intermediate protein, state node, and context.
- `empirical_groupoid_verdict`: `not_yet_supported` () - A free path groupoid can always be defined formally; empirical support needs measured reversals and held-out composition recovery.

## Decisive Follow-up Experiment

For each candidate transition, measure an A -> B change under intervention u and a B -> A return under the inverse intervention u^-1. Canonicalize endpoints with a predeclared shard/frame tolerance. Hold out direct A -> C observations, then test whether the composed A -> B -> C path recovers C. Associativity is exact for path concatenation; the scientific test is whether endpoint canonicalization and composition predict held-out structures.

## Interpretation Boundary

Even a positive result establishes a context-labelled reversible transition groupoid, not that a shard family itself is a finite group. To connect family labels to algebra, show that the family partition is an orbit partition of a declared action on local shard frames.
