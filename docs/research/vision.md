# Research Vision

## Central Question

Can a protein sequence be mapped to a compact, interpretable distribution over
local geometry states and then assembled into multiple physically plausible
conformations?

Psibelius approaches this question between residue language models and direct
coordinate prediction. Its higher-order alphabet consists of local geometry
shards, compressed generator families, and transitions between their states.

## Representation

A protein is represented at several connected resolutions:

1. **Residues** preserve sequence identity and exact structural coordinates.
2. **Ramachandran paths** describe continuous local backbone trajectories.
3. **Geometry shards** capture reusable residue-window configurations.
4. **Generator families** compress related shard observations.
5. **Shard sentences** describe ordered local-geometry programs.
6. **State ensembles** retain multiple basin, bridge, or branch alternatives.

This representation is intended to make local structural similarity visible
when RMSD or TM-score is dominated by scale, flexible linkers, domain motion, or
different global packing.

## Why Multiple States

Many functional changes are local. A loop, helix, interface, or regulatory
segment can change state while most of the protein remains similar. Therefore,
the prediction target should support:

- several valid shard sentences for one sequence;
- uncertainty localized to specific regions;
- state-dependent contacts and transition anchors;
- representative coordinates for the most supported alternatives.

## Testable Hypotheses

### H1: Shard similarity adds information beyond secondary-structure order

Pairs with similar helix/strand order but modest global alignment should retain
measurable local shard agreement. The test compares shard distance against
secondary-structure agreement, RMSD, TM-score, and flexible architecture scores
on held-out structural pairs.

### H2: Transition anchors differ from ordinary contacts

A transition anchor should combine coupling or attribution evidence with a
state-dependent distance or geometry change. Strong pairs that remain close in
all states are structural contacts, not transition-specific evidence.

### H3: A small number of local grammar changes can open another basin

For same-sequence structures, observed state changes should be explainable by a
sparse set of shard-family substitutions, bridge tokens, or branch tokens. The
test measures whether these changes recover held-out state labels and geometry.

### H4: Sequence can predict a distribution over shard states

A sequence-conditioned model should recover residue-exact shard labels and
place observed states in its top-k ensemble while remaining calibrated on
family-disjoint splits.

## Algebraic Boundary

The shard vocabulary is finite, but finiteness does not make it a collection of
finite groups. The current evidence supports a directed transition graph. A
groupoid-like biological model would require declared objects and arrows,
measured inverse interventions, composable paths, and held-out endpoint
recovery. This remains a useful experimental direction, not a proved property.

## Long-Term Direction

The eventual representation may be vectorized for language modeling, geometric
search, ensemble comparison, and alternative computational backends. A compact
vector is valuable only if its components preserve the biological distinctions
that matter: local geometry, context, uncertainty, state multiplicity, and
physical feasibility.
