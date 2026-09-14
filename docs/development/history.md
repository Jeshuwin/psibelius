# Development History

This note records the conceptual and engineering path that produced the current
Psibelius prototype. It is a development history, not a claim that every idea
below has reached the same level of validation.

## 1. From Coordinates to Local Geometry

The project began by representing backbone behavior with Ramachandran paths and
short local geometry windows. Experimental structures were ingested from mmCIF,
with chain identifiers, residue numbering, insertion codes, alternate locations,
and biological-assembly context retained where available.

The local windows became **geometry shards**: reusable observations of local
backbone and context geometry. The frozen compression snapshot contains 389,931
shard observations, 11,040 raw generators, 22 generator families, and 98
subfamilies. These counts describe a particular corpus and clustering procedure;
they are not universal constants.

## 2. Generator Families and Grammar

Raw shard generators were compressed into families and subfamilies so that
proteins could be represented as ordered shard-token sentences. The Cartesian
product `22 x 98 = 2156` was used as a bookkeeping space for possible
family/subfamily states. Only a subset is observed.

This grammar is currently a finite directed labeled transition system. The
families are equivalence classes under the implemented clustering relation, not
finite algebraic groups. A later audit found that a biologically grounded
groupoid interpretation would require measured reverse interventions and
held-out composition tests.

## 3. Fold Switching and Same-Sequence Transitions

A fold-switch atlas connected observed structure pairs to shard and generator
changes. This shifted the target from recovering a single structure to ranking
plausible transitions between states of the same sequence.

The deterministic shard grammar remained the backbone. Candidate recovery,
calibration, and context-aware fusion were added around it. On the recorded
fold-switch split, the same-sequence recovery layer reached 0.902 top-1 and
0.995 top-5 recall. These values belong to that benchmark snapshot and should
not be extrapolated to arbitrary proteins.

## 4. Neural Transition Specialist

A neural shard-transition specialist was introduced for hard transition cases,
then tested against the deterministic grammar on external proxy holdouts. It
increased transition sensitivity but did not improve general top-k coverage.
The resulting design decision was conservative: deterministic grammar remains
the default, while neural reranking is optional and gated.

## 5. External Discovery and Deduplication

The frozen stack was used as a discovery engine for candidates with transition,
precursor, geometry-change, and novelty signals. This phase exposed an important
unit-of-analysis problem: transition rows are not independent proteins. Six
apparently novel rows all mapped to XCL1/P47992 and represented repeated
state/reference variants of one biological candidate.

That finding led to protein-, UniProt-, sequence-, family-, and transition-level
deduplication before expensive MSA or alternative-conformation validation.

## 6. Orthogonal and Residue-Level Evidence

CF-random blind-mode preparation, ACE, and GREMLIN experiments were explored as
orthogonal annotations rather than replacements for PEG geometry. The inverted
coupling analysis asked whether a coevolving pair changes distance across
states, instead of treating every strong coupling as a transition anchor.

For XRCC1, the initially prominent 34-63 pair remained close in both states and
was classified as structural-contact-like. Other pairs with larger distance
changes ranked above it as transition-anchor candidates. This distinction is an
example of why contact strength alone is insufficient.

## 7. Shard Language and State Ensembles

The shard atlas was extended into state sentences, basin/bridge/branch labels,
local branch regions, and ensemble summaries. A residue-exact mmCIF labeling
path and multi-task sequence-to-shard-state predictor were added to explore:

- per-residue shard-family probabilities;
- multiple plausible shard sentences;
- empirical state support and calibrated occupancy targets;
- basin, bridge, branch, and ambiguous topology classes.

Observed PDB state frequency is not assumed to be a thermodynamic population.
Occupancy language is reserved for calibrated targets or clearly labeled
empirical support.

## 8. Learned Sequence-to-Ensemble Front End

The present PEG 1.0 work replaces hand-authored torsion templates with a
conditional latent torsion generator when a trained checkpoint is available.
The intended path is:

```text
sequence + context
    -> latent torsion and shard-state candidates
    -> coordinate reconstruction
    -> physical and steric acceptance
    -> ranked representative ensemble
```

The near-term engineering goal is a reproducible, family-disjoint training
corpus and clean-machine inference path. The scientific goal remains broader:
generate multiple physically plausible states while preserving uncertainty and
clearly separating observed evidence from extrapolation.

## Current Design Principles

1. Experimental mmCIF is the canonical coordinate source.
2. Deterministic geometry remains available as an interpretable baseline.
3. Neural components are promoted only when held-out evidence supports them.
4. Transition rows are deduplicated at the biological-candidate level.
5. Structure generation and state occupancy calibration are separate problems.
6. Hypotheses about algebra, dynamics, and quantum-compatible encodings require
   explicit tests rather than numerical coincidences.
