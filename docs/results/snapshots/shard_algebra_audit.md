# Shard Algebra Audit

## Verdict

The current shard grammar is not established as a group. It is a finite directed labeled transition system. A shard family is currently an equivalence class, not an algebraic group.

## What would be required

1. Define a biologically meaningful composition of compatible shard operations.
2. Test closure of every compatible composition in the declared carrier set.
3. Test associativity, either exactly on discrete canonical objects or up to a declared geometric equivalence.
4. Represent and test an identity operation.
5. Test inverse operations. Reversible context transitions may instead form a groupoid on a restricted state subset.

## Current Measurements

- `finite_carrier_set`: `supported` (80) - The observed grammar has a finite token carrier set.
- `binary_composition_law`: `not_defined` () - Rules describe directed transitions, not a total map S x S -> S.
- `closure_under_composition`: `not_testable` () - Closure cannot be tested until a biologically meaningful composition is defined.
- `associativity`: `not_testable` () - Associativity requires a defined composition for every compatible triple.
- `identity_element`: `not_represented` () - No neutral attachment or null transformation is encoded as an identity operation.
- `inverse_transition_relation`: `measured_not_group_inverse` (0.6947368421052632) - Fraction of non-self transition edges with an observed reverse edge; reverse relation is not an algebraic inverse.
- `strongly_connected_components`: `measured` (2) - Largest component contains 79 of 80 tokens.
- `current_classification`: `directed_labeled_transition_system` (1083) - The data presently support a finite labeled transition graph, not an algebraic group.
