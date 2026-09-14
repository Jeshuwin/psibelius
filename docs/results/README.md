# Curated Result Snapshots

These files preserve selected milestones from the development corpus. They are
copied from generated reports so that major design decisions remain reviewable
without committing the full `data/` tree.

| Snapshot | Why it is retained |
|---|---|
| [Generator compression](snapshots/generator_compression.md) | Records the 11,040 to 22-family/98-subfamily compression. |
| [Fold-switch grammar](snapshots/fold_switch_grammar.md) | Captures the initial 93-pair generator transition atlas. |
| [Same-sequence recovery](snapshots/same_sequence_transition_recovery.md) | Records transition-recovery performance and known failure modes. |
| [External reranker holdout](snapshots/external_reranker_holdout.md) | Documents why neural reranking remained optional. |
| [External discovery](snapshots/external_fold_switch_discovery.md) | Records the frozen-stack discovery pass and conservative recommendation. |
| [XCL1 uniqueness audit](snapshots/xcl1_uniqueness_audit.md) | Shows why six transition rows were one biological candidate. |
| [Multi-resolution state atlas](snapshots/multi_resolution_state_atlas.md) | Summarizes basin, bridge, and branch shard calls. |
| [Protein-language space](snapshots/protein_language_2156_space.md) | Interprets the 22 x 98 bookkeeping space. |
| [XRCC1 transition anchor](snapshots/xrcc1_transition_anchor.md) | Separates a strong structural contact from state-changing candidates. |
| [Shard algebra audit](snapshots/shard_algebra_audit.md) | States why shard families are not currently established as groups. |
| [Shard groupoid audit](snapshots/shard_groupoid_audit.md) | Defines the experiment needed for an empirical groupoid claim. |

## Provenance

The snapshots were generated before the reproducible `v0.2.0` packaging pass
and imported into `docs/` on 2026-09-14. Numeric results are tied to their
original local datasets and configurations. The corresponding full tables and
checkpoints are not implied to be present in the Git repository; use the
versioned release assets and regeneration scripts where available.
