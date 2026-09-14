# Psibelius Documentation

This directory separates the current reproducible interface from the research
record that led to it. Start with the installation material when running the
software and use the development and research sections when reviewing why the
system has its present shape.

## Run Psibelius

- [Clean-room installation](clean_room_install.md)
- [Reproducibility contract](reproducibility.md)
- [PEG 1.0 learned generator](peg_1_0_learned_generator.md)

## Architecture and Research

- [Research vision](research/vision.md)
- [Development history](development/history.md)
- [Flexible structural architecture metric](flexible_structural_architecture_metric.md)
- [Psibelius and Proteus repository boundary](repo_split_plan.md)

## Results and Working Papers

- [Curated result snapshots](results/README.md)
- [Shard-state representation working paper](working-papers/shard-state-representations/README.md)

## Evidence Status

The repository contains a mixture of implemented methods, benchmark results,
and hypotheses. Documents use the following terms deliberately:

- **Implemented** means executable code and tests are present.
- **Observed** means a result was measured on the named local corpus or split.
- **Working hypothesis** means the idea motivates an experiment but has not
  been established by the current evidence.
- **Roadmap** means the capability is planned and should not be read as a
  released feature.

Generated datasets, per-case reports, and model checkpoints are distributed as
versioned release assets rather than committed wholesale to Git.
