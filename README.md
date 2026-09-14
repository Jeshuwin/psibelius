# Psibelius

Psibelius is a geometry-first protein ensemble generation research toolkit. It
models local backbone geometry as shard tokens, learns reusable generator
families and shard grammar, and ranks multiple candidate basins rather than
returning only one structure.

## Reproduce A Released Runtime

Clone the repository, install the small Python core, and fetch the frozen atlas
and model bundles:

```bash
git clone https://github.com/Jeshuwin/psibelius.git
cd psibelius
bash install/bootstrap.sh dev
source .venv/bin/activate
python scripts/psibelius_assets.py fetch runtime
python scripts/psibelius_assets.py doctor --require-runtime
python scripts/psibelius_assets.py smoke-test
```

Windows PowerShell uses `install/bootstrap.ps1`. ColabFold, HMMER/Foldseek,
PISCES/mmCIF rebuilding, UniRef90, disk planning, and checksummed provenance are
documented in [docs/clean_room_install.md](docs/clean_room_install.md).

Large biological data and weights are versioned as GitHub release assets rather
than committed to Git. `config/reproducibility_manifest.json` is the machine-
readable source of artifact URLs, versions, expected paths, and SHA-256 hashes.

## Documentation

The [documentation index](docs/README.md) links the clean-room install,
architecture notes, research vision, development history, curated benchmark
snapshots, and the shard-state representation working paper. Generated reports
are included selectively and labeled with their provenance so exploratory
results are not confused with current release guarantees.

## Geometry Preprocessing

This workspace starts with the geometry preprocessing layer for a
sequence-conditioned protein ensemble generator. The first milestone is not
folding; it is converting clean PISCES chains into physically meaningful
backbone records.

The current pipeline:

- parses PISCES FASTA headers into PDB IDs and chain IDs, including
  multi-character mmCIF chain IDs;
- downloads missing mmCIF files from the RCSB archive when requested;
- extracts backbone atoms `N`, `CA`, `C`, and `O`;
- computes backbone torsions `phi`, `psi`, and `omega`;
- stores torsions as `sin(theta), cos(theta)` with masks;
- builds residue-local frames from `N-CA-C`;
- builds directed sequential and CA k-nearest-neighbor residue graphs;
- writes one compressed `.npz` tensor record per chain plus a JSONL manifest.

No MSA, homolog search, or evolutionary coupling features are used.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run A Small Preprocessing Pass

```powershell
python -m protein_ensemble.preprocessing.pisces `
  --fasta .\pisces\cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-1000_R0.25_Xray_d2026_05_28_chains3121.fasta `
  --mmcif-dir .\data\mmcif `
  --out-dir .\data\processed `
  --download `
  --limit 10
```

Each output `.npz` contains fields such as:

- `sequence`
- `coords` with shape `(L, 4, 3)` in atom order `N, CA, C, O`
- `torsion_sincos` with shape `(L, 3, 2)` for `phi, psi, omega`
- `torsion_mask` with shape `(L, 3)`
- `frames` with shape `(L, 3, 3)`
- `edge_index` with shape `(2, E)`
- `edge_kind`, where bit `1` means sequential and bit `2` means spatial KNN
- `edge_distance`
- `mask`
- `secondary_structure`, currently unknown placeholders
- `metadata_json`

## Validate Core Utilities

```powershell
python -m unittest discover -s tests
```

## Fold-Switcher Benchmark Analysis

Install the commit-locked extant fold-switcher source data:

```powershell
python scripts/install_external_sources.py --name extant_fold_switchers
```

Run a small smoke test, including the NCBI CF-random RfaH example:

```powershell
python -m protein_ensemble.benchmarks.fold_switchers `
  --extant-dir .\external\extant_fold_switchers `
  --out-dir .\data\fold_switchers_smoke `
  --mmcif-dir .\data\mmcif `
  --download `
  --include-rfah `
  --protein 1ceeB `
  --protein 1g2cF `
  --protein 7ahlE `
  --protein RfaH_6c6s_D_2oug_C
```

Run the full extant fold-switcher set plus RfaH:

```powershell
python -m protein_ensemble.benchmarks.fold_switchers `
  --extant-dir .\external\extant_fold_switchers `
  --out-dir .\data\fold_switchers `
  --mmcif-dir .\data\mmcif `
  --download `
  --include-rfah
```

Run a contrast-only batch from non-switcher fragments:

```powershell
python -m protein_ensemble.benchmarks.fold_switchers `
  --source contrast `
  --extant-dir .\external\extant_fold_switchers `
  --out-dir .\data\fold_switcher_contrasts `
  --mmcif-dir .\data\mmcif `
  --download `
  --contrast-limit 25
```

The fold-switcher pipeline enforces exact sequence consistency across states
before computing transitions. If paired structures resolve different terminal
extents, it crops every state to the longest exact shared segment and records
the processed sequence in the manifest.

Important outputs:

- `data/fold_switchers/manifest/fold_switcher_manifest.csv`
- `data/fold_switchers/manifest/state_manifest.jsonl`
- `data/fold_switchers/tables/torsions/*.csv`
- `data/fold_switchers/tables/transitions/*.csv`
- `data/fold_switchers/summary/fold_switcher_summary.csv`
- `data/fold_switchers/figures/ramachandran/*.png`
- `data/fold_switchers/figures/overlays/*.png`
- `data/fold_switchers/figures/ramapaths/*.png`

## Biological-Assembly Context Layer

Build context-aware residue features for every successful fold-switcher state:

```powershell
python -m protein_ensemble.benchmarks.context_layer `
  --fold-switcher-dir .\data\fold_switchers `
  --out-dir .\data\fold_switcher_context `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download
```

For a quick RfaH-only run:

```powershell
python -m protein_ensemble.benchmarks.context_layer `
  --fold-switcher-dir .\data\fold_switchers `
  --out-dir .\data\fold_switcher_context_rfah `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --protein RfaH_6c6s_D_2oug_C
```

The context layer downloads biological assembly 1 when available and falls back
to the asymmetric unit if the target segment cannot be located in the assembly.
Target chains are resolved by the exact shared sequence segment, so assembly
chain renaming does not break alignment.

Important outputs:

- `data/fold_switcher_context/context_manifest.csv`
- `data/fold_switcher_context/residue_context_features.csv`
- `data/fold_switcher_context/context_graphs/*/*.npz`
- `data/fold_switcher_context/state_context_comparisons.csv`
- `data/fold_switcher_context/summary/environment_dependence_summary.csv`
- `data/fold_switcher_context/figures/contact_maps/*.png`
- `data/fold_switcher_context/figures/environment_heatmaps/*.png`
- `data/fold_switcher_context/figures/neighborhoods/*.png`
- `data/fold_switcher_context/figures/state_comparisons/*.png`

## Switchability Analysis

Build a matched non-switcher control set from the contrast fragments:

```powershell
python -m protein_ensemble.benchmarks.fold_switchers `
  --source contrast `
  --extant-dir .\external\extant_fold_switchers `
  --out-dir .\data\fold_switcher_controls `
  --mmcif-dir .\data\mmcif `
  --download `
  --contrast-limit 71 `
  --no-plots
```

Build control context features:

```powershell
python -m protein_ensemble.benchmarks.context_layer `
  --fold-switcher-dir .\data\fold_switcher_controls `
  --out-dir .\data\fold_switcher_control_context `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --no-plots
```

Rank switchability using geometry, torsions, context, chemistry, and graph spectra:

```powershell
python -m protein_ensemble.benchmarks.switchability `
  --fold-switcher-dir .\data\fold_switchers `
  --context-dir .\data\fold_switcher_context `
  --control-fold-dir .\data\fold_switcher_controls `
  --control-context-dir .\data\fold_switcher_control_context `
  --out-dir .\data\switchability
```

Important outputs:

- `data/switchability/switchability_summary.csv`
- `data/switchability/switchability_scores.csv`
- `data/switchability/comparison_with_non_switchers.csv`
- `data/switchability/spectral_features.csv`
- `data/switchability/novel_switcher_candidates.csv`
- `data/switchability/figures/rank_plot.png`
- `data/switchability/figures/switcher_vs_non_switcher.png`
- `data/switchability/figures/interface_change_heatmap.png`
- `data/switchability/figures/context_stability_diagram.png`
- `data/switchability/figures/spectral_embeddings/*.png`

## Human Proteome Fold-Switch Search

Search the reviewed UniProt human proteome for fold-switcher-like sequence
segments and emit padded chunks for downstream structure/domain analysis:

```powershell
python -m protein_ensemble.proteome.search `
  --proteome-id UP000005640 `
  --out-dir .\data\proteome_search `
  --extant-dir .\external\extant_fold_switchers `
  --fold-switcher-dir .\data\fold_switchers `
  --switchability-dir .\data\switchability `
  --min-identity 0.90
```

For the literal full UP000005640 proteome, including unreviewed UniProtKB
entries, add `--include-unreviewed` and use a separate output directory:

```powershell
python -m protein_ensemble.proteome.search `
  --proteome-id UP000005640 `
  --include-unreviewed `
  --out-dir .\data\proteome_search_full `
  --extant-dir .\external\extant_fold_switchers `
  --fold-switcher-dir .\data\fold_switchers `
  --switchability-dir .\data\switchability `
  --min-identity 0.90
```

This is a domain/chunk-level scanner, not a whole-protein classifier. It uses
the extant fold-switcher fragments, processed Psibelius fold-switch segments,
and an explicit canonical XCL1 calibration seed. The XCL1 seed is included
because the extant lymphotactin/XCL1 fragment differs from canonical human XCL1
by one residue, so exact matching alone would under-report the known human
fold-switcher.

The scan writes:

- `data/proteome_search/UP000005640_reviewed.fasta` or
  `data/proteome_search_full/UP000005640_all.fasta`
- `data/proteome_search/human_proteome_foldswitch_hits.csv`
- `data/proteome_search/human_proteome_foldswitch_summary.csv`
- `data/proteome_search/human_proteome_foldswitch_chunks.fasta`
- `data/proteome_search/folddisco_chunk_search_plan.csv`
- `data/proteome_search/run_metadata.json`

The FoldDisco plan is intentionally a handoff artifact: use it after candidate
chunks have corresponding predicted or experimental structures. It records the
UniProt accession, padded residue interval, matched fold-switch signature, and
the AlphaFold model ID to resolve through the structure-resolution layer.

## Human Candidate Structure Resolution

Resolve proteome-search chunks into coordinate-backed geometry records before
running FoldDisco or downstream ensemble modeling. This step queries UniProt
for PDB cross-references, asks AlphaFold DB for the current model version, crops
candidate chunks, and writes torsion/graph-ready `.npz` records.

Calibration run for XCL1/XCL2:

```powershell
python -m protein_ensemble.proteome.resolve_structures `
  --hits-csv .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --out-dir .\data\human_candidate_structures_calibration_v2 `
  --mmcif-dir .\data\mmcif `
  --accession P47992 `
  --accession Q9UBD3 `
  --experimental `
  --download-experimental `
  --max-pdb-per-candidate 7
```

Broad candidate pass using AlphaFold-backed geometry and UniProt/PDB mapping:

```powershell
python -m protein_ensemble.proteome.resolve_structures `
  --hits-csv .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --out-dir .\data\human_candidate_structures `
  --mmcif-dir .\data\mmcif
```

Optional cached-experimental pass, using only mmCIF files already present in
`data/mmcif`:

```powershell
python -m protein_ensemble.proteome.resolve_structures `
  --hits-csv .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --out-dir .\data\human_candidate_structures_experimental_cached `
  --mmcif-dir .\data\mmcif `
  --skip-alphafold `
  --experimental `
  --max-pdb-per-candidate 3
```

Important outputs:

- `data/human_candidate_structures/candidate_structure_manifest.csv`
- `data/human_candidate_structures/candidate_structure_summary.csv`
- `data/human_candidate_structures/candidate_pdb_xrefs.csv`
- `data/human_candidate_structures/structure_sources.csv`
- `data/human_candidate_structures/chunk_geometry/*.npz`
- `data/human_candidate_structures/torsions/*.csv`

Experimental structures can be full chunk matches or partial UniProt-aligned
segments. Partial records preserve `resolved_uniprot_start` and
`resolved_uniprot_end`, which is important for fold-switchers such as XCL1
where alternate-state PDB constructs cover different parts of the same
proteome-level candidate chunk.

## Human Candidate Context Layer

Build context features on top of the resolved human candidate structures. This
adds the rest of the AlphaFold monomer as intraprotein context and, where
cached experimental structures are available, adds partner chains, ligands,
ions/metals, waters, and nucleic acids.

Calibration run for XCL1/XCL2:

```powershell
python -m protein_ensemble.proteome.candidate_context `
  --structure-manifest .\data\human_candidate_structures_calibration_v2\candidate_structure_manifest.csv `
  --out-dir .\data\human_candidate_context_calibration_v2
```

Broad candidate run combining AlphaFold full-protein context and cached
experimental molecular context:

```powershell
python -m protein_ensemble.proteome.candidate_context `
  --structure-manifest .\data\human_candidate_structures\candidate_structure_manifest.csv `
  --structure-manifest .\data\human_candidate_structures_experimental_cached\candidate_structure_manifest.csv `
  --out-dir .\data\human_candidate_context
```

Important outputs:

- `data/human_candidate_context/candidate_context_manifest.csv`
- `data/human_candidate_context/residue_context_features.csv`
- `data/human_candidate_context/context_graphs/*.npz`
- `data/human_candidate_context/context_source_comparisons.csv`
- `data/human_candidate_context/summary/chunk_context_summary.csv`

The residue table includes local intraprotein packing, external chain contacts,
ligand and water proximity, ion/metal proximity, zinc-specific features,
hydrophobic and charge environment scores, and torsions keyed by UniProt
position. This is the first representation layer that can later support
what-if context perturbations, such as adding a hypothetical zinc node near a
candidate switching region.

## Context Perturbation Layer

Apply reversible what-if perturbations to candidate context graphs. The current
implementation supports hypothetical context atoms such as zinc placed near
selected UniProt positions. It writes perturbed graph records and residue-level
feature deltas without modifying the source structures.

XCL1 calibration scan:

```powershell
python -m protein_ensemble.proteome.context_perturbations `
  --context-dir .\data\human_candidate_context_calibration_v2 `
  --out-dir .\data\human_candidate_context_perturbations_xcl1 `
  --accession P47992 `
  --max-scenarios 24
```

Experimental-context zinc scan over the broad candidate set:

```powershell
python -m protein_ensemble.proteome.context_perturbations `
  --context-dir .\data\human_candidate_context `
  --out-dir .\data\human_candidate_context_perturbations `
  --max-scenarios 200
```

AlphaFold-monomer zinc scan over the broad candidate set:

```powershell
python -m protein_ensemble.proteome.context_perturbations `
  --context-dir .\data\human_candidate_context `
  --out-dir .\data\human_candidate_context_perturbations_alphafold `
  --source alphafold `
  --max-scenarios 100
```

Important outputs:

- `data/human_candidate_context_perturbations/perturbation_scenarios.csv`
- `data/human_candidate_context_perturbations/perturbation_summary.csv`
- `data/human_candidate_context_perturbations/perturbation_residue_features.csv`
- `data/human_candidate_context_perturbations/perturbed_graphs/*.npz`

The automatic zinc scan targets Cys/His/Asp/Glu residues without an existing
local zinc context. For ranking, prefer `mean_perturbation_delta_score`,
`affected_residue_count_6A`, and `coordination_candidate_count_3p2A`; the
maximum score is usually driven by the anchor residue by construction.

For hand-authored perturbations, provide a CSV with columns such as:

```csv
scenario_id,context_id,uniprot_position,element,residue_name,charge,placement_distance,note
manual_zinc,P47992_41_114_experimental_pdb_2HDM_A,69,ZN,ZN,2,2.3,test XCL1 C69
```

## Experimental-First PEG Prep

The PEG-oriented workflow should treat AlphaFold as a coverage scaffold and
experimental PDB/mmCIF contexts as the higher-confidence source for chemistry,
alternate states, ligands, metals, waters, and partner chains. These commands
turn the current candidate/context/perturbation outputs into the first
experimental-first Psibelius study set.

Write the starter chemical component registry:

```powershell
python -m protein_ensemble.chemistry.components `
  --out-dir .\data\chemistry
```

Rank candidates with experimental contexts first:

```powershell
python -m protein_ensemble.proteome.prioritize_candidates `
  --context-dir .\data\human_candidate_context `
  --perturbation-summary .\data\human_candidate_context_perturbations\perturbation_summary.csv `
  --perturbation-summary .\data\human_candidate_context_perturbations_alphafold\perturbation_summary.csv `
  --out-dir .\data\psibelius_case_studies `
  --top-n 50
```

Build chemically enriched mixed component graphs:

```powershell
python -m protein_ensemble.proteome.mixed_context_graphs `
  --input-dir .\data\human_candidate_context `
  --input-dir .\data\human_candidate_context_perturbations `
  --input-dir .\data\human_candidate_context_perturbations_alphafold `
  --registry-csv .\data\chemistry\chemical_component_registry.csv `
  --out-dir .\data\psibelius_mixed_graphs
```

Plan local relaxation / MD follow-up experiments:

```powershell
python -m protein_ensemble.proteome.relaxation_plan `
  --perturbation-summary .\data\human_candidate_context_perturbations\perturbation_summary.csv `
  --perturbation-summary .\data\human_candidate_context_perturbations_alphafold\perturbation_summary.csv `
  --out-dir .\data\psibelius_relaxation_plan `
  --top-n 75
```

Important outputs:

- `data/chemistry/chemical_component_registry.csv`
- `data/psibelius_case_studies/experimental_priority_candidates.csv`
- `data/psibelius_case_studies/case_study_manifest.csv`
- `data/psibelius_mixed_graphs/mixed_graph_manifest.csv`
- `data/psibelius_mixed_graphs/mixed_graphs/*.npz`
- `data/psibelius_relaxation_plan/relaxation_experiment_plan.csv`
- `data/psibelius_relaxation_plan/tasks/*.json`

The mixed graph layer is currently component-enriched residue/context graphing:
standard residues, modified residues such as oxidized cysteine labels, metals,
ligands, glycans, waters, and hypothetical perturbation nodes are typed and
given chemical metadata. Full atom-level force-field graphs are the next
physics refinement before real minimization or MD execution.

## OpenMM Experimental Smoke Runs

OpenMM is kept as an optional physics layer because it is heavier than the
geometry/context preprocessing stack:

```powershell
python -m pip install -r requirements-openmm.txt
python -m openmm.testInstallation
```

Expand experimental PDB/mmCIF coverage for the human fold-switch candidates:

```powershell
python -m protein_ensemble.proteome.resolve_structures `
  --hits-csv .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --out-dir .\data\human_candidate_structures_experimental_expanded `
  --mmcif-dir .\data\mmcif `
  --skip-alphafold `
  --experimental `
  --download-experimental `
  --max-pdb-per-candidate 5
```

Build context features on those experimental structures:

```powershell
python -m protein_ensemble.proteome.candidate_context `
  --structure-manifest .\data\human_candidate_structures_experimental_expanded\candidate_structure_manifest.csv `
  --out-dir .\data\human_candidate_context_experimental_expanded
```

Plan protein-only OpenMM smoke jobs. This strips partner chains, ligands,
waters, ions/metals, and nonstandard chemistry for the first runnable
minimization/short-MD pass, while flagging entries that need full context
parameterization later:

```powershell
python -m protein_ensemble.simulation.openmm_prep `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --case-study-manifest .\data\psibelius_case_studies\case_study_manifest.csv `
  --out-dir .\data\openmm_jobs_experimental_expanded `
  --prepare-pdbs `
  --steps 500
```

Run a single XCL1 smoke job:

```powershell
python -m protein_ensemble.simulation.openmm_prep `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --case-study-manifest .\data\psibelius_case_studies\case_study_manifest.csv `
  --out-dir .\data\openmm_jobs_xcl1 `
  --gene-name XCL1 `
  --prepare-pdbs `
  --steps 100

python -m protein_ensemble.simulation.run_openmm_job `
  .\data\openmm_jobs_xcl1\jobs\P47992_41_114_experimental_pdb_1J8I_A_protein_smoke.json `
  --steps 100 `
  --minimize-iterations 100 `
  --report-interval 25
```

Important outputs:

- `data/openmm_jobs_experimental_expanded/openmm_job_manifest.csv`
- `data/openmm_jobs_experimental_expanded/jobs/*.json`
- `data/openmm_jobs_experimental_expanded/prepared_pdb/*.pdb`
- `data/openmm_jobs_xcl1/runs/*/minimized.pdb`
- `data/openmm_jobs_xcl1/runs/*/trajectory.pdb`
- `data/openmm_jobs_xcl1/runs/*/openmm_run_summary.json`

This is not yet full biological-context MD. Zinc, COS/oxidized cysteine,
ligands, crystallographic waters, and partner-chain interfaces need explicit
force-field templates and/or parameterization before they should be simulated
as physical context rather than stripped context.

## Multi-View Chunk Registry

Build overlapping chunks across the local PISCES geometry corpus and the
experimental-priority human candidate contexts. This is intentionally
multi-view: the same residue can appear in sequence windows, torsion-defined
secondary-structure segments, hydrogen-bond motifs, beta-sheet pairs,
cysteine-pair candidates, interface segments, metal/hetero context segments,
and dense-packing chunks.

Dense registry, including one chunk per backbone hydrogen-bond proxy:

```powershell
python -m protein_ensemble.chunking.registry `
  --pisces-manifest .\data\processed\manifest.jsonl `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --context-features .\data\human_candidate_context_experimental_expanded\residue_context_features.csv `
  --out-dir .\data\psibelius_chunks_experimental_priority `
  --sequence-window 24 `
  --sequence-stride 12
```

Lighter registry for faster embedding/model experiments:

```powershell
python -m protein_ensemble.chunking.registry `
  --pisces-manifest .\data\processed\manifest.jsonl `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --context-features .\data\human_candidate_context_experimental_expanded\residue_context_features.csv `
  --out-dir .\data\psibelius_chunks_experimental_priority_lite `
  --sequence-window 24 `
  --sequence-stride 12 `
  --skip-hbond-motifs
```

Important outputs:

- `chunk_registry.csv`: one row per chunk/view.
- `chunk_residues.csv`: residue membership, torsion basin, role, and context flags.
- `chunk_edges.csv`: hydrogen-bond, beta-turn, beta-sheet, and cysteine-pair proxy edges.
- `chunk_summary.csv`: counts by source dataset and chunk type.
- `run_metadata.json`: input and size summary.

Current full run:

- `3,220` records chunked: `3,051` local PISCES geometry records and `169`
  human experimental context records.
- Dense output: `1,105,748` chunks.
- Lite output: `515,161` chunks.

This registry is the substrate for separate Ramapaths. A chunk can support a
fast statistical/context-imprint Ramapath (`ganesha`) and, when hydrogen bonds,
interfaces, metals, ligands, dense packing, or cysteine-pair candidates are
involved, an explicit-physics validation path (`murugan_candidate`).

## Chunk Coupling Graph

Chunks are local explanations, not independent proteins. The coupling graph
turns chunk registry rows into a higher-order graph where chunk nodes are
connected by overlap, sequence proximity, physical proxy edges, context imprint
co-occurrence, and possible competing secondary-state explanations.

Build the coupling graph from the lite registry:

```powershell
python -m protein_ensemble.chunking.coupling `
  --chunk-registry .\data\psibelius_chunks_experimental_priority_lite\chunk_registry.csv `
  --chunk-edges .\data\psibelius_chunks_experimental_priority_lite\chunk_edges.csv `
  --out-dir .\data\psibelius_chunk_couplings_lite `
  --max-edges-per-chunk 12
```

Important outputs:

- `chunk_coupling_nodes.csv`: chunk nodes with local role classes.
- `chunk_coupling_edges.csv`: capped pairwise coupling evidence.
- `chunk_coupling_summary.csv`: relation counts by source dataset.
- `run_metadata.json`: graph size and threshold settings.

Coupling relation labels include:

- `context_imprint_bias_candidate`
- `stabilizing_physical_constraint`
- `shared_local_state_constraint`
- `neighbor_state_coupling`
- `competing_local_explanations`

Current lite coupling run:

- `515,161` chunk nodes.
- `2,705,256` capped coupling edges.
- Human experimental contexts contribute interface/hetero/metal/zinc imprint
  edges, while PISCES contributes most generic secondary-structure and
  physical-geometry coupling.

This is the first graph-shaped version of the hierarchy:

```text
local chunks -> chunk coupling graph -> global coexistence checks
```

## Chunk Propagation Layer

The propagation layer treats fold switching as a local nucleation and cascade
problem rather than a simultaneous whole-protein event. It combines residue
transition data, chunk states, context imprints, and the chunk coupling graph
to infer:

- likely nucleation chunks
- directed chunk influence edges
- simplified graph-based propagation cascades
- chunk-level Ramapath propagation maps
- context-sensitive cascade changes

Run XCL1 only:

```powershell
python -m protein_ensemble.chunking.propagation `
  --coupling-nodes .\data\psibelius_chunk_couplings_lite\chunk_coupling_nodes.csv `
  --coupling-edges .\data\psibelius_chunk_couplings_lite\chunk_coupling_edges.csv `
  --chunk-residues .\data\psibelius_chunks_experimental_priority_lite\chunk_residues.csv `
  --transition-comparisons .\data\human_candidate_context_experimental_expanded\context_source_comparisons.csv `
  --out-dir .\data\psibelius_chunk_propagation_xcl1 `
  --accession P47992 `
  --top-nucleation 5 `
  --max-steps 24
```

Run all current human experimental candidate state pairs:

```powershell
python -m protein_ensemble.chunking.propagation `
  --coupling-nodes .\data\psibelius_chunk_couplings_lite\chunk_coupling_nodes.csv `
  --coupling-edges .\data\psibelius_chunk_couplings_lite\chunk_coupling_edges.csv `
  --chunk-residues .\data\psibelius_chunks_experimental_priority_lite\chunk_residues.csv `
  --transition-comparisons .\data\human_candidate_context_experimental_expanded\context_source_comparisons.csv `
  --out-dir .\data\psibelius_chunk_propagation `
  --top-nucleation 5 `
  --max-steps 24
```

Important outputs:

- `nucleation_chunks.csv`: top chunks likely to initiate each state-pair transition.
- `fold_switch_cascades.csv`: best inferred cascade per state pair.
- `propagation_graphs/*_directed_edges.csv`: directed chunk influence graphs.
- `ramapath_propagation_maps/*_ramapath_map.csv`: activation order, cumulative
  affected residues, torsion displacement, context change, and endpoint basin.
- `context_perturbation_analysis.csv`: graph-only cascade changes under
  interface/ligand/metal/water-imprint perturbations.
- `basin_occupancy_estimates.csv`: coarse graph-statistical basin probabilities,
  not MD free energies.
- `propagation_diagrams/*.txt`: quick text diagrams for manual inspection.

Current full run:

- `303` human experimental state pairs processed.
- `1,515` nucleation rows written.
- `303` directed propagation graphs.
- `303` chunk-level Ramapath propagation maps.

This layer performs no MD. It is a Ganesha-mode propagation engine: fast,
statistical, and graph-based. Murugan-mode OpenMM validation should be reserved
for selected cascades whose context, chemistry, or switchability score makes
them worth explicit physics follow-up.

## Propagation-To-Ensemble Adapter

The ensemble adapter connects the graph propagation layer to the first
sequence-to-ensemble interface. It consumes propagation artifacts and returns
ranked torsion-basin representatives for each sequence/context/state-pair
record. This is still Ganesha mode: no MD, no MSA, and no atomistic backbone
generation yet.

Run XCL1 only:

```powershell
python -m protein_ensemble.ensemble.propagation_ensemble `
  --propagation-dir .\data\psibelius_chunk_propagation_xcl1 `
  --out-dir .\data\psibelius_ensemble_demo_xcl1 `
  --proteome-hits .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --case-study-manifest .\data\psibelius_case_studies\case_study_manifest.csv `
  --max-basins-per-pair 4
```

Run the full current human experimental propagation set:

```powershell
python -m protein_ensemble.ensemble.propagation_ensemble `
  --propagation-dir .\data\psibelius_chunk_propagation `
  --out-dir .\data\psibelius_ensemble_demo `
  --proteome-hits .\data\proteome_search_full\human_proteome_foldswitch_hits.csv `
  --case-study-manifest .\data\psibelius_case_studies\case_study_manifest.csv `
  --max-basins-per-pair 4
```

Important outputs:

- `propagation_summary.csv`: one row per state pair with top nucleation chunk,
  propagation order, strongest context trigger, likely basin transition,
  confidence, and switch/candidate label.
- `basin_candidates.csv`: ranked basin candidates A/B/C/D for each transition.
- `ensemble_candidates.csv`: sequence/context to ranked ensemble interface.
- `transition_sensitive_sites.csv`: nucleation, propagation, boundary, context,
  and Ramachandran-sensitive residue annotations.
- `demo_set/demo_manifest.csv`: small visible demo set with XCL1, strong,
  moderate, and weak/control-like examples.
- `demo_set/*.txt`: compact per-protein ensemble summaries.

Current full run:

- `303` propagation summaries.
- `1,172` basin/ensemble candidates.
- `35,773` transition-sensitive site annotations.
- `11` demo records.

The ensemble rows preserve the rule:

```text
common/dominant basin first
alternate propagated basin second
intermediate and weak tail basins later
```

The current candidates are `torsion_basin_representative_only`. The next
missing piece is a torsion-path-to-backbone sampler that converts these basin
representatives into coordinate-bearing ensemble members.

## Torsion-Path Backbone Sampler

The sampler is the first coordinate-bearing Psibelius ensemble layer. It turns
ranked basin candidates into full-chain torsion paths, reconstructs idealized
`N`, `CA`, `C`, and `O` backbone coordinates, validates basic geometry, and
exports PDB structures. It remains Ganesha mode: no OpenMM, no MD, no MSA, no
AlphaFold, no ESMFold, and no sidechain reconstruction.

Run XCL1 only:

```powershell
python -m protein_ensemble.ensemble.torsion_path_sampler `
  --ensemble-candidates .\data\psibelius_ensemble_demo_xcl1\ensemble_candidates.csv `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --out-dir .\data\psibelius_torsion_sampler_xcl1 `
  --max-plot-groups 12
```

Run the full current ensemble demo:

```powershell
python -m protein_ensemble.ensemble.torsion_path_sampler `
  --ensemble-candidates .\data\psibelius_ensemble_demo\ensemble_candidates.csv `
  --context-manifest .\data\human_candidate_context_experimental_expanded\candidate_context_manifest.csv `
  --out-dir .\data\psibelius_torsion_sampler `
  --max-plot-groups 30
```

Important outputs:

- `torsion_paths.csv`: expanded `phi`, `psi`, and `omega` per residue.
- `generated_structures.csv`: one row per exported ensemble member.
- `geometry_validation.csv`: bond, angle, clash, and Ramachandran checks.
- `ensemble_diversity.csv`: pairwise CA RMSD, contact similarity, and a simple
  TM-score-like proxy.
- `ensemble_structures/<protein_id>/<state_pair>/basin_*.pdb`: reconstructed
  backbone PDBs.
- `ensemble_structures/<protein_id>/<state_pair>/basin_*.npz`: coordinates,
  torsions, torsion sin/cos, residue frames, and metadata.
- `figures/`: backbone overlays, Ramapath overlays, and diversity heatmaps.
- `run_metadata.json`: compact count summary for the run.

Current XCL1 run:

- `39` reconstructed structures.
- `2,886` residue-level torsion path rows.
- `57` diversity comparisons.
- `30` figures.

Current full run:

- `1,172` reconstructed structures.
- `99,275` residue-level torsion path rows.
- `1,700` diversity comparisons.
- `90` figures.

All current structures pass the ideal bond and angle geometry checks. Steric
checks are stricter: `439` of the `1,172` full-run structures are steric-clean,
while the rest are explicitly flagged for filtering, rejection, or later
Murugan-mode refinement. This is expected for the first deterministic
torsion-path sampler because it produces basin representatives, not relaxed
atomistic structures.

## Physics Filter And Local Refinement

The physics refinement layer gates coordinate-bearing ensemble members by
steric plausibility, then applies a conservative local torsion-nudge repair to
mild clashers. It preserves the Ganesha path: no OpenMM, no MD, no MSA, no
AlphaFold, no ESMFold, and no sidechains.

Run XCL1 only:

```powershell
python -m protein_ensemble.ensemble.physics_refinement `
  --sampler-dir .\data\psibelius_torsion_sampler_xcl1 `
  --out-dir .\data\psibelius_physics_refinement_xcl1 `
  --max-plot-groups 12
```

Run the full current torsion-sampler output:

```powershell
python -m protein_ensemble.ensemble.physics_refinement `
  --sampler-dir .\data\psibelius_torsion_sampler `
  --out-dir .\data\psibelius_physics_refinement `
  --max-plot-groups 30
```

Important outputs:

- `ensemble_acceptance.csv`: per-candidate acceptance status, clash counts,
  severity, clean fraction, reasons, and output paths.
- `refinement_metrics.csv`: pre/post clash metrics, torsion displacement,
  Ramachandran stability, contact stability, and basin-retention score.
- `accepted_ensemble.csv`: accepted ensemble members only, preserving basin
  rank order from dominant to alternate/intermediate/tail.
- `accepted_diversity.csv`: pairwise CA RMSD, contact similarity, and
  TM-score-like proxy across accepted structures only.
- `refined_structures/`: every candidate after the local refinement pass.
- `accepted_structures/`: final accepted PDB/NPZ structures.
- `acceptance_summary.csv` and `basin_acceptance_summary.csv`: acceptance and
  refinement rates by protein and basin.
- `figures/`: clash heatmaps, pre/post overlays, accepted diversity plots, and
  accepted-vs-rejected basin summaries.

Current XCL1 run:

- `24` accepted of `39` structures.
- `5` mild clashers refined successfully.
- Final statuses: `24` accepted clean, `15` rejected clashing.

Current full run:

- `557` accepted of `1,172` structures.
- `118` mild clashers attempted; `117` improved while retaining basin identity.
- Final statuses: `508` accepted clean, `49` accepted but still marked as
  needing refinement, `615` rejected clashing.
- Accepted diversity table: `634` pairwise comparisons.

The current full ensemble includes XCL1 and SNCA/2N0A-linked records. RfaH,
5K5G, and 2OUG are available in the fold-switcher benchmark data, but they do
not yet have coordinate-bearing ensemble-sampler records in
`data/psibelius_torsion_sampler`; run them through the propagation-to-ensemble
and torsion-path sampler steps before applying this refinement gate.

## PEG Front-Door Inference Prototype

The PEG front door is the first single-entry sequence-to-ranked-ensemble
workflow. It accepts a raw sequence or FASTA plus a context preset, then returns
a ranked set of accepted backbone structures with basin labels, diversity
metrics, context scores, and refinement status.

Two modes are currently supported:

- `known_case_match`: if the sequence or a domain-length subsequence matches a
  cached Psibelius accepted ensemble, PEG copies and reranks those accepted
  structures under the requested context.
- `front_door_heuristic_fallback`: for a new sequence, PEG builds overlapping
  chunks, creates deterministic context-biased torsion basins, reconstructs
  backbones, runs the physics filter/refinement gate, and exports the accepted
  ranked ensemble. This is a prototype fallback, not a trained folding model.

Available context presets include:

```text
default_cellular
human_body_serum
extracellular
acidic_endosomal
tumor_microenvironment_like
membrane_like
stable_soluble_antibody
antibody_antigen_facing
antigen_bound
acidic_endosomal_recycling
tumor_like_extracellular
high_ph_engineering_test
crowded_protein_rich
custom
```

Run a raw-sequence inference:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --sequence ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY `
  --context-preset extracellular `
  --out-dir .\data\peg_frontdoor_smoke `
  --num-candidates 4 `
  --force-heuristic `
  --max-plot-groups 1
```

Run from FASTA with custom context settings:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --fasta .\my_sequence.fasta `
  --context-preset custom `
  --pH 6.4 `
  --ionic-strength-mM 165 `
  --metals Zn,Ca `
  --ligands ligand_or_buffer_name `
  --redox mixed_redox `
  --crowding high `
  --out-dir .\data\peg_frontdoor_custom `
  --num-candidates 8
```

Run the XCL1 multi-context demo:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --sequence PVSRIKTYTITEGSLRAVIFITKRGLKVCADPQATWVRDVVRSMDRKSNTRNNMIQTKPTGTQQSTNTAVTLTG `
  --demo-contexts default_cellular,extracellular,acidic_endosomal,antibody_antigen_facing,tumor_microenvironment_like `
  --out-dir .\data\peg_frontdoor_xcl1_context_demo `
  --num-candidates 6
```

Important outputs:

- `context_imprint.json`: resolved preset/custom context object.
- `chunk_plan.csv`: local overlapping chunk explanations for the query.
- `basin_candidates.csv`: source basin candidates used by the front door.
- `accepted_vs_rejected.csv`: refinement-gate status for available candidates.
- `ranked_ensemble.csv`: final user-facing ranked structures with basin,
  context, diversity, physical plausibility, refinement, and PEG rank scores.
- `ensemble_diversity.csv`: pairwise CA RMSD, contact similarity, and
  TM-score-like proxy across returned structures.
- `structures/rank_*.pdb` and `structures/rank_*.npz`: final ranked ensemble.
- `run_metadata.json`: mode, preset, count, and sequence summary.

Current smoke run:

- `4` ranked structures for a 40-residue raw sequence under `extracellular`.
- Mode: `front_door_heuristic_fallback`.

Current XCL1 context demo:

- `5` context presets.
- `6` ranked structures per context.
- `30` final PDB structures copied into context-specific output folders.
- Mode: `known_case_match`.

## Learned Fallback Basin Selector

The learned fallback selector upgrades the weakest front-door path. Instead of
choosing fallback basins by fixed hand-built order, it trains a small NumPy
ridge ranker from existing Psibelius generated/refined ensembles, context
presets, propagation summaries, transition-sensitive sites, and switchability
scores. It predicts basin scores only; coordinate generation still goes through
the same torsion sampler and physics refinement gate.

Train/evaluate the selector:

```powershell
python -m protein_ensemble.ensemble.basin_selector `
  --out-dir .\data\peg_basin_selector `
  --model-path .\data\peg_basin_selector\basin_ranker_model.json
```

Use the learned fallback for a new sequence:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --sequence ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY `
  --context-preset extracellular `
  --out-dir .\data\peg_frontdoor_learned_smoke `
  --num-candidates 4 `
  --fallback-mode learned `
  --basin-selector-model .\data\peg_basin_selector\basin_ranker_model.json `
  --max-plot-groups 1
```

Compare learned vs heuristic fallback across contexts:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --sequence ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY `
  --demo-contexts default_cellular,extracellular,acidic_endosomal,tumor_microenvironment_like,antibody_antigen_facing `
  --out-dir .\data\peg_frontdoor_learned_context_demo `
  --num-candidates 4 `
  --fallback-mode learned `
  --basin-selector-model .\data\peg_basin_selector\basin_ranker_model.json `
  --max-plot-groups 1
```

Fallback modes:

- `auto`: known-case match first; use learned fallback only if the model exists
  and is confident; otherwise use heuristic fallback.
- `heuristic`: known-case match first, then old deterministic fallback.
- `learned`: known-case match first, then learned fallback; if uncertainty is
  high, widen the candidate set instead of pretending certainty.

Current learned-selector training run:

- `15,236` context-augmented basin examples.
- `3,939` training/evaluation groups.
- Held-out learned top-1 basin agreement: `0.679`.
- Held-out heuristic top-1 basin agreement: `0.192`.
- Mean NDCG@5: `0.941`.

Current learned fallback smoke run:

- Output: `data/peg_frontdoor_learned_smoke`.
- Mode: `front_door_learned_fallback_uncertain_widened`.
- `4` ranked final PDB structures.
- The uncertainty gate widened candidate coverage because the top margin was
  small, which is the intended safe behavior for a novel raw sequence.

## Basin Occupancy Engine

The occupancy engine estimates `P(basin | sequence, context)` and compares
occupancy vectors across context presets. This is a probability/reporting layer,
not a coordinate generator. Coordinates still flow through PEG ranking,
torsion-path sampling, and physics refinement.

Train/evaluate the occupancy model:

```powershell
python -m protein_ensemble.ensemble.basin_occupancy `
  --train `
  --out-dir .\data\peg_basin_occupancy `
  --model-path .\data\peg_basin_occupancy\basin_occupancy_model.json
```

Run an occupancy-only report:

```powershell
python -m protein_ensemble.ensemble.basin_occupancy `
  --sequence PVSRIKTYTITEGSLRAVIFITKRGLKVCADPQATWVRDVVRSMDRKSNTRNNMIQTKPTGTQQSTNTAVTLTG `
  --contexts default_cellular,extracellular,acidic_endosomal,tumor_microenvironment_like,antibody_antigen_facing `
  --out-dir .\data\peg_basin_occupancy_xcl1 `
  --model-path .\data\peg_basin_occupancy\basin_occupancy_model.json
```

Run normal PEG inference plus occupancy reporting:

```powershell
python -m protein_ensemble.ensemble.peg_inference `
  --sequence PVSRIKTYTITEGSLRAVIFITKRGLKVCADPQATWVRDVVRSMDRKSNTRNNMIQTKPTGTQQSTNTAVTLTG `
  --context-preset extracellular `
  --out-dir .\data\peg_frontdoor_xcl1_with_occupancy `
  --num-candidates 6 `
  --fallback-mode learned `
  --basin-selector-model .\data\peg_basin_selector\basin_ranker_model.json `
  --report-occupancy `
  --occupancy-model .\data\peg_basin_occupancy\basin_occupancy_model.json `
  --occupancy-contexts default_cellular,extracellular,acidic_endosomal,tumor_microenvironment_like,antibody_antigen_facing
```

Important outputs:

- `basin_occupancy_summary.csv`: one row per context with basin A-E
  probabilities, dominant basin, alternate basin, uncertainty, calibration
  support, CSI, and shift explanation.
- `basin_occupancy_shifts.csv`: long-form context-to-reference basin deltas.
- `figures/basin_occupancy_by_context.png`: stacked occupancy bars.
- `figures/occupancy_delta_heatmap.png`: basin probability changes relative to
  the reference context.
- `figures/context_sensitivity_index.png`: per-context CSI plot.

Current occupancy model:

- `15,236` occupancy examples.
- `3,939` training/evaluation groups.
- Held-out top-basin agreement: `0.688`.
- Mean Jensen-Shannon divergence: `0.0792`.
- Mean Brier score: `0.0188`.

Current XCL1 occupancy report:

- Output: `data/peg_basin_occupancy_xcl1`.
- Reference context: `default_cellular`.
- Dominant basin: `B`.
- Max CSI: `0.025` under `extracellular`.
- Main shift explanation: oxidizing/interface/disulfide support increases, basin
  `B` rises by about `0.03`, and basin `C` drops by about `0.03`.

Current integrated PEG + occupancy run:

- Output: `data/peg_frontdoor_xcl1_with_occupancy`.
- `6` ranked PDB structures.
- `5` context occupancy rows.
- `3` occupancy figures.

Current fold-switcher occupancy demo set:

- Output: `data/peg_basin_occupancy_demo_set`.
- Includes `XCL1`, `RfaH`, `2N0A`, `5K5G`, `2OUG`, and `control_1B48A`.
- `6` per-protein occupancy tables.
- `18` occupancy figures.
- Summary: `data/peg_basin_occupancy_demo_set\demo_set_summary.csv`.

## PDBe Experimental Corpus Builder

The PDBe-backed corpus builder creates an experimental-only PEG supervision
set from mmCIF coordinates plus PDBe/SIFTS annotations. It downloads/parses
experimental PDB entries, maps residues to UniProt with SIFTS, adds Pfam/CATH/
SCOP and validation annotations when available, computes backbone torsions and
assembly context, then applies Psibelius-owned sequence-identity clustering.
PDBe supplies annotations; Psibelius performs the non-redundancy filtering.

Build a small seeded corpus:

```powershell
python -m protein_ensemble.corpus.pdbe_experimental `
  --pdb-id 1cbs `
  --pdb-id 1ubq `
  --pdb-id 2ptc `
  --pdb-id 4hhb `
  --pdb-id 1a3n `
  --out-dir .\data\pdbe_experimental_corpus `
  --cache-dir .\data\pdbe_cache `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --max-resolution 3.0
```

Equivalent script wrapper:

```powershell
python .\scripts\build_pdbe_experimental_corpus.py `
  --pdb-id 1cbs `
  --download
```

For a larger harvest, query experimental protein entries through RCSB Search
and annotate them with PDBe/SIFTS:

```powershell
python -m protein_ensemble.corpus.pdbe_experimental `
  --query-rcsb `
  --limit 500 `
  --out-dir .\data\pdbe_experimental_corpus `
  --cache-dir .\data\pdbe_cache `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --max-resolution 3.0 `
  --identity-threshold 0.30
```

Important outputs:

- `corpus_manifest.csv`: chain-level experimental metadata, SIFTS mapping,
  context richness, validation fraction, non-redundant cluster, and curriculum
  tags.
- `residue_annotations.csv`: residue-level PDBe/SIFTS mapping with UniProt
  residue numbers, Pfam/CATH/SCOP IDs, observed ratio, modified-residue flag,
  and validation outlier labels.
- `context_table.csv`: residue-level assembly context features from the same
  PEG context logic used for fold-switchers.
- `peg_context_manifest.csv`: training-pipeline-compatible context bridge.
- `nonredundant_clusters.csv`: Psibelius-owned sequence-identity clusters.
- `heldout_benchmark_manifest.csv`: fixed benchmark cases.
- `self_training_candidate_pool.csv`: experimental candidates eligible for
  pseudo-labeling.
- `peg_training_examples.csv`: A-E basin pseudo-supervision rows for the
  learned selector and occupancy model.

Current starter corpus:

- Output: `data/pdbe_experimental_corpus`.
- Seed PDBs: `1CBS`, `1UBQ`, `2PTC`, `4HHB`, `1A3N`.
- `12` successful chains.
- `6` non-redundant sequence clusters at identity threshold `0.30`.
- `1` held-out benchmark row.
- `3` self-training candidates.
- `150` PEG basin/context training examples.

## Psibelius Experimental Atlas

The Experimental Atlas is the scaled version of the PDBe corpus. It combines
curated hard seeds, explicit PDB IDs, optional RCSB experimental search results,
PDBe/SIFTS annotations, mmCIF geometry, biological assembly context, and
Psibelius-owned non-redundancy filtering into one larger training source.

Build the current atlas:

```powershell
python -m protein_ensemble.corpus.experimental_atlas `
  --seed-set hard `
  --pdb-id 101m `
  --pdb-id 102l `
  --pdb-id 102m `
  --pdb-id 103l `
  --pdb-id 103m `
  --pdb-id 104l `
  --pdb-id 104m `
  --pdb-id 105m `
  --pdb-id 106m `
  --pdb-id 107l `
  --pdb-id 107m `
  --pdb-id 108l `
  --pdb-id 108m `
  --pdb-id 109l `
  --pdb-id 109m `
  --out-dir .\data\psibelius_experimental_atlas `
  --cache-dir .\data\pdbe_cache `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --max-resolution 3.0
```

For the near-term 10k run:

```powershell
python -m protein_ensemble.corpus.experimental_atlas `
  --query-rcsb `
  --rcsb-limit 10000 `
  --seed-set starter `
  --seed-set hard `
  --out-dir .\data\psibelius_experimental_atlas `
  --cache-dir .\data\pdbe_cache `
  --mmcif-dir .\data\mmcif `
  --assembly-dir .\data\assemblies `
  --download `
  --max-resolution 3.0 `
  --identity-threshold 0.30
```

Atlas context panel:

- biological: `default_cellular`, `intracellular`, `extracellular`,
  `acidic_endosomal`, `lysosomal`, `membrane_like`
- antibody: `human_body_serum`, `antigen_free`, `antigen_bound`,
  `tumor_like_extracellular`
- ecological: `thermophile_like`, `halophile_like`, `acidophile_like`,
  `deep_sea_like`

These are context imprints for ranking and occupancy, not explicit MD
temperatures, salinities, or pressures.

Current atlas:

- Output: `data/psibelius_experimental_atlas`.
- `62` successful chains.
- `34` non-redundant clusters.
- `23` held-out benchmark rows.
- `3` self-training candidates.
- `2,380` PEG basin/context training examples.
- `1` seed skipped by the current `3.0 Angstrom` filter: `6C6S` at `3.7 Angstrom`.
- Scale plan: `data/psibelius_experimental_atlas\atlas_scale_plan.json`.

## PEG Tier 1-3 Data Expansion Program

The data expansion program organizes PEG supervision into three experimental
tiers:

- Tier 1: experimental structural atlas, mmCIF-first, with PDB metadata,
  PDBe/SIFTS annotation hooks, PISCES-style filtered views, and PEG geometry
  records when requested.
- Tier 2: context transition atlas for apo/holo, metal-bound/free,
  antigen-free/bound, and assembly-state transitions.
- Tier 3: switching/metamorphic atlas v2, preserving known switchers and adding
  NMR/alternate-conformer evidence when available.

Smoke build against the local mmCIF cache:

```powershell
python -m protein_ensemble.corpus.data_expansion `
  --tier all `
  --mmcif-dir .\data\mmcif `
  --index-limit 75 `
  --transition-limit 250
```

Start or resume a full-PDB metadata index shard:

```powershell
python -m protein_ensemble.corpus.data_expansion `
  --tier tier1 `
  --mmcif-dir .\data\mmcif `
  --experimental-atlas-dir .\data\psibelius_experimental_atlas_v2 `
  --index-limit 5000 `
  --index-offset 0
```

Increase `--index-offset` by the previous shard size for the next shard and add
`--append-index` to accumulate shards into the same index:

```powershell
python -m protein_ensemble.corpus.data_expansion `
  --tier tier1 `
  --mmcif-dir .\data\mmcif `
  --experimental-atlas-dir .\data\psibelius_experimental_atlas_v2 `
  --index-limit 5000 `
  --index-offset 5000 `
  --append-index
```

The indexer ignores the accidental `data/mmcif/~` duplicate folder and prefers
the official divided `.cif.gz` archive over older flat `.cif` duplicates.

Equivalent script wrapper:

```powershell
python .\scripts\build_peg_data_expansion.py `
  --tier all `
  --mmcif-dir .\data\mmcif
```

The full PDB mirror command is written, not executed automatically:

```powershell
Get-Content .\data\pdb\index\download_full_pdb_mmcif.txt
```

To actually mirror the full archive, run the emitted `rsync` command from a
shell with `rsync` available. The default destination is `data/pdb/mmcif`.

Main outputs:

- `data/pdb/index/pdb_metadata_index.csv`
- `data/pdb/index/core_atlas_view.csv`
- `data/pdb/index/expanded_atlas_view.csv`
- `data/pdb/index/context_atlas_view.csv`
- `data/psibelius_context_transition_atlas/transition_records.csv`
- `data/psibelius_context_transition_atlas/transition_training_examples.csv`
- `data/psibelius_switching_atlas_v2/switching_atlas_manifest.csv`
- `data/psibelius_master_atlas/master_manifest.csv`
- `data/psibelius_master_atlas/master_training_examples.csv`

Current full-archive check:

- Local divided archive: `254,587` compressed mmCIF files, matching the remote
  rsync dry-run count.
- First Tier 1 shard indexed `5,000` full-archive entries.
- Filtered views from that shard: `1,988` core, `4,219` expanded, `4,677`
  context-rich rows.
- Tier 2 mined `6` context transitions.
- Tier 3 v2 wrote `250` switching/metamorphic rows with `18`
  NMR/alternate-conformer additions.
- Master atlas: `318` rows and `4,720` training examples.

## Basin Space And Context Atlas

Before large-scale retraining, PEG now builds a basin/context supervision layer
that asks two questions first:

- What counts as a distinct conformational basin?
- Which context features shift occupancy between basins?

Build from the full PDB metadata index:

```powershell
python -m protein_ensemble.corpus.basin_context_atlas `
  --metadata-index .\data\pdb\index\pdb_metadata_index.csv `
  --max-distance-pairs 10000
```

Equivalent wrapper:

```powershell
python .\scripts\build_basin_context_atlas.py `
  --metadata-index .\data\pdb\index\pdb_metadata_index.csv
```

Main outputs:

- `data/psibelius_basin_space/basin_space_manifest.csv`
- `data/psibelius_basin_space/basin_clusters.csv`
- `data/psibelius_basin_space/basin_distance_components.csv`
- `data/psibelius_basin_space/basin_diversity_metrics.csv`
- `data/psibelius_context_atlas/context_atlas_manifest.csv`
- `data/psibelius_context_atlas/context_fingerprints.csv`
- `data/psibelius_context_atlas/context_transition_manifest.csv`
- `data/psibelius_basin_shift_dataset/basin_shift_training_examples.csv`
- `data/psibelius_basin_shift_dataset/counterfactual_basin_shift_examples.csv`
- `data/peg_context_landscape_benchmark/benchmark_upgrade_manifest.csv`

Basin distance currently stores separate components:

- TM-difference proxy
- Ramapath difference placeholder
- secondary-structure difference placeholder
- contact-map/context-contact proxy
- context difference

The weights live in
`data/psibelius_basin_space/basin_distance_weights.json` and are intentionally
not hardcoded as permanent science.

Current full-index basin/context build:

- `249,349` protein-containing structures.
- `9,288` initial metadata/context basin clusters.
- `10,000` representative basin-distance component rows.
- `249,349` context atlas rows.
- `30` context-to-occupancy shift rows from current transition pairs.
- `80` counterfactual basin-shift rows.

This is a basin/context foundation, not final geometry supervision. Coordinate
derived torsions, secondary structure, contact maps, residue graphs, chunk
graphs, context graphs, and TM comparisons should replace the metadata
placeholders as geometry shards are generated.

## Geometry Shard Atlas

The Geometry Shard Atlas starts separating reusable local geometry generators
from whole-protein basin labels. It extracts overlapping local regions from
processed coordinate records, then joins those coordinate-derived shards with
the full basin/context atlas so PEG can test:

```text
Context -> Geometry Generator Shift -> Basin Occupancy Shift
```

Build a smoke shard atlas:

```powershell
python -m protein_ensemble.corpus.geometry_shards `
  --geometry-limit 50 `
  --metadata-limit 5000 `
  --out-dir .\data\psibelius_geometry_shards_smoke
```

Build the current first-pass atlas:

```powershell
python -m protein_ensemble.corpus.geometry_shards `
  --geometry-limit 500 `
  --metadata-limit 0
```

Equivalent wrapper:

```powershell
python .\scripts\build_geometry_shards.py `
  --geometry-limit 500 `
  --metadata-limit 0
```

Main outputs:

- `data/psibelius_geometry_shards/geometry_shards.csv`
- `data/psibelius_geometry_shards/geometry_generator_clusters.csv`
- `data/psibelius_geometry_shards/geometry_group_statistics.csv`
- `data/psibelius_geometry_shards/shard_transition_atlas.csv`
- `data/psibelius_geometry_shards/context_generator_shift_table.csv`
- `data/psibelius_geometry_shards/geometry_shard_benchmark.csv`
- `data/psibelius_geometry_shards/source_provenance.csv`

Current first-pass shard build:

- `389,931` total shards.
- `140,582` coordinate-backed shards from processed geometry records.
- `249,349` metadata/context shards from the full experimental basin/context
  atlas.
- `11,050` candidate geometry-generator clusters.
- `1,440` recurring finite-group candidates.
- Current dominant coordinate generators include backbone H-bond, turn/closure,
  beta-sheet pairing, helix propagation, loop-boundary, and disulfide-lock
  candidate motifs.

This layer is still a discovery atlas. The metadata/context shards keep the
full PDB context visible while full coordinate records are generated; they
should progressively be replaced by real torsion, secondary-structure, contact,
chunk, and context-graph shards.

## Geometry Generator Compression

Compress the raw generator atlas into reusable geometry families and quantify
how much structure space the top generators explain:

```powershell
python -m protein_ensemble.corpus.generator_compression
```

Equivalent wrapper:

```powershell
python .\scripts\build_generator_compression.py
```

Main outputs:

- `data/psibelius_generator_compression/generator_coverage_curves.csv`
- `data/psibelius_generator_compression/generator_family_statistics.csv`
- `data/psibelius_generator_compression/generator_taxonomy.csv`
- `data/psibelius_generator_compression/generator_prototypes.csv`
- `data/psibelius_generator_compression/context_generator_shift_table.csv`
- `data/psibelius_generator_compression/generator_transition_atlas.csv`
- `data/psibelius_generator_compression/generator_compression_report.md`

Current compression build:

- `11,040` raw generators.
- `22` high-level geometry families.
- `98` subfamilies.
- `389,931` shards represented.
- Top `10` generators explain `23.3%` of shards.
- Top `50` explain `43.5%`.
- Top `100` explain `54.7%`.
- Top `500` explain `81.5%`.
- Top `1,000` explain `89.5%`.

The compressed hierarchy is lossless at the shard-assignment level: every raw
generator maps to one subfamily and one family. Learned occupancy/CSI/basin-swap
benchmarking against the compressed representation is still a future retraining
step.

## Generator Family Retraining

Retrain PEG occupancy on the compressed generator hierarchy:

```powershell
python -m protein_ensemble.ensemble.generator_family_training
```

Equivalent wrapper:

```powershell
python .\scripts\run_generator_family_training.py
```

Main outputs:

- `data/peg_generator_family_training/generator_family_training_examples.csv`
- `data/peg_generator_family_training/generator_family_occupancy_model.json`
- `data/peg_generator_family_training/generator_family_transition_atlas.csv`
- `data/peg_generator_family_training/compressed_hierarchy_benchmark.csv`
- `data/peg_generator_family_training/raw_vs_compressed_hierarchy_comparison.csv`
- `data/peg_generator_family_training/family_level_context_attribution.csv`
- `data/peg_generator_family_training/family_level_occupancy_report.md`

Current family retraining build:

- `26,450` family-level training examples.
- Full compressed schema: `22` families and `98` subfamilies.
- Held-out benchmark groups: `1,192`.
- Top-basin agreement improved from `0.483` to `0.719`.
- Basin-swap rate improved from `0.517` to `0.281`.
- CSI absolute error improved from `0.121` to `0.118`.
- Calibration did not improve: mean JS divergence moved from `0.0560` to
  `0.0704`, and Brier score from `0.0141` to `0.0152`.

Because calibration worsened, the family model is not yet the PEG front-door
default. It is a strong interpretability/ranking layer, but the current default
occupancy path remains the calibrated curriculum model until the family model
clears both ranking and calibration gates.

## Generator Family Calibration And Fusion

Calibrate the generator-family model and fuse it conservatively with the current
occupancy model:

```powershell
python -m protein_ensemble.ensemble.generator_family_fusion
```

Equivalent wrapper:

```powershell
python .\scripts\run_generator_family_fusion.py
```

Main outputs:

- `data/peg_generator_family_fusion/calibrated_generator_family_fusion_model.json`
- `data/peg_generator_family_fusion/calibration_diagnostics.csv`
- `data/peg_generator_family_fusion/context_specific_calibration.csv`
- `data/peg_generator_family_fusion/calibrated_fusion_benchmark.csv`
- `data/peg_generator_family_fusion/raw_family_fusion_comparison.csv`
- `data/peg_generator_family_fusion/family_fusion_interpretability.csv`
- `data/peg_generator_family_fusion/fusion_decision_policy.json`
- `data/peg_generator_family_fusion/calibration_diagnostics_report.md`

Current fusion evaluation:

- Held-out groups: `1,192`.
- Raw top-basin agreement: `0.483`.
- Family top-basin agreement: `0.719`.
- Calibrated fusion top-basin agreement: `0.577`.
- Raw JS/Brier: `0.0560` / `0.0141`.
- Family JS/Brier: `0.0704` / `0.0152`.
- Fusion JS/Brier: `0.0579` / `0.0137`.
- Fusion improves Brier, top-basin agreement, basin-swap rate, rank
  displacement, CSI error, and basin-swap prediction agreement relative to the
  raw occupancy model.

The fusion layer is marked
`eligible_for_optional_family_aware_fusion_not_default`. The PEG front door is
not changed yet. The safe policy is to use fusion only when category-specific
calibration guards pass; otherwise fall back to the current occupancy model and
widen candidate basins for novel contexts.

## Same-Sequence Context Explorer

The same-sequence context explorer asks whether an identical processed sequence
occupies different geometry shards, generator families, and basins under
different context imprints. It is an optional retrieval and interpretation
layer; it does not replace the PEG front door or change the calibrated
occupancy default.

Run the explorer from the current generator-family and fusion artifacts:

```powershell
python -m protein_ensemble.corpus.same_sequence_context
```

Equivalent wrapper:

```powershell
python .\scripts\build_same_sequence_context_explorer.py
```

Main outputs:

- `data/peg_same_sequence_context_explorer/same_sequence_shard_manifest.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_shard_pairs.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_context_differences.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_shard_graph.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_shard_graph_edges.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_shard_graph_summary.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_retrieval_index.csv`
- `data/peg_same_sequence_context_explorer/same_sequence_group_reports.csv`
- `data/peg_same_sequence_context_explorer/reports/*.md`

Current explorer build:

- `1,192` same-sequence shard/context nodes.
- `55` exact-sequence groups with at least two observations.
- `21,505` same-sequence transition edges.
- `10,513` edges flagged as likely meaningful context shifts.
- `69` retrieval index rows for exact sequence, UniProt/segment, and sequence
  sketch lookup.
- `51` human-readable group reports.

The edge table records inter-chain, intra-chain, ligand, metal, water,
interface, assembly, pH-like, and redox-like context deltas alongside shard,
family, subfamily, basin, contact-map, secondary-structure, Ramapath, and
occupancy shifts. Foldseek can still be used later as a retrieval accelerator,
but final interpretation stays PEG-specific.

## Same-Sequence Context-Shift Supervision

The context-shift supervision layer turns same-sequence shard transitions into
training labels for PEG. It classifies each transition as likely meaningful,
ambiguous, weak/redundant, or likely artifact, then trains a small transparent
model that predicts transition significance from context and geometry deltas.

Run it after the same-sequence context explorer:

```powershell
python -m protein_ensemble.ensemble.same_sequence_shift_supervision
```

Equivalent wrapper:

```powershell
python .\scripts\run_same_sequence_shift_supervision.py
```

Main outputs:

- `data/peg_same_sequence_context_shift_supervision/same_sequence_context_shift_labels.csv`
- `data/peg_same_sequence_context_shift_supervision/same_sequence_transition_significance_model.json`
- `data/peg_same_sequence_context_shift_supervision/same_sequence_shift_attribution.csv`
- `data/peg_same_sequence_context_shift_supervision/same_sequence_shift_benchmark.csv`
- `data/peg_same_sequence_context_shift_supervision/same_sequence_shift_report.md`

Current supervision build:

- `21,505` transition labels.
- `4,941` likely meaningful context shifts.
- `15,361` ambiguous shifts.
- `1,203` weak/redundant shifts.
- Held-out significance classification accuracy: `0.958`.
- Held-out meaningful precision/recall: `0.975` / `1.000`.
- Overall basin-swap prediction accuracy: `0.604`.

The exported `context_shift_prior` is intended as an optional signal for
generator-family fusion, basin occupancy, and context attribution. It does not
replace calibrated occupancy probabilities and does not change the PEG front
door.

## Generator Family Shift-Prior Fusion

The shift-prior fusion layer integrates `context_shift_prior` and
`recommended_fusion_action` into the internal generator-family and occupancy
fusion path. It remains an internal policy layer: the PEG front door is not
changed.

Run it after the same-sequence shift supervision build:

```powershell
python -m protein_ensemble.ensemble.generator_family_shift_fusion
```

Equivalent wrapper:

```powershell
python .\scripts\run_generator_family_shift_fusion.py
```

Main outputs:

- `data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv`
- `data/peg_generator_family_shift_fusion/fused_generator_family_scores.csv`
- `data/peg_generator_family_shift_fusion/shift_attribution.csv`
- `data/peg_generator_family_shift_fusion/shift_prior_benchmark.csv`
- `data/peg_generator_family_shift_fusion/fusion_decision_policy.json`
- `data/peg_generator_family_shift_fusion/shift_prior_interpretability.md`
- `data/peg_generator_family_shift_fusion/generator_family_shift_fusion_model.json`

Current shift-prior fusion build:

- `1,192` benchmark rows.
- `21,505` context-shift labels consumed.
- `5,880` shift-attribution rows.
- Selected weights: shift prior `0.12`, family shift `0.02`, full fusion
  `0.14`.
- Current calibrated fusion top-1 / JS / Brier: `0.577` / `0.0579` /
  `0.01366`.
- Full shift-prior fusion top-1 / JS / Brier: `0.592` / `0.05813` /
  `0.01362`.
- Fold-switcher-or-switching top-1 improved from `0.897` to `0.926`.
- Context-shift agreement improved from `0.588` to `0.614`.

The policy supports `use_shift_prior`, `ignore_shift_prior`,
`widen_candidate_basins`, and `conservative_mode`. Calibration guards keep the
current calibrated fusion or raw occupancy as anchors when the shift prior is
uncertain or undercalibrated.

## Context-Aware Fusion Routing

The routing layer decides which internal fusion mode to trust for each
sequence/context row. It is a policy layer, not a new front door: PEG still
accepts sequence plus context and returns a ranked ensemble.

Run it after the shift-prior fusion build:

```powershell
python -m protein_ensemble.ensemble.fusion_routing
```

Equivalent wrapper:

```powershell
python .\scripts\run_fusion_routing.py
```

Main outputs:

- `data/peg_fusion_routing/fusion_routing_decisions.csv`
- `data/peg_fusion_routing/fusion_routing_features.csv`
- `data/peg_fusion_routing/fusion_routing_benchmark.csv`
- `data/peg_fusion_routing/fusion_routing_policy.json`
- `data/peg_fusion_routing/fusion_routing_report.md`

Current routing build:

- `1,192` routing decisions.
- Mode mix: `775` full fusion, `416` family fusion, `1` conservative mode.
- Routed top-1/top-2/top-3: `0.594` / `0.957` / `0.988`.
- Routed JS/Brier: `0.05807` / `0.01361`.
- Full fusion JS/Brier: `0.05813` / `0.01362`.
- Fold-switcher-or-switching top-1 remains `0.926`.

The policy uses occupancy entropy, top-1/top-2 gaps, generator-family margin,
shift-prior magnitude, CSI, shift confidence, uncertainty, shard-transition
confidence, family-coverage proxy, known-case flags, context novelty, and
sequence novelty. It chooses among `raw_calibrated_occupancy`,
`family_fusion`, `shift_prior_fusion`, `full_fusion`,
`widen_candidate_basins`, and `conservative_mode`.

## Fusion Routing Stress Test

The stress-test layer checks whether the routing policy remains useful under
context-family and sequence/generator-family holdouts. It is a validation gate,
not a new model.

Run it after fusion routing:

```powershell
python -m protein_ensemble.ensemble.fusion_routing_stress
```

Equivalent wrapper:

```powershell
python .\scripts\run_fusion_routing_stress.py
```

Main outputs:

- `data/peg_fusion_routing_stress/routing_stress_suite.csv`
- `data/peg_fusion_routing_stress/routing_stress_benchmark.csv`
- `data/peg_fusion_routing_stress/routing_failure_analysis.csv`
- `data/peg_fusion_routing_stress/routing_policy_gate.csv`
- `data/peg_fusion_routing_stress/routing_default_policy_gate.json`
- `data/peg_fusion_routing_stress/routing_stress_report.md`

Current stress suite:

- `1,192` stress rows.
- `859` standard held-out rows.
- `185` unseen context-family rows.
- `174` unseen sequence/generator-family rows.
- `56` combined hard-holdout rows.

Current stress result:

- Overall routed top-1 / JS / Brier: `0.594` / `0.05807` / `0.01361`.
- Unseen context-family routed top-1 / JS / Brier: `0.600` / `0.05745` /
  `0.01450`.
- Unseen sequence-family routed top-1 / JS / Brier: `0.644` / `0.05670` /
  `0.01413`.
- Combined hard-holdout routed top-1 / JS / Brier: `0.446` / `0.06103` /
  `0.01506`.

Default-policy gate:

- Recommendation: `keep_routing_optional_for_specific_context_classes`.
- `unseen_sequence_family` is eligible for optional routing.
- Overall, standard held-out, unseen context-family, and combined hard-holdout
  stay `shadow_only_monitor`.
- Main failure mode: `same_sequence_transition_misread`, which means all
  available fusion modes missed the target top basin rather than the router
  merely choosing the wrong mode.

## Same-Sequence Transition Recovery

The transition recovery layer ranks same-sequence shard, generator-family, and
basin transition candidates before fusion. It addresses the main routing stress
failure mode, `same_sequence_transition_misread`, by widening the candidate set
over nearby same-sequence contexts and basin neighborhoods while preserving
calibrated occupancy probabilities.

Run it after routing stress:

```powershell
python -m protein_ensemble.ensemble.same_sequence_transition_recovery
```

Equivalent wrapper:

```powershell
python .\scripts\run_same_sequence_transition_recovery.py
```

Main outputs:

- `data/peg_same_sequence_transition_recovery/transition_recovery_outputs.csv`
- `data/peg_same_sequence_transition_recovery/transition_recovery_candidates.csv`
- `data/peg_same_sequence_transition_recovery/transition_misread_error_analysis.csv`
- `data/peg_same_sequence_transition_recovery/transition_recovery_benchmark.csv`
- `data/peg_same_sequence_transition_recovery/transition_recovery_policy.json`
- `data/peg_same_sequence_transition_recovery/transition_recovery_report.md`

Current recovery build:

- `1,192` recovery rows.
- `17,454` ranked transition candidate rows.
- Transition top-1 accuracy: `0.586`.
- Transition top-5 recall: `0.868`.
- Transition miss rate: `0.132`.
- Fold-switcher top-5 recall: `0.995`.
- Apo/holo top-5 recall: `0.893`.
- Unseen context-family top-5 recall: `0.870`.
- Unseen sequence-family top-5 recall: `0.977`.

Policy:

- Recommendation: `use_transition_recovery_as_optional_upstream_candidate_selector`.
- Feed `candidate_support_*`, `transition_confidence`, and
  `recovery_rank_order` into future generator-family shift fusion and routing.
- Do not directly replace calibrated occupancy probabilities with recovered
  candidates until a downstream calibration layer is trained.

## Recovery-Guided Fusion Handoff

The recovery handoff layer integrates same-sequence transition recovery as an
optional upstream candidate selector for generator-family fusion,
shift-prior fusion, occupancy fusion, and routing. It does not change the PEG
front door and it does not overwrite calibrated occupancy probabilities.

Run it after same-sequence transition recovery:

```powershell
python -m protein_ensemble.ensemble.recovery_fusion_handoff
```

Equivalent wrapper:

```powershell
python .\scripts\run_recovery_fusion_handoff.py
```

Main outputs:

- `data/peg_recovery_fusion_handoff/recovery_fusion_handoff.csv`
- `data/peg_recovery_fusion_handoff/recovery_fusion_comparison.csv`
- `data/peg_recovery_fusion_handoff/recovery_fusion_benchmark.csv`
- `data/peg_recovery_fusion_handoff/recovery_fusion_failure_analysis.csv`
- `data/peg_recovery_fusion_handoff/recovery_fusion_policy.json`
- `data/peg_recovery_fusion_handoff/recovery_fusion_report.md`

Current recovery handoff build:

- `1,192` handoff rows and `7,152` model-comparison rows.
- Recovery-guided top-1 / JS / Brier: `0.592` / `0.05813` / `0.01362`.
- All-case transition top-5 recall: `0.868`; miss rate: `0.132`.
- Fold-switcher top-5 recall: `0.995`; apo/holo top-5 recall: `0.893`.
- Unseen context-family top-5 recall: `0.870`; unseen sequence-family top-5
  recall: `0.977`.
- Handoff actions: `147` use transition recovery, `888` widen candidate set,
  `157` conservative mode.
- Failure classes: `551` ambiguous same-sequence transitions, `337` wrong
  transition ranks, `157` missing candidates.

Policy:

- Recommendation:
  `shadow_recovery_handoff_until_calibrated_consumer_is_trained`.
- The current layer is a calibration-preserving candidate handoff. It exposes
  `recovered_candidate_set`, `candidate_support_*`, `transition_confidence`,
  `recovery_rank_order`, and `recovery_action`.
- Downstream fusion can consume these signals as support features, but the
  calibrated occupancy vector remains anchored to existing fusion outputs until
  a trained calibrated consumer proves it improves final distributions.

## Calibrated Recovery Consumer

The calibrated recovery consumer trains a small action-specific model that uses
recovery support without replacing calibrated probabilities. It keeps
`full_fusion` as the anchor, then learns when a tiny recovery-support blend or
routed widening is safe.

Run it after the recovery-guided fusion handoff:

```powershell
python -m protein_ensemble.ensemble.calibrated_recovery_consumer
```

Equivalent wrapper:

```powershell
python .\scripts\run_calibrated_recovery_consumer.py
```

Main outputs:

- `data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_training_examples.csv`
- `data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_outputs.csv`
- `data/peg_calibrated_recovery_consumer/recovery_consumer_comparison.csv`
- `data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_benchmark.csv`
- `data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_model.json`
- `data/peg_calibrated_recovery_consumer/recovery_consumer_policy.json`
- `data/peg_calibrated_recovery_consumer/calibrated_consumer_report.md`

Current calibrated recovery consumer build:

- `1,192` training examples: `954` train and `238` held out by stable hash.
- Learned action weights:
  - `use_transition_recovery`: recovery weight `0.03`, routing weight `0.00`.
  - `widen_candidate_set`: recovery weight `0.00`, routing weight `0.20`.
  - `conservative_mode`: recovery weight `0.00`, routing weight `0.00`.
- All-case consumer top-1 / JS / Brier: `0.595` / `0.05788` / `0.01355`.
- Full-fusion top-1 / JS / Brier: `0.592` / `0.05813` / `0.01362`.
- Routed-fusion top-1 / JS / Brier: `0.594` / `0.05807` / `0.01361`.
- Fold-switcher consumer top-1 / JS / Brier: `0.931` / `0.04970` /
  `0.00891`.
- Hard-benchmark consumer top-1 / JS / Brier: `0.479` / `0.06905` /
  `0.01542`.
- Same-sequence misread remaining rate improved from `0.3784` under
  full/routed fusion to `0.3767` under the consumer.

Policy:

- Recommendation: `promote_recovery_to_optional_consumer_input`.
- Do not make recovery the default internal path yet.
- Use recovery support only through the calibrated action-specific consumer.
- Keep the PEG front door unchanged.

## Release-Candidate Benchmark Pass

The release-candidate pass freezes the current PEG stack and evaluates the
candidate internal paths on stricter context/sequence-family holdout slices. It
does not retrain, retune, expand data, or change the PEG front door.

Run it after the calibrated recovery consumer:

```powershell
python -m protein_ensemble.ensemble.release_candidate_benchmark
```

Equivalent wrapper:

```powershell
python .\scripts\run_release_candidate_benchmark.py
```

Main outputs:

- `data/peg_release_candidate_benchmark/release_candidate_snapshot.json`
- `data/peg_release_candidate_benchmark/release_candidate_manifest.csv`
- `data/peg_release_candidate_benchmark/release_candidate_external_suite.csv`
- `data/peg_release_candidate_benchmark/release_candidate_path_comparison.csv`
- `data/peg_release_candidate_benchmark/release_candidate_failures.csv`
- `data/peg_release_candidate_benchmark/release_candidate_failure_summary.csv`
- `data/peg_release_candidate_benchmark/release_candidate_interpretability.csv`
- `data/peg_release_candidate_benchmark/release_candidate_decision_report.md`
- `data/peg_release_candidate_benchmark/release_candidate_summary.md`
- `data/peg_release_candidate_benchmark/family_reports/*.md`

Current frozen release-candidate pass:

- Snapshot components: `20`.
- External suite rows: `1,192`.
- Strict external rows: `446`.
- Unseen context-family rows: `249`.
- Unseen sequence-family rows: `174`.
- Combined hard-holdout rows: `56`.
- No retraining or retuning was performed.

Best paths:

- `strict_external`: calibrated recovery consumer, top-1 / JS / Brier
  `0.594` / `0.0605` / `0.0149`.
- `unseen_context_family`: calibrated recovery consumer, `0.570` /
  `0.0597` / `0.0147`.
- `unseen_sequence_family`: routed fusion, `0.644` / `0.0567` / `0.0141`.
- `combined_hard_holdout`: calibrated recovery consumer, `0.446` /
  `0.0610` / `0.0151`.
- `unseen_fold_switcher_style`: calibrated recovery consumer, `0.931` /
  `0.0497` / `0.0089`.

Decision:

- Recommendation:
  `keep_current_internal_paths_optional_and_retrain_or_recalibrate_later`.
- Release status: `research_prototype`.
- Reason: calibrated recovery consumer is often the strongest frozen path, but
  strict external and combined hard-holdout slices still show calibration drift,
  and failures remain dominated by `same_sequence_transition_misread` and
  `candidate_recovery_failure`.

## Fold-Switch Generator Transition Atlas

The fold-switch generator atlas maps curated same-sequence fold-switch pairs
onto PEG's compressed geometry alphabet. It uses the supplied structural pair
metrics and residue ranges, then links each state to the best available shard,
generator family, subfamily, basin, torsion summary, and context summary. The
result is a generator-level transition grammar for fold-switching rather than a
new front-door inference path.

Build the atlas:

```powershell
python -m protein_ensemble.corpus.fold_switch_generator_atlas
```

Equivalent wrapper:

```powershell
python .\scripts\build_fold_switch_generator_atlas.py
```

Main outputs:

- `data/psibelius_fold_switch_generator_atlas/fold_switch_pair_manifest.csv`
- `data/psibelius_fold_switch_generator_atlas/fold_switch_shard_manifest.csv`
- `data/psibelius_fold_switch_generator_atlas/fold_switch_generator_manifest.csv`
- `data/psibelius_fold_switch_generator_atlas/fold_switch_generator_transitions.csv`
- `data/psibelius_fold_switch_generator_atlas/generator_switch_frequency.csv`
- `data/psibelius_fold_switch_generator_atlas/generator_switch_network.csv`
- `data/psibelius_fold_switch_generator_atlas/generator_transition_recovery_benchmark.csv`
- `data/psibelius_fold_switch_generator_atlas/generator_to_basin_shift.csv`
- `data/psibelius_fold_switch_generator_atlas/context_generator_transition.csv`
- `data/psibelius_fold_switch_generator_atlas/fold_switch_grammar.csv`
- `data/psibelius_fold_switch_generator_atlas/fold_switch_grammar_report.md`

Current atlas build:

- `93` curated fold-switch pairs.
- `186` projected chain states.
- `24` generator transition network edges.
- `11` fold-switch grammar rules.
- `6` generator families observed in this benchmark projection.
- Projection status: `41` chain metadata projections and `145` range-only
  projections.
- Generator-level transition recovery top-1 / top-5 / recall:
  `0.495` / `0.882` / `0.946`.
- Current same-sequence transition recovery top-1 / top-5 / recall on the
  same generator-level target: `0.129` / `0.527` / `0.591`.

Important caveat: only `41` of the `186` target chains currently match the
existing basin/shard metadata. The remaining rows are range-only projections
from the curated fold-switch ranges plus torsion/context summaries. This makes
the atlas useful for generator grammar and recovery benchmarking, but it should
be upgraded with residue-window shard records before treating every transition
as a directly observed shard overlap.

## Fold-Switch Geometry Recovery

The geometry recovery pass upgrades the fold-switch generator atlas from
range-only projections to real residue-window backbone shards. It reads the
curated fold-switch pair table and range file, locates the local mmCIF
structure in the full PDB archive, extracts the fold-switch residue window,
computes torsions, residue frames, contact graphs, secondary signatures, and
context signatures, then rebuilds generator transitions on the recovered
coordinate windows.

Run it after the range-projection atlas:

```powershell
python -m protein_ensemble.corpus.fold_switch_geometry_recovery
```

Equivalent wrapper:

```powershell
python .\scripts\build_fold_switch_geometry_recovery.py
```

If a structure is missing from the local archive, add `--download-missing`.

Main outputs:

- `data/psibelius_fold_switch_geometry_recovery/fold_switch_geometry_recovered_manifest.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_geometry_recovered_windows.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_residue_window_shards.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_residue_window_graphs.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_generator_transitions_rebuilt.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_generator_atlas_rebuilt.csv`
- `data/psibelius_fold_switch_geometry_recovery/pre_switch_shared_shards.csv`
- `data/psibelius_fold_switch_geometry_recovery/switch_precursor_generators.csv`
- `data/psibelius_fold_switch_geometry_recovery/fold_switch_geometry_benchmark.csv`
- `data/psibelius_fold_switch_geometry_recovery/peg_fold_switch_geometry_training_examples.csv`
- `data/psibelius_fold_switch_geometry_recovery/reports/*.md`

Current recovery build:

- `186 / 186` fold-switch chain states recovered as coordinate-bearing
  residue-window shards.
- `93 / 93` fold-switch transitions rebuilt from recovered geometry.
- `6,623` residue-window rows.
- `105,708` graph edge rows.
- `150` pre-switch flank shards.
- `70 / 93` pairs share the same pre-switch generator family.
- `7` rebuilt fold-switch grammar rules.
- Geometry-recovered current recovery top-1 / top-5 / recall:
  `0.409` / `1.000` / `1.000`.
- Geometry-recovered generator-level top-1 / top-5 / recall:
  `0.731` / `0.978` / `0.978`.
- Basin linkage proxy: `0.978`.
- Fold-switch grammar consistency proxy: `0.989`.

The recovery layer uses curated predicted residue ranges as structure
residue-number windows. If a construct is renumbered or truncated, it records a
pair-aware fallback basis, such as partner switching offsets, instead of
silently forcing the wrong coordinate frame.

## Pre-Switch Geometry Analysis

The pre-switch geometry analysis pauses context expansion and fusion work to
answer a narrower geometry-first question: do fold-switchers pass through a
limited set of precursor states? It uses only recovered pre-switch shards,
generator hierarchy, torsions, secondary signatures, contact topology, and
shard/sequence similarity. Context labels are carried only as metadata.

Run it after geometry recovery:

```powershell
python -m protein_ensemble.corpus.preswitch_geometry_analysis
```

Equivalent wrapper:

```powershell
python .\scripts\analyze_preswitch_geometry.py
```

Main outputs:

- `data/psibelius_preswitch_geometry_analysis/generator_similarity_analysis.csv`
- `data/psibelius_preswitch_geometry_analysis/fold_switch_hierarchy_match_levels.csv`
- `data/psibelius_preswitch_geometry_analysis/fold_switch_hierarchy_match_summary.csv`
- `data/psibelius_preswitch_geometry_analysis/generator_neighborhood_graph.csv`
- `data/psibelius_preswitch_geometry_analysis/generator_neighborhood_statistics.csv`
- `data/psibelius_preswitch_geometry_analysis/preswitch_generator_candidates.csv`
- `data/psibelius_preswitch_geometry_analysis/fold_switch_mechanism_clusters.csv`
- `data/psibelius_preswitch_geometry_analysis/control_population_audit.csv`
- `data/psibelius_preswitch_geometry_analysis/control_population_report.md`
- `data/psibelius_preswitch_geometry_analysis/preswitch_geometry_report.md`

Current pre-switch geometry result:

- Original observation preserved: `70 / 93` pairs share a pre-switch generator
  family; `23 / 93` do not.
- For the `23` non-shared-family pairs:
  - `8` are geometry-neighborhood matches.
  - `12` lack enough pre-switch flank on one or both states.
  - `3` remain distinct-mechanism candidates under the current hierarchy.
- Strict all-pair hierarchy:
  - `13` exact generator matches.
  - `45` subfamily matches.
  - `8` geometry-neighborhood matches.
  - `24` insufficient pre-switch flank cases.
  - `3` distinct-mechanism cases.
- Precursor candidates are concentrated in `3` recurrent generator families.
- The generator-neighborhood graph has `5` components.
- Current controls: `70` monomorphic control records, but only `2` generator
  families and `0 / 3` recovered switch precursor families covered.

Conclusion: there is provisional evidence for a finite pre-switch geometry
grammar, but PEG should not proceed to hazard-score or enrichment statistics
until the control population is stronger and better matched.

## Precursor Control Validation

The precursor control validation pass expands the background set and tests
whether recovered pre-switch families remain meaningful against geometry-matched
controls. It is still not a hazard-score layer. It first tries to recover
missing pre-switch flanks, then builds an expanded control population from the
existing monomorphic controls and the clean geometry shard atlas.

Run it after pre-switch geometry analysis:

```powershell
python -m protein_ensemble.corpus.precursor_control_validation
```

Equivalent wrapper:

```powershell
python .\scripts\validate_precursor_controls.py
```

Main outputs:

- `data/psibelius_precursor_control_validation/preswitch_flank_recovery.csv`
- `data/psibelius_precursor_control_validation/preswitch_flank_recovery_report.md`
- `data/psibelius_precursor_control_validation/precursor_family_coverage_audit.csv`
- `data/psibelius_precursor_control_validation/control_precursor_match_report.md`
- `data/psibelius_precursor_control_validation/expanded_control_population.csv`
- `data/psibelius_precursor_control_validation/expanded_control_population_report.md`
- `data/psibelius_precursor_control_validation/precursor_family_enrichment.csv`
- `data/psibelius_precursor_control_validation/precursor_enrichment_report.md`
- `data/psibelius_precursor_control_validation/distinct_mechanism_review.csv`
- `data/psibelius_precursor_control_validation/distinct_mechanism_review.md`
- `data/psibelius_precursor_control_validation/peg_precursor_family_supervision.csv`
- `data/psibelius_precursor_control_validation/precursor_validation_recommendation.md`

Current validation result:

- Missing flank attempts: `36` missing sides across the insufficient-flank
  cases.
- Flank recovery: `6` partially recovered, `30` unrecoverable because the
  upstream resolved residues are not present.
- Expanded control population: `3,000` rows.
- Precursor-family coverage: `3 / 3` families covered.
- Precursor-neighborhood coverage: `5 / 5` components covered.
- Fisher-style enrichment tests computed for `11` family, subfamily, and
  neighborhood features.
- Strongest enriched signals:
  - `family_3870858192`: fold enrichment `3.17`, p `1.07e-41`.
  - `subfamily_2226449635`: fold enrichment `10.17`, p `1.19e-91`.
  - `preswitch_neighborhood_001`: fold enrichment `5.17`, p `2.42e-82`.
- Distinct-mechanism review:
  - `2` cases look like control-coverage or hierarchy-strictness artifacts.
  - `1` case is flagged as a candidate alignment/range issue.

Recommendation: `distinct mechanisms need more geometry recovery`. The
precursor-family signal is strong enough for continued validation, but PEG
should still not proceed to switch hazard scoring until the distinct cases are
manually reviewed and the control background remains balanced.

## Shard Grammar And MoE Dialects

The shard grammar layer turns existing geometry shards, recovered fold-switch
windows, same-sequence transitions, and transition-recovery candidates into a
reusable geometry-token corpus. It is a deterministic numpy grammar learner
with transformer-style token embeddings and next-shard attention statistics,
not a neural diffusion model and not a PEG front-door change.

Run it after geometry recovery, pre-switch analysis, and precursor control
validation:

```powershell
python -m protein_ensemble.corpus.shard_grammar
```

Equivalent wrapper:

```powershell
python .\scripts\build_shard_grammar.py
```

Main outputs:

- `data/psibelius_shard_grammar/shard_tokenization_manifest.csv`
- `data/psibelius_shard_grammar/shard_sequence_training_examples.csv`
- `data/psibelius_shard_grammar/shard_transformer_model.json`
- `data/psibelius_shard_grammar/shard_transformer_checkpoint.npz`
- `data/psibelius_shard_grammar/transition_prone_regions.csv`
- `data/psibelius_shard_grammar/shard_transformer_benchmark.csv`
- `data/psibelius_shard_grammar/moe_gating_features.csv`
- `data/psibelius_shard_grammar/shard_moe_model.json`
- `data/psibelius_shard_grammar/shard_moe_benchmark.csv`
- `data/psibelius_shard_grammar/shard_transformer_report.md`
- `data/psibelius_shard_grammar/shard_moe_report.md`

Current shard grammar build:

- Token rows: `390,267`.
- Vocabulary size: `16,379` geometry shard tokens.
- Training examples: `53,474`.
- Transition-prone rows: `53,474`.
- MoE gating rows: `53,474`.
- Experts: `5`.
- Expert mix:
  - `baseline_geometry_expert`: `53,201`.
  - `ligand_geometry_expert`: `104`.
  - `metal_geometry_expert`: `86`.
  - `fold_switch_precursor_expert`: `81`.
  - `interface_geometry_expert`: `2`.
- Overall next-shard benchmark:
  - shared shard grammar top-1 / top-2 / top-3 / top-5:
    `0.613` / `0.759` / `0.810` / `0.872`.
  - MoE-routed grammar top-1 / top-2 / top-3 / top-5:
    `0.613` / `0.760` / `0.811` / `0.872`.
- Per-source grammar consistency:
  - fold-switch transition paths: top-1 `1.000`, top-5 `1.000`.
  - local shard windows: top-1 `0.396`, top-5 `0.727`.
  - same-sequence shard transitions: top-1 `0.817`, top-5 `1.000`.
  - transition-recovery candidates: top-1 `0.757`, top-5 `0.998`.

This benchmark is an in-corpus geometry grammar consistency test. Its purpose
is to verify that reusable shard tokens, fold-switch precursor dialects, and
context-gated geometry experts are consumable by later PEG routing and
occupancy layers. It should not be read as a held-out neural structure
prediction score.

## Neural Shard Transformer

The neural shard transformer is the first real PyTorch model over PEG's
geometry-shard alphabet. It coexists with the deterministic grammar and remains
an optional internal experiment. It does not replace the PEG front door,
calibrated occupancy model, routing layer, or recovery stack.

Install the optional neural dependency when needed:

```powershell
python -m pip install -r requirements-neural.txt
```

Train the neural experiment from the deterministic shard grammar outputs:

```powershell
python -m protein_ensemble.corpus.neural_shard_transformer `
  --out-dir .\data\peg_neural_shard_transformer `
  --epochs 8 `
  --train-limit 0 `
  --val-limit 0 `
  --test-limit 0 `
  --batch-size 512 `
  --d-model 128 `
  --n-heads 8 `
  --n-layers 4 `
  --fold-switch-multiplier 60 `
  --device cuda
```

Equivalent wrapper:

```powershell
python .\scripts\train_neural_shard_transformer.py --device cuda
```

Main outputs:

- `data/peg_neural_shard_transformer/shard_transformer_train.csv`
- `data/peg_neural_shard_transformer/shard_transformer_val.csv`
- `data/peg_neural_shard_transformer/shard_transformer_test.csv`
- `data/peg_neural_shard_transformer/neural_shard_transformer.pt`
- `data/peg_neural_shard_transformer/shard_embeddings.npy`
- `data/peg_neural_shard_transformer/generator_family_embeddings.npy`
- `data/peg_neural_shard_transformer/embedding_analysis.csv`
- `data/peg_neural_shard_transformer/neural_shard_transformer_metrics.csv`
- `data/peg_neural_shard_transformer/neural_shard_transformer_benchmark.csv`
- `data/peg_neural_shard_transformer/deterministic_vs_neural.csv`
- `data/peg_neural_shard_transformer/neural_shard_moe_benchmark.csv`

Current GPU run:

- Device: `cuda` on an NVIDIA RTX 6000 Ada Generation.
- Encoded examples: `53,474`.
- Split rows: `42,830` train, `5,341` validation, `5,303` test.
- Vocabulary: `16,382` tokens including special tokens.
- Generator-family vocabulary: `25`.
- Subfamily vocabulary: `100`.
- Training: `8` epochs, `d_model=128`, `4` encoder layers,
  `8` heads, batch size `512`, fold-switch oversampling multiplier `60`.
- Final validation next-shard top-1 / top-3 / top-5:
  `0.584` / `0.753` / `0.808`.
- Test next-shard top-1 / top-3 / top-5:
  `0.595` / `0.761` / `0.806`.
- Test masked-shard top-1 / top-3 / top-5:
  `0.616` / `0.784` / `0.831`.
- Test generator-family accuracy: `0.725`.
- Test precursor prediction: `1.000`.
- Test transition recovery: `0.783`.
- Same-sequence top-5 miss rate: `0.00108`.

Promotion gate result:

- Recommendation: `keep_neural_transformer_experimental_shadow_model`.
- The neural model improves transition recovery relative to the deterministic
  grammar (`0.783` vs `0.692`) and preserves precursor recovery.
- It does not yet beat deterministic next-shard recovery
  (`0.806` vs `0.872` top-5).
- It still fails exact held-out fold-switch transition path recovery under the
  current split, so neural MoE training is intentionally not promoted yet.

## Neural Transition Specialist And Hybrid Reranker

The transition-specialist layer keeps the deterministic shard grammar as the
backbone and uses the neural model only as a gated reranker for hard cases. It
emphasizes fold-switch paths, precursor cases, same-sequence transitions,
transition-recovery candidates, and other transition-prone neighborhoods.

Run the specialist training and hybrid reranker:

```powershell
python -m protein_ensemble.corpus.shard_transition_specialist `
  --out-dir .\data\peg_shard_transition_specialist `
  --epochs 8 `
  --batch-size 512 `
  --d-model 128 `
  --n-heads 8 `
  --n-layers 4 `
  --device cuda
```

Equivalent wrapper:

```powershell
python .\scripts\train_shard_transition_specialist.py --device cuda
```

Main outputs:

- `data/peg_shard_transition_specialist/hard_case_curriculum.csv`
- `data/peg_shard_transition_specialist/neural_transition_specialist.pt`
- `data/peg_shard_transition_specialist/hybrid_reranker_model.json`
- `data/peg_shard_transition_specialist/hybrid_reranker_outputs.csv`
- `data/peg_shard_transition_specialist/hybrid_reranker_benchmark.csv`
- `data/peg_shard_transition_specialist/hybrid_reranker_report.md`
- `data/peg_shard_transition_specialist/transition_specialist_training_metrics.csv`

Current specialist run:

- Device: `cuda`.
- Curriculum rows: `53,474`.
- Expanded training rows after hard-case weighting: `170,614`.
- Curriculum roles:
  - `stable_geometry_control`: `25,000`.
  - `same_sequence_transition`: `21,505`.
  - `transition_recovery_candidate`: `6,876`.
  - `fold_switch_exact_path`: `93`.
- Final validation next-shard top-1 / top-3 / top-5:
  `0.596` / `0.765` / `0.818`.
- Reranked test cases: `2,780`.
- Neural reranking improved `129` cases and hurt `21` cases.

Hybrid benchmark:

- Deterministic grammar top-1 / top-3 / top-5:
  `0.606` / `0.807` / `0.864`.
- Neural specialist alone top-1 / top-3 / top-5:
  `0.600` / `0.768` / `0.815`.
- Hybrid reranker top-1 / top-3 / top-5:
  `0.606` / `0.809` / `0.866`.
- Same-sequence miss rate:
  deterministic `0.00380`, hybrid `0.00047`.
- Fold-switch exact-path top-5 recovery:
  deterministic `1.000`, hybrid `1.000`, neural alone `0.000`.

Promotion gate result:

- Recommendation: `promote_neural_to_optional_reranker`.
- The neural specialist should not replace deterministic grammar.
- It is useful as a gated hard-case reranker, especially for same-sequence
  transition candidates.
- It should remain off for stable/easy local windows unless transition signal
  is high.

## External Reranker Stress Test

The external stress test freezes the deterministic grammar, neural transition
specialist, hybrid reranker, calibrated recovery consumer, and full-fusion
stack. It does not retrain or retune. The benchmark asks whether the optional
neural reranker still helps on held-out sequence families, transition families,
fold-switch-like cases, context-family references, and combined hard holdouts.

Run the frozen stress test:

```powershell
python -m protein_ensemble.corpus.shard_reranker_external_holdout `
  --out-dir .\data\peg_shard_reranker_external_holdout `
  --device cuda
```

Equivalent wrapper:

```powershell
python .\scripts\stress_test_shard_reranker_external.py --device cuda
```

Main outputs:

- `data/peg_shard_reranker_external_holdout/external_holdout_suite.csv`
- `data/peg_shard_reranker_external_holdout/frozen_stack_external_benchmark.csv`
- `data/peg_shard_reranker_external_holdout/external_failure_analysis.csv`
- `data/peg_shard_reranker_external_holdout/external_failure_summary.csv`
- `data/peg_shard_reranker_external_holdout/external_interpretability.csv`
- `data/peg_shard_reranker_external_holdout/external_generalization_report.md`

Current frozen stress result:

- Suite rows: `5,303`.
- Strict external-proxy rows: `1,718`.
- Unseen sequence-family rows: `1,715`.
- External same-sequence transition-family rows: `1,704`.
- External fold-switch-family rows: `11`.
- Unseen transition-family rows: `3`.
- Failure rows: `715`.
- Recommendation: `keep_neural_reranker_optional_only`.

Shard-level results:

- Strict external proxy top-5:
  - deterministic `0.9994`
  - neural specialist `0.9913`
  - hybrid `0.9994`
- Strict external proxy transition recovery:
  - deterministic `0.454`
  - neural specialist `0.552`
  - hybrid `0.552`
- External same-sequence miss rate:
  - deterministic `0.00059`
  - neural specialist `0.00059`
  - hybrid `0.00059`
- External fold-switch exact-path top-5:
  - deterministic `1.000`
  - neural specialist `0.000`
  - hybrid `1.000`

Frozen occupancy/fusion reference:

- On the release-candidate strict external suite, calibrated recovery consumer
  top-1/top-2/top-3 is `0.594 / 0.957 / 0.991`, JS `0.0605`,
  Brier `0.0149`, CSI `0.0338`.
- Full fusion top-1/top-2/top-3 is `0.590 / 0.957 / 0.991`, JS `0.0608`,
  Brier `0.0150`, CSI `0.0339`.

Decision:

- The neural specialist generalizes as a transition signal, not as a safer
  shard predictor.
- The hybrid reranker preserves deterministic top-5 behavior while inheriting
  the neural transition signal.
- Deterministic grammar remains the safest default internal path.
- Neural reranking should remain optional for hard cases only.

## External Fold-Switch Discovery

The external discovery pass uses the frozen PEG stack as a candidate-mining
engine. It does not retrain, retune, or change the PEG front door. It scores
external shard examples by transition signal, precursor-family support,
geometry-shard change, same-sequence ambiguity, and novelty relative to the
current recovered fold-switch atlas.

Run discovery after the external reranker stress test:

```powershell
python -m protein_ensemble.corpus.external_fold_switch_discovery `
  --out-dir .\data\peg_external_fold_switch_discovery `
  --shortlist-limit 100
```

Equivalent wrapper:

```powershell
python .\scripts\discover_external_fold_switch_candidates.py
```

Main outputs:

- `data/peg_external_fold_switch_discovery/external_fold_switch_candidate_scores.csv`
- `data/peg_external_fold_switch_discovery/external_fold_switch_candidate_shortlist.csv`
- `data/peg_external_fold_switch_discovery/external_fold_switch_family_clusters.csv`
- `data/peg_external_fold_switch_discovery/external_fold_switch_family_report.md`
- `data/peg_external_fold_switch_discovery/external_precursor_motif_candidates.csv`
- `data/peg_external_fold_switch_discovery/external_precursor_motif_summary.md`
- `data/peg_external_fold_switch_discovery/external_coverage_gap_analysis.csv`
- `data/peg_external_fold_switch_discovery/external_coverage_gap_report.md`
- `data/peg_external_fold_switch_discovery/external_discovery_ranking.csv`
- `data/peg_external_fold_switch_discovery/reports/*.md`

Current discovery run:

- Scored candidates: `5,303`.
- Ranked source families: `2,806`.
- Shortlist rows: `100`.
- Candidate family clusters: `22`.
- Precursor motif candidates: `52`.
- Known precursor families used for comparison: `12`.
- Known transition pairs used for comparison: `10`.

Top discovery patterns:

- `1P6O`: novel local geometry pair
  `family_9312477231 -> family_8397154683`, discovery priority `0.506`.
- Recurring same-sequence partial-neighbor motif
  `family_4452298952 -> family_6521936783`, represented by `10`
  same-sequence source pairs plus inter-chain context candidates.
- Recurring same-sequence partial-neighbor motif
  `family_3870858192 -> family_6521936783`, represented by `31`
  same-sequence source pairs and inter-chain context candidates.
- Several truly novel geometry-only motifs appear, but their neural transition
  scores are weak, so they are not promoted as confident fold-switch families.

Coverage gap result:

- Already represented transitions: `2,542` candidates, `5` high-confidence
  controls.
- Near-neighbor known-family new transitions: `161` candidates, no
  high-confidence cases.
- Partial-neighbor single-known-family transitions: `448` candidates, `59`
  medium-confidence cases.
- Truly novel family pairs: `2,152` candidates, no high-confidence cases.

Recommendation:

- `queue for manual follow-up`.
- Do not expand the fold-switch atlas automatically from this run.
- Prioritize manual review of the recurring partial-neighbor same-sequence
  clusters and the top novel geometry-only motifs.

## PEG Hard Benchmark

The hard benchmark evaluates generalization and context sensitivity rather than
memorized top-1 structure. It combines:

- known fold-switcher positives,
- stable or preserved controls,
- unseen-fold proxy representatives,
- antibody-like proteins,
- extremophile/ecological-context proteins.

Build the benchmark and per-protein occupancy reports:

```powershell
python -m protein_ensemble.corpus.hard_benchmark `
  --atlas-dir .\data\psibelius_experimental_atlas `
  --out-dir .\data\peg_hard_benchmark `
  --model-path .\data\peg_training_pipeline\models\curriculum_basin_occupancy_model.json `
  --fold-switcher-limit 25 `
  --per-category-limit 12
```

Important outputs:

- `benchmark_manifest.csv`
- `benchmark_occupancy_vectors.csv`
- `benchmark_occupancy_shifts.csv`
- `occupancy_metrics.csv`
- `benchmark_summary.csv`
- `context_drivers.csv`
- `top_chunks.csv`
- `top_residues.csv`
- `accepted_ensemble_manifest.csv`
- `reports/*/occupancy_vector.csv`

Current hard benchmark:

- Output: `data/peg_hard_benchmark`.
- `59` benchmark proteins.
- `14` contexts per benchmark.
- Categories: `25` fold-switcher positives, `12` preserved special cases,
  `12` unseen-fold proxies, `6` antibody-like proteins, `4`
  extreme-environment proteins.
- The metric catalog explicitly tracks JS divergence, Brier score, top-k basin
  agreement, rank displacement, basin swap rate, and CSI.

## Switching And Metamorphic Atlas

The switching atlas unifies biological examples from extant fold-switchers,
XCL/RfaH-oriented PEG outputs, the hard benchmark, the experimental atlas,
PISCES monomorphic controls, and optional Morpheus resource tables. Morpheus is
used only as a biological-example source; PEG does not inherit its classifier,
fragment scoring method, or architecture.

Build the unified atlas and benchmark:

```powershell
python -m protein_ensemble.corpus.switching_atlas `
  --out-dir .\data\psibelius_switching_atlas `
  --benchmark-dir .\data\psibelius_switching_benchmark `
  --pisces-limit 250
```

Equivalent script wrapper:

```powershell
python .\scripts\build_switching_atlas.py `
  --out-dir .\data\psibelius_switching_atlas
```

Optional Morpheus CSV/TSV tables can be placed under `data/morpheus`; the
builder records availability in `morpheus_resource_manifest.csv` and ingests
sequence-bearing biological examples when present.

Important outputs:

- `switching_atlas_manifest.csv`: unified positives, negatives, ambiguous
  proteins, and context-sensitive examples.
- `state_transition_table.csv`: state-pair and switching-region table.
- `switching_atlas_training_examples.csv`: sequence/context/state-pair rows
  with occupancy labels, chunk features, ramapath features, and propagation
  features.
- `source_summary.csv`: provenance counts.
- `data/psibelius_switching_benchmark/switching_benchmark_manifest.csv`.

Current switching atlas:

- Output: `data/psibelius_switching_atlas`.
- `360` atlas rows.
- `341` rows with sequence available.
- `351` benchmark rows.
- `3,410` switching-atlas training examples.
- Labels: `81` positive, `257` negative, `18` context-sensitive, `4`
  ambiguous.

## Context Attribution

The attribution layer answers why an occupancy vector shifted. For each protein
and base context it creates counterfactual contexts, perturbs one driver at a
time, and measures basin-level occupancy deltas.

Run attribution on the switching benchmark:

```powershell
python -m protein_ensemble.ensemble.context_attribution `
  --benchmark-manifest .\data\psibelius_switching_benchmark\switching_benchmark_manifest.csv `
  --out-dir .\data\peg_context_attribution `
  --model-path .\data\peg_training_pipeline\models\curriculum_basin_occupancy_model.json `
  --context extracellular `
  --limit 8
```

Equivalent script wrapper:

```powershell
python .\scripts\run_context_attribution.py `
  --sequence PVSRIKTYTITEGSLRAVIFITKRGLKVCADPQATWVRDVVRSMDRKSNTRNNMIQTKPTGTQQSTNTAVTLTG `
  --protein-id XCL1 `
  --context extracellular
```

Important outputs:

- `counterfactual_contexts.csv`: basin deltas after removing or changing one
  context feature.
- `context_attribution_scores.csv`: per-basin feature contribution fractions.
- `context_sensitivity_profiles.csv`: dominant and stable drivers per protein.
- `context_sensitive_chunks.csv`: chunk-level response to pH, Zn, oxidation,
  crowding, interface, and related drivers.
- `ramapath_attribution.csv`: driver-linked accessible ramapath regions.
- `sensitive_residues.csv`: residue-level chemical/context sensitivity hints.
- `context_tipping_points.csv`: small context changes causing large basin
  shifts or top-basin swaps.
- `reports/*/context_attribution_report.md`: biological report per protein.

Current attribution demo:

- Output: `data/peg_context_attribution`.
- `8` proteins.
- `400` basin-level counterfactual rows.
- `8` context tipping-point rows.

## PEG Occupancy Curriculum Training

The curriculum training pipeline turns the current experimental/context/PEG
artifacts into a supervised training set for the learned fallback selector and
basin occupancy engine. It does not change the front-door inference contract.
Its job is to make the training data interpretable, balanced, and staged:

- Stage A: clean, high-confidence examples with strong refinement support.
- Stage B: known switchers and context-sensitive examples.
- Stage C: hard, uncertain, complex, or sterically difficult examples.

Run the curriculum builder:

```powershell
python -m protein_ensemble.ensemble.training_pipeline `
  --out-dir .\data\peg_training_pipeline `
  --max-per-stratum 80 `
  --pseudo-label-max 250
```

Equivalent script wrapper:

```powershell
python .\scripts\run_training_pipeline.py `
  --out-dir .\data\peg_training_pipeline
```

Important outputs:

- `training_corpus_manifest.csv`: chunk-level context, acceptance,
  perturbation, occupancy, and switchability annotations.
- `interpretable_training_examples.csv`: basin examples with curriculum stage,
  explanation features, and benchmark flags.
- `balanced_training_sample.csv`: capped stratified training rows.
- `heldout_benchmark_suite.csv`: deterministic benchmark rows spanning known
  switchers, stable controls, hard context cases, and unseen folds.
- `self_training_pseudo_labels.csv`: pseudo-label candidates restricted to
  accepted/refined structure support.
- `models/curriculum_basin_ranker_model.json`: selector trained from the
  curriculum sample.
- `models/curriculum_basin_occupancy_model.json`: occupancy model trained from
  the curriculum sample.
- `training_summary.txt` and `run_metadata.json`: compact metrics and paths.

Current curriculum run:

- Output: `data/peg_training_pipeline`.
- `25,830` interpretable examples.
- `2,390` experimental atlas pseudo-supervision rows.
- `4,294` balanced training examples.
- `480` held-out benchmark examples.
- `65` physics-gated pseudo-label candidates.
- Stage A: `877` balanced examples.
- Stage B: `1,662` balanced examples.
- Stage C: `1,755` balanced examples.
- Held-out selector top-basin agreement: `0.721`.
- Held-out selector NDCG@5: `0.957`.
- Held-out occupancy top-basin agreement: `0.426`.
- Held-out occupancy top-2 basin agreement: `0.934`.
- Held-out occupancy top-3 basin agreement: `0.967`.
- Occupancy basin swap rate: `0.574`.
- Occupancy mean rank displacement: `0.632`.
- Occupancy mean Jensen-Shannon divergence: `0.0575`.
- Occupancy mean Brier score: `0.0127`.
