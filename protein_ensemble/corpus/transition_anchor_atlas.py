from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import clean_sequence, read_csv, row_float, stable_hash, write_csv


DEFAULT_UNIQUENESS_DIR = Path("data/peg_candidate_uniqueness_audit")
DEFAULT_CF_RANDOM_DIR = Path("data/peg_cf_random_validation")
DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_OUT_DIR = Path("data/peg_transition_anchor_atlas")
DEFAULT_ACE_REPO = Path("external/dual_fold_coevolution")
DEFAULT_CAAT_REPO = Path("external/CAAT")


ACE_FIELDS = [
    "candidate_id",
    "protein_id",
    "uniprot_id",
    "residue_i",
    "residue_j",
    "coupling_score",
    "coupling_score_norm",
    "msa_type",
    "method",
    "source_file",
]

CAAT_FIELDS = [
    "candidate_id",
    "protein_id",
    "uniprot_id",
    "residue",
    "caat_importance",
    "caat_importance_norm",
    "source_model",
    "source_file",
]

ANCHOR_FIELDS = [
    "candidate_id",
    "protein_id",
    "uniprot_id",
    "residue_i",
    "residue_j",
    "ace_score",
    "ace_score_norm",
    "caat_score",
    "caat_residue_i",
    "caat_residue_j",
    "agreement_type",
    "generator_family",
    "precursor_family",
    "transition_family_pair",
    "transition_anchor_score",
]

RANKING_FIELDS = [
    "candidate_id",
    "protein_id",
    "uniprot_id",
    "anchor_pair_count",
    "hidden_anchor_pair_count",
    "top_transition_anchor_score",
    "peg_priority_score",
    "anchor_adjusted_priority",
]

ENRICHMENT_FIELDS = ["agreement_type", "anchor_pair_count", "fraction", "interpretation"]


def split_tokens(value: object) -> list[str]:
    return [token for token in re.split(r"[;,\s|]+", str(value or "").strip()) if token]


def first_value(row: dict[str, object], keys: list[str], default: str = "") -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return default


def int_value(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def minmax_normalize(rows: list[dict[str, object]], key: str, out_key: str, group_key: str = "candidate_id") -> None:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key, ""))].append(row_float(row.get(key)))
    ranges: dict[str, tuple[float, float]] = {}
    for group, values in groups.items():
        ranges[group] = (min(values), max(values)) if values else (0.0, 0.0)
    for row in rows:
        group = str(row.get(group_key, ""))
        low, high = ranges.get(group, (0.0, 0.0))
        value = row_float(row.get(key))
        row[out_key] = 1.0 if high == low and value > 0 else (value - low) / (high - low) if high > low else 0.0


def representative_key(row: dict[str, object]) -> str:
    uniprot = first_value(row, ["uniprot_id", "UniProt", "uniprot"])
    protein = first_value(row, ["protein", "protein_id", "source_family"])
    candidate = first_value(row, ["candidate_id", "example_id", "pair_id"])
    return uniprot or protein or candidate or f"candidate_{stable_hash(str(row)) % 10**10:010d}"


def load_candidate_rows(uniqueness_dir: Path, cf_random_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_name, path in [
        ("deduplicated_representative", uniqueness_dir / "deduplicated_candidate_representatives.csv"),
        ("cf_random_candidate", cf_random_dir / "cf_random_validation_candidates.csv"),
    ]:
        for row in read_csv(path):
            sequence = clean_sequence(row.get("sequence", ""))
            if not sequence:
                continue
            candidate_id = first_value(row, ["candidate_id", "example_id", "pair_id"], representative_key(row))
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "protein_id": first_value(row, ["protein", "protein_id", "source_family"]),
                    "uniprot_id": first_value(row, ["uniprot_id", "UniProt", "uniprot"]),
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "source": source_name,
                    "novelty_class": first_value(row, ["novelty_class", "validation_priority_bucket", "novelty_discovery_label"]),
                    "precursor_family": first_value(row, ["precursor_family", "source_generator_family"]),
                    "generator_family": first_value(row, ["generator_family", "source_generator_family"]),
                    "transition_family_pair": first_value(row, ["transition_family_pair"]),
                    "switching_region": first_value(row, ["switching_region", "processed_segment"]),
                    "reference_pdb1": first_value(row, ["reference_pdb1"]),
                    "reference_chain1": first_value(row, ["reference_chain1"]),
                    "reference_pdb2": first_value(row, ["reference_pdb2"]),
                    "reference_chain2": first_value(row, ["reference_chain2"]),
                    "peg_priority_score": row_float(row.get("peg_priority_score") or row.get("novelty_boosted_priority_score")),
                    "peg_novelty_score": row_float(row.get("peg_novelty_score") or row.get("novelty_boosted_score")),
                    "geometry_plausibility_score": row_float(row.get("geometry_plausibility_score")),
                    "context_shift_evidence_score": row_float(row.get("context_shift_evidence_score")),
                }
            )
    best_by_key: dict[str, dict[str, object]] = {}
    for row in rows:
        key = representative_key(row)
        old = best_by_key.get(key)
        if old is None or row_float(row.get("peg_priority_score")) > row_float(old.get("peg_priority_score")):
            best_by_key[key] = row
    return sorted(best_by_key.values(), key=lambda item: (-row_float(item.get("peg_priority_score")), str(item.get("candidate_id"))))


def write_fasta_inputs(rows: list[dict[str, object]], fasta_dir: Path) -> None:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        candidate_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row.get("candidate_id", "candidate"))).strip("_")
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence:
            continue
        header = f">{candidate_id}|{row.get('protein_id','')}|{row.get('uniprot_id','')}"
        wrapped = "\n".join(sequence[i : i + 80] for i in range(0, len(sequence), 80))
        (fasta_dir / f"{candidate_id}.fasta").write_text(f"{header}\n{wrapped}\n", encoding="utf-8")


def write_header_template(path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(",".join(fieldnames) + "\n", encoding="utf-8")


def write_csv_or_header(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    if rows:
        write_csv(path, rows)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(",".join(fieldnames) + "\n", encoding="utf-8")


def normalize_ace_rows(rows: list[dict[str, str]], source_file: str = "") -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        residue_i = int_value(first_value(row, ["residue_i", "i", "res_i", "pos_i", "Residue_i"]))
        residue_j = int_value(first_value(row, ["residue_j", "j", "res_j", "pos_j", "Residue_j"]))
        score = row_float(first_value(row, ["coupling_score", "score", "ace_score", "GREMLIN", "msa_transformer_score", "probability"]))
        if not residue_i or not residue_j:
            continue
        out.append(
            {
                "candidate_id": first_value(row, ["candidate_id", "example_id", "protein_id", "protein"], "unknown"),
                "protein_id": first_value(row, ["protein_id", "protein"]),
                "uniprot_id": first_value(row, ["uniprot_id", "uniprot"]),
                "residue_i": residue_i,
                "residue_j": residue_j,
                "coupling_score": score,
                "msa_type": first_value(row, ["msa_type", "msa", "alignment_type"], "unknown"),
                "method": first_value(row, ["method", "source"], "ace"),
                "source_file": source_file,
            }
        )
    minmax_normalize(out, "coupling_score", "coupling_score_norm")
    return out


def normalize_caat_rows(rows: list[dict[str, str]], source_file: str = "") -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        residue = int_value(first_value(row, ["residue", "position", "residue_index", "pos", "Residue"]))
        score = row_float(first_value(row, ["caat_importance", "importance", "attention_importance", "attribution", "score"]))
        if not residue:
            continue
        out.append(
            {
                "candidate_id": first_value(row, ["candidate_id", "example_id", "protein_id", "protein"], "unknown"),
                "protein_id": first_value(row, ["protein_id", "protein"]),
                "uniprot_id": first_value(row, ["uniprot_id", "uniprot"]),
                "residue": residue,
                "caat_importance": score,
                "source_model": first_value(row, ["source_model", "model"], "caat"),
                "source_file": source_file,
            }
        )
    minmax_normalize(out, "caat_importance", "caat_importance_norm")
    return out


def load_normalized_rows(path: Path, kind: str) -> list[dict[str, object]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows = read_csv(path)
    if kind == "ace":
        return normalize_ace_rows(rows, str(path))
    if kind == "caat":
        return normalize_caat_rows(rows, str(path))
    raise ValueError(kind)


def agreement_type(ace_norm: float, caat_norm: float, high: float = 0.67, low: float = 0.33) -> str:
    ace_strong = ace_norm >= high
    caat_strong = caat_norm >= high
    ace_weak = ace_norm <= low
    caat_weak = caat_norm <= low
    if ace_strong and caat_strong:
        return "strong_ace_strong_caat_structural_anchor"
    if ace_strong and caat_weak:
        return "strong_ace_weak_caat_hidden_fold_switch_anchor"
    if ace_weak and caat_strong:
        return "weak_ace_strong_caat_dominant_fold_only"
    if ace_weak and caat_weak:
        return "weak_ace_weak_caat_low_value"
    return "intermediate_mixed_signal"


def candidate_lookup(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    lookup: dict[str, dict[str, object]] = {}
    for row in rows:
        for key in {str(row.get("candidate_id", "")), str(row.get("protein_id", "")), str(row.get("uniprot_id", ""))}:
            if key:
                lookup[key] = row
    return lookup


def caat_lookup(rows: list[dict[str, object]]) -> dict[tuple[str, int], float]:
    lookup: dict[tuple[str, int], float] = {}
    for row in rows:
        candidate_id = str(row.get("candidate_id", ""))
        residue = int_value(row.get("residue"))
        if candidate_id and residue:
            lookup[(candidate_id, residue)] = max(lookup.get((candidate_id, residue), 0.0), row_float(row.get("caat_importance_norm")))
    return lookup


def row_candidate_context(row: dict[str, object], candidates: dict[str, dict[str, object]]) -> dict[str, object]:
    for key in [str(row.get("candidate_id", "")), str(row.get("protein_id", "")), str(row.get("uniprot_id", ""))]:
        if key in candidates:
            return candidates[key]
    return {}


def build_anchor_tables(
    candidate_rows: list[dict[str, object]],
    ace_rows: list[dict[str, object]],
    caat_rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    candidates = candidate_lookup(candidate_rows)
    caat = caat_lookup(caat_rows)
    agreement: list[dict[str, object]] = []
    scores: list[dict[str, object]] = []
    links: list[dict[str, object]] = []
    atlas: list[dict[str, object]] = []

    for ace in ace_rows:
        context = row_candidate_context(ace, candidates)
        candidate_id = str(ace.get("candidate_id", ""))
        residue_i = int_value(ace.get("residue_i"))
        residue_j = int_value(ace.get("residue_j"))
        caat_i = caat.get((candidate_id, residue_i), 0.0)
        caat_j = caat.get((candidate_id, residue_j), 0.0)
        caat_pair = max(caat_i, caat_j)
        ace_norm = row_float(ace.get("coupling_score_norm"))
        agreement_label = agreement_type(ace_norm, caat_pair)
        switch_bonus = 0.10 if "switch" in str(context.get("novelty_class", "")).lower() else 0.0
        precursor_bonus = 0.08 if str(context.get("precursor_family", "")).strip() else 0.0
        generator_bonus = 0.07 if str(context.get("generator_family", "")).strip() else 0.0
        hidden_bonus = 0.15 if agreement_label.startswith("strong_ace_weak_caat") else 0.0
        anchor_score = clamp(
            0.48 * ace_norm
            + 0.18 * (1.0 - caat_pair)
            + 0.12 * caat_pair
            + switch_bonus
            + precursor_bonus
            + generator_bonus
            + hidden_bonus
        )
        base = {
            "candidate_id": candidate_id,
            "protein_id": ace.get("protein_id") or context.get("protein_id", ""),
            "uniprot_id": ace.get("uniprot_id") or context.get("uniprot_id", ""),
            "residue_i": residue_i,
            "residue_j": residue_j,
            "ace_score": ace.get("coupling_score", 0.0),
            "ace_score_norm": f"{ace_norm:.6f}",
            "caat_score": f"{caat_pair:.6f}",
            "caat_residue_i": f"{caat_i:.6f}",
            "caat_residue_j": f"{caat_j:.6f}",
            "agreement_type": agreement_label,
            "generator_family": context.get("generator_family", ""),
            "precursor_family": context.get("precursor_family", ""),
            "transition_family_pair": context.get("transition_family_pair", ""),
            "transition_anchor_score": f"{anchor_score:.6f}",
        }
        agreement.append(dict(base))
        scores.append(dict(base))
        links.append(
            {
                **base,
                "shard_mapping_status": "pending_geometry_projection",
                "basin_mapping_status": "pending_basin_projection",
            }
        )
        atlas.append(dict(base))

    ranking: list[dict[str, object]] = []
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in atlas:
        grouped[str(row.get("candidate_id", ""))].append(row)
    for candidate_id, rows in grouped.items():
        context = row_candidate_context({"candidate_id": candidate_id}, candidates)
        hidden = sum(1 for row in rows if str(row.get("agreement_type", "")).startswith("strong_ace_weak_caat"))
        top_score = max(row_float(row.get("transition_anchor_score")) for row in rows)
        ranking.append(
            {
                "candidate_id": candidate_id,
                "protein_id": context.get("protein_id", ""),
                "uniprot_id": context.get("uniprot_id", ""),
                "anchor_pair_count": len(rows),
                "hidden_anchor_pair_count": hidden,
                "top_transition_anchor_score": f"{top_score:.6f}",
                "peg_priority_score": context.get("peg_priority_score", ""),
                "anchor_adjusted_priority": f"{clamp(0.65 * row_float(context.get('peg_priority_score')) + 0.35 * top_score):.6f}",
            }
        )
    ranking.sort(key=lambda row: -row_float(row.get("anchor_adjusted_priority")))

    enrichment = build_enrichment(atlas)
    return {
        "ace_caat_agreement_matrix": agreement,
        "transition_anchor_scores": scores,
        "transition_anchor_generator_links": links,
        "peg_transition_anchor_atlas": atlas,
        "transition_anchor_candidate_ranking": ranking,
        "transition_anchor_enrichment": enrichment,
    }


def build_enrichment(atlas: list[dict[str, object]]) -> list[dict[str, object]]:
    counts = Counter(str(row.get("agreement_type", "")) for row in atlas)
    total = sum(counts.values())
    return [
        {
            "agreement_type": label,
            "anchor_pair_count": count,
            "fraction": f"{count / total:.6f}" if total else "0.000000",
            "interpretation": "hidden_switch_signal" if label.startswith("strong_ace_weak_caat") else "background_or_dominant_fold_signal",
        }
        for label, count in sorted(counts.items())
    ]


def write_setup_commands(out_dir: Path, ace_repo: Path, caat_repo: Path) -> None:
    commands_dir = out_dir / "commands"
    commands_dir.mkdir(parents=True, exist_ok=True)
    (commands_dir / "setup_external_tools_wsl.sh").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/jeshuwin_plm

if [ -f "$HOME/localcolabfold/conda/etc/profile.d/conda.sh" ]; then
  source "$HOME/localcolabfold/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi

# Refresh code-only clones after CF-random finishes.
if [ ! -d external/dual_fold_coevolution/.git ]; then
  git clone https://github.com/ncbi/dual_fold_coevolution external/dual_fold_coevolution
else
  git -C external/dual_fold_coevolution fetch --depth=1 origin main || true
fi

if [ ! -d external/CAAT/.git ]; then
  git clone https://github.com/prameshsharma25/CAAT external/CAAT
else
  git -C external/CAAT fetch --depth=1 origin main || true
fi

# Lightweight ACE environment. GREMLIN/MSA Transformer workloads may need extra package fixes per machine.
if ! conda env list | awk '{{print $1}}' | grep -qx peg-ace; then
  conda create -y -n peg-ace -c conda-forge -c bioconda python=3.9 biopython pandas numpy scipy matplotlib hhsuite hmmer gemmi pytorch scikit-learn mdtraj kneed biopandas
else
  echo "Conda env peg-ace already exists"
fi
conda run -n peg-ace python -m pip install --upgrade fair-esm tensorflow-cpu==2.18.1

# Corporate TLS interception can block Python/torch downloads. Prefetch ESM weights with wget,
# then fair-esm loads from the local torch cache.
mkdir -p "$HOME/.cache/torch/hub/checkpoints"
wget --no-check-certificate -nc -P "$HOME/.cache/torch/hub/checkpoints" \
  https://dl.fbaipublicfiles.com/fair-esm/models/esm_msa1b_t12_100M_UR50S.pt
wget --no-check-certificate -nc -P "$HOME/.cache/torch/hub/checkpoints" \
  https://dl.fbaipublicfiles.com/fair-esm/regression/esm_msa1b_t12_100M_UR50S-contact-regression.pt

# CAAT prefers Poetry + Python 3.11. Run this only after GPU-heavy CF-random/ColabFold jobs are stopped.
if ! conda env list | awk '{{print $1}}' | grep -qx peg-caat; then
  conda create -y -n peg-caat -c conda-forge python=3.11 poetry
else
  echo "Conda env peg-caat already exists"
fi
conda run -n peg-caat python -m pip install --upgrade pip
cd /mnt/d/jeshuwin_plm/external/CAAT
conda run -n peg-caat poetry install
conda run -n peg-caat poetry install -E alphafold
""",
        encoding="utf-8",
        newline="\n",
    )
    (commands_dir / "run_transition_anchor_fusion.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/jeshuwin_plm

python scripts/build_transition_anchor_atlas.py \\
  --out-dir data/peg_transition_anchor_atlas \\
  --ace-input data/peg_transition_anchor_atlas/manual_inputs/ace_contact_atlas.csv \\
  --caat-input data/peg_transition_anchor_atlas/manual_inputs/caat_attribution_atlas.csv
""",
        encoding="utf-8",
        newline="\n",
    )
    (commands_dir / "run_xcl1_ace_template.sh").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/jeshuwin_plm/data/peg_cf_random_validation/cf_random_jobs/ssex_ss_pair_640994775080/input_files

if [ -f "$HOME/localcolabfold/conda/etc/profile.d/conda.sh" ]; then
  source "$HOME/localcolabfold/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi

conda activate peg-ace

# Replace ssex_ss_pair_640994775080-search/0.a3m with a real/deeper MSA before treating results as biological.
python /mnt/d/jeshuwin_plm/{ace_repo.as_posix()}/code/ACE.py \\
  --fasta ssex_ss_pair_640994775080-search/0.a3m \\
  --pdb1 2hdm_A.pdb \\
  --pdb2 2jp1_A.pdb \\
  --Extra y
""",
        encoding="utf-8",
        newline="\n",
    )


def write_report(out_dir: Path, candidate_rows: list[dict[str, object]], ace_rows: list[dict[str, object]], caat_rows: list[dict[str, object]], tables: dict[str, list[dict[str, object]]]) -> None:
    lines = [
        "# PEG Transition Anchor Atlas Setup",
        "",
        "This layer combines ACE-style dual-fold coevolution contacts with CAAT residue attribution.",
        "The key PEG signal is disagreement: strong ACE but weak CAAT can mark hidden fold-switch anchors.",
        "",
        "## Inputs",
        f"- Candidate proteins prepared: `{len(candidate_rows)}`",
        f"- ACE contact rows loaded: `{len(ace_rows)}`",
        f"- CAAT attribution rows loaded: `{len(caat_rows)}`",
        "",
        "## Outputs",
    ]
    for name, rows in tables.items():
        lines.append(f"- `{name}.csv`: `{len(rows)}` rows")
    lines.extend(
        [
            "",
            "## Next Commands",
            "- WSL setup template: `data/peg_transition_anchor_atlas/commands/setup_external_tools_wsl.sh`",
            "- XCL1 ACE template: `data/peg_transition_anchor_atlas/commands/run_xcl1_ace_template.sh`",
            "- Fusion rerun: `data/peg_transition_anchor_atlas/commands/run_transition_anchor_fusion.sh`",
            "",
            "Do not interpret empty or placeholder ACE/CAAT files as biological evidence.",
        ]
    )
    (out_dir / "transition_anchor_setup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_transition_anchor_atlas(
    uniqueness_dir: Path = DEFAULT_UNIQUENESS_DIR,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    ace_input: Path | None = None,
    caat_input: Path | None = None,
    ace_repo: Path = DEFAULT_ACE_REPO,
    caat_repo: Path = DEFAULT_CAAT_REPO,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manual_dir = out_dir / "manual_inputs"
    fasta_dir = out_dir / "inputs" / "fasta"
    candidate_rows = load_candidate_rows(uniqueness_dir, cf_random_dir)
    write_csv(out_dir / "transition_anchor_candidate_manifest.csv", candidate_rows)
    write_fasta_inputs(candidate_rows, fasta_dir)

    ace_path = ace_input or manual_dir / "ace_contact_atlas.csv"
    caat_path = caat_input or manual_dir / "caat_attribution_atlas.csv"
    write_header_template(ace_path, ACE_FIELDS)
    write_header_template(caat_path, CAAT_FIELDS)

    ace_rows = load_normalized_rows(ace_path, "ace")
    caat_rows = load_normalized_rows(caat_path, "caat")
    write_csv_or_header(out_dir / "ace_contact_atlas.csv", ace_rows, ACE_FIELDS)
    write_csv_or_header(out_dir / "caat_attribution_atlas.csv", caat_rows, CAAT_FIELDS)

    tables = build_anchor_tables(candidate_rows, ace_rows, caat_rows)
    table_fields = {
        "ace_caat_agreement_matrix": ANCHOR_FIELDS,
        "transition_anchor_scores": ANCHOR_FIELDS,
        "transition_anchor_generator_links": ANCHOR_FIELDS + ["shard_mapping_status", "basin_mapping_status"],
        "peg_transition_anchor_atlas": ANCHOR_FIELDS,
        "transition_anchor_candidate_ranking": RANKING_FIELDS,
        "transition_anchor_enrichment": ENRICHMENT_FIELDS,
    }
    for name, rows in tables.items():
        write_csv_or_header(out_dir / f"{name}.csv", rows, table_fields[name])
    write_setup_commands(out_dir, ace_repo, caat_repo)
    write_report(out_dir, candidate_rows, ace_rows, caat_rows, tables)

    metadata = {
        "candidate_count": len(candidate_rows),
        "ace_contact_count": len(ace_rows),
        "caat_attribution_count": len(caat_rows),
        "out_dir": str(out_dir),
        "ace_repo": str(ace_repo),
        "caat_repo": str(caat_repo),
        "outputs": {name: str(out_dir / f"{name}.csv") for name in tables},
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG transition anchor atlas scaffolding and ACE/CAAT fusion tables.")
    parser.add_argument("--uniqueness-dir", type=Path, default=DEFAULT_UNIQUENESS_DIR)
    parser.add_argument("--cf-random-dir", type=Path, default=DEFAULT_CF_RANDOM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ace-input", type=Path)
    parser.add_argument("--caat-input", type=Path)
    parser.add_argument("--ace-repo", type=Path, default=DEFAULT_ACE_REPO)
    parser.add_argument("--caat-repo", type=Path, default=DEFAULT_CAAT_REPO)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    metadata = build_transition_anchor_atlas(
        uniqueness_dir=args.uniqueness_dir,
        cf_random_dir=args.cf_random_dir,
        out_dir=args.out_dir,
        ace_input=args.ace_input,
        caat_input=args.caat_input,
        ace_repo=args.ace_repo,
        caat_repo=args.caat_repo,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
