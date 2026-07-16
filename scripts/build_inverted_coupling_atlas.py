from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


AA3 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}


@dataclass(frozen=True)
class Residue:
    chain: str
    resseq: str
    icode: str
    resname: str
    aa: str
    ca: tuple[float, float, float]

    @property
    def label(self) -> str:
        ins = self.icode.strip()
        return f"{self.chain}:{self.resseq}{ins}"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_interval(value: str) -> tuple[int | None, int | None]:
    try:
        start, end = value.replace(" ", "").split("-", 1)
        return int(start), int(end)
    except Exception:
        return None, None


def parse_pdb_ca(path: Path) -> list[Residue]:
    residues: list[Residue] = []
    seen: set[tuple[str, str, str]] = set()
    if not path.exists():
        return residues
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            chain = line[21].strip()
            resseq = line[22:26].strip()
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            resname = line[17:20].strip()
            aa = AA3.get(resname, "X")
            try:
                ca = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            residues.append(Residue(chain, resseq, icode, resname, aa, ca))
    return residues


def align_query_to_target(query: str, target: str) -> dict[int, int]:
    """Return 1-based query position -> 0-based target residue index."""
    if not query or not target:
        return {}
    exact = target.find(query)
    if exact >= 0:
        return {i + 1: exact + i for i in range(len(query))}

    # Global alignment with affine-free gap penalties; lengths are small here.
    n, m = len(query), len(target)
    gap = -2
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    tb = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap
        tb[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap
        tb[0][j] = "L"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = 2 if query[i - 1] == target[j - 1] else -1
            choices = [
                (dp[i - 1][j - 1] + match, "D"),
                (dp[i - 1][j] + gap, "U"),
                (dp[i][j - 1] + gap, "L"),
            ]
            dp[i][j], tb[i][j] = max(choices, key=lambda x: x[0])

    mapping: dict[int, int] = {}
    i, j = n, m
    while i > 0 or j > 0:
        move = tb[i][j]
        if move == "D":
            if query[i - 1] == target[j - 1]:
                mapping[i] = j - 1
            i -= 1
            j -= 1
        elif move == "U":
            i -= 1
        else:
            j -= 1
    return mapping


def pdb_mapping(candidate_sequence: str, pdb_path: Path) -> tuple[dict[int, Residue], str]:
    residues = parse_pdb_ca(pdb_path)
    pdb_sequence = "".join(r.aa for r in residues)
    q_to_t = align_query_to_target(candidate_sequence, pdb_sequence)
    return {q: residues[t] for q, t in q_to_t.items() if 0 <= t < len(residues)}, pdb_sequence


def distance(a: Residue | None, b: Residue | None) -> float | None:
    if a is None or b is None:
        return None
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a.ca, b.ca)))


def close_far(dist: float | None, threshold: float) -> str:
    if dist is None or not math.isfinite(dist):
        return "missing"
    return "close" if dist <= threshold else "far"


def distance_label(dist_a: float | None, dist_b: float | None, threshold: float) -> str:
    return f"{close_far(dist_a, threshold)}_{close_far(dist_b, threshold)}"


def load_aa_index(path: Path) -> dict[int, int]:
    # Matrix position is 1-based row/column in the square output matrix.
    # First CSV column is zero-based original query coordinate.
    mapping: dict[int, int] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for matrix_pos, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            mapping[matrix_pos] = int(row[0]) + 1
    return mapping


def gremlin_pairs(run_dir: Path, top_n: int, min_z: float, min_sep: int) -> list[dict[str, object]]:
    cid = run_dir.name
    matrix_files = list(run_dir.glob("*_cmap_zscore.csv"))
    index_files = list(run_dir.glob("*_aa_index.csv"))
    if not matrix_files or not index_files:
        return []
    aa_map = load_aa_index(index_files[0])
    candidates: list[tuple[float, int, int]] = []
    with matrix_files[0].open(newline="", encoding="utf-8", errors="replace") as handle:
        for i, row in enumerate(csv.reader(handle), start=1):
            for j, value in enumerate(row, start=1):
                if j <= i or abs(j - i) < min_sep:
                    continue
                try:
                    z = float(value)
                except Exception:
                    continue
                if not math.isfinite(z):
                    continue
                candidates.append((z, i, j))
    candidates.sort(reverse=True)
    keep: list[tuple[float, int, int]] = []
    for rank, pair in enumerate(candidates, start=1):
        if rank <= top_n or pair[0] >= min_z:
            keep.append(pair)
    rows = []
    for rank, (z, i, j) in enumerate(keep, start=1):
        rows.append(
            {
                "candidate_id": cid,
                "gremlin_rank": rank,
                "alignment_i": i,
                "alignment_j": j,
                "sequence_i": aa_map.get(i, ""),
                "sequence_j": aa_map.get(j, ""),
                "sequence_separation": abs((aa_map.get(j, j) or j) - (aa_map.get(i, i) or i)),
                "gremlin_zscore": z,
            }
        )
    return rows


def load_ace_pairs(ace_dir: Path) -> dict[str, list[dict[str, object]]]:
    out: dict[str, list[dict[str, object]]] = {}
    for df in sorted((ace_dir / "ace_runs").glob("recex_*/df_filtered.csv")):
        rows = []
        for row in read_csv(df):
            try:
                i, j = int(float(row.get("i", ""))), int(float(row.get("j", "")))
                z = float(row.get("zscore", "nan"))
            except Exception:
                continue
            a, b = sorted((i, j))
            rows.append(
                {
                    "candidate_id": df.parent.name,
                    "ace_i": a,
                    "ace_j": b,
                    "ace_zscore": z,
                    "ace_group": row.get("group", ""),
                    "ace_sort": row.get("sort", ""),
                    "ace_radius": row.get("r", ""),
                }
            )
        out[df.parent.name] = rows
    return out


def best_ace_match(ace_rows: list[dict[str, object]], i: int, j: int, tolerance: int) -> tuple[str, dict[str, object] | None, int | None]:
    exact_key = tuple(sorted((i, j)))
    best: dict[str, object] | None = None
    best_delta: int | None = None
    for row in ace_rows:
        ai, aj = int(row["ace_i"]), int(row["ace_j"])
        if (ai, aj) == exact_key:
            return "exact", row, 0
        delta = abs(ai - exact_key[0]) + abs(aj - exact_key[1])
        if abs(ai - exact_key[0]) <= tolerance and abs(aj - exact_key[1]) <= tolerance:
            if best is None or delta < (best_delta or 10**9):
                best = row
                best_delta = delta
    if best is not None:
        return "near", best, best_delta
    return "none", None, None


def region_class(uniprot_i: int | None, uniprot_j: int | None, start: int | None, end: int | None, flank: int = 5) -> str:
    if uniprot_i is None or uniprot_j is None or start is None or end is None:
        return "unknown"
    inside_i = start <= uniprot_i <= end
    inside_j = start <= uniprot_j <= end
    flank_i = start - flank <= uniprot_i <= end + flank
    flank_j = start - flank <= uniprot_j <= end + flank
    if inside_i and inside_j:
        return "inside_switch_region"
    if inside_i != inside_j:
        return "connects_switch_region"
    if flank_i or flank_j:
        return "flanks_switch_region"
    return "outside_switch_region"


def distance_factor(label: str, delta_abs: float | None) -> float:
    if delta_abs is None or not math.isfinite(delta_abs):
        return 0.5
    base = 0.5 + min(delta_abs / 10.0, 2.5)
    if label in {"far_close", "close_far"}:
        return base * (1.5 if delta_abs >= 8.0 else 0.8)
    if label == "close_close":
        return base * 0.55
    if label == "far_far":
        return base
    return base * 0.5


def fold_factor(cls: str) -> float:
    return {
        "inside_switch_region": 1.0,
        "connects_switch_region": 1.25,
        "flanks_switch_region": 0.85,
        "outside_switch_region": 0.5,
    }.get(cls, 0.5)


def classify_anchor(label: str, delta_abs: float | None, ace_mode: str, score: float) -> str:
    big_delta = (delta_abs or 0.0) >= 8.0
    has_ace = ace_mode in {"exact", "near"}
    if label in {"far_close", "close_far"} and has_ace and big_delta:
        return "high_confidence_transition_anchor"
    if label in {"far_close", "close_far"}:
        return "gremlin_transition_candidate"
    if big_delta and has_ace:
        return "ace_supported_distance_shift"
    if label == "close_close" and not big_delta:
        return "ordinary_structural_contact_like"
    if label == "far_far" and score >= 3.0:
        return "possible_distal_transition_anchor"
    return "weak_or_ambiguous"


def fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def residue_label(residue: Residue | None) -> str:
    return residue.label if residue else ""


def build(args: argparse.Namespace) -> None:
    root = Path(args.atlas_dir)
    manifest_rows = read_csv(root / "transition_anchor_candidate_manifest.csv")
    manifest = {row["candidate_id"]: row for row in manifest_rows}
    ace_by_candidate = load_ace_pairs(root)

    pdb_maps: dict[tuple[str, str], dict[int, Residue]] = {}
    pdb_sequences: dict[tuple[str, str], str] = {}
    for cid, row in manifest.items():
        seq = row.get("sequence", "")
        for state in ("a", "b"):
            pdb_id = row.get(f"reference_pdb1" if state == "a" else "reference_pdb2", "").lower()
            chain = row.get(f"reference_chain1" if state == "a" else "reference_chain2", "")
            pdb_path = root / "reference_pdbs" / f"{pdb_id}_{chain}.pdb"
            mapping, pdb_seq = pdb_mapping(seq, pdb_path)
            pdb_maps[(cid, state)] = mapping
            pdb_sequences[(cid, state)] = pdb_seq

    gremlin_rows: list[dict[str, object]] = []
    for run_dir in sorted((root / "gremlin_jax_runs").glob("recex_*")):
        gremlin_rows.extend(gremlin_pairs(run_dir, args.top_n_per_candidate, args.min_gremlin_z, args.min_sequence_separation))

    coordinate_rows: list[dict[str, object]] = []
    distance_rows: list[dict[str, object]] = []
    intersection_rows: list[dict[str, object]] = []
    anchor_rows: list[dict[str, object]] = []
    generator_rows: list[dict[str, object]] = []

    for row in gremlin_rows:
        cid = str(row["candidate_id"])
        meta = manifest.get(cid, {})
        seq_i = int(row["sequence_i"]) if row["sequence_i"] != "" else None
        seq_j = int(row["sequence_j"]) if row["sequence_j"] != "" else None
        region_start, region_end = parse_interval(meta.get("switching_region", ""))
        uniprot_i = region_start + seq_i - 1 if region_start is not None and seq_i is not None else seq_i
        uniprot_j = region_start + seq_j - 1 if region_start is not None and seq_j is not None else seq_j
        state_a_i = pdb_maps.get((cid, "a"), {}).get(seq_i or -1)
        state_a_j = pdb_maps.get((cid, "a"), {}).get(seq_j or -1)
        state_b_i = pdb_maps.get((cid, "b"), {}).get(seq_i or -1)
        state_b_j = pdb_maps.get((cid, "b"), {}).get(seq_j or -1)
        dist_a = distance(state_a_i, state_a_j)
        dist_b = distance(state_b_i, state_b_j)
        delta = dist_b - dist_a if dist_a is not None and dist_b is not None else None
        delta_abs = abs(delta) if delta is not None else None
        dist_cls = distance_label(dist_a, dist_b, args.close_threshold)
        ace_mode, ace_match, ace_delta = best_ace_match(ace_by_candidate.get(cid, []), seq_i or -999, seq_j or -999, args.ace_tolerance)
        ace_factor = {"exact": 1.0, "near": 0.75, "none": 0.35}[ace_mode]
        reg_cls = region_class(uniprot_i, uniprot_j, region_start, region_end)
        score = float(row["gremlin_zscore"]) * ace_factor * distance_factor(dist_cls, delta_abs) * fold_factor(reg_cls)
        anchor_class = classify_anchor(dist_cls, delta_abs, ace_mode, score)

        base = {
            "candidate_id": cid,
            "protein_id": meta.get("protein_id", ""),
            "uniprot_id": meta.get("uniprot_id", ""),
            "alignment_i": row["alignment_i"],
            "alignment_j": row["alignment_j"],
            "sequence_i": seq_i or "",
            "sequence_j": seq_j or "",
            "uniprot_i": uniprot_i or "",
            "uniprot_j": uniprot_j or "",
            "pdb_a_id": meta.get("reference_pdb1", ""),
            "pdb_a_chain": meta.get("reference_chain1", ""),
            "pdb_a_i": residue_label(state_a_i),
            "pdb_a_j": residue_label(state_a_j),
            "pdb_b_id": meta.get("reference_pdb2", ""),
            "pdb_b_chain": meta.get("reference_chain2", ""),
            "pdb_b_i": residue_label(state_b_i),
            "pdb_b_j": residue_label(state_b_j),
            "gremlin_rank": row["gremlin_rank"],
            "gremlin_zscore": fmt_float(float(row["gremlin_zscore"]), 6),
            "sequence_separation": row["sequence_separation"],
        }
        coordinate_rows.append(base)
        distance_rows.append(
            {
                **base,
                "state_a_ca_distance": fmt_float(dist_a),
                "state_b_ca_distance": fmt_float(dist_b),
                "distance_change_b_minus_a": fmt_float(delta),
                "abs_distance_change": fmt_float(delta_abs),
                "distance_class": dist_cls,
            }
        )
        intersection_rows.append(
            {
                **base,
                "source_class": "ACE + GREMLIN" if ace_mode in {"exact", "near"} else "GREMLIN-only",
                "ace_match_mode": ace_mode,
                "ace_match_delta": ace_delta if ace_delta is not None else "",
                "ace_i": ace_match.get("ace_i", "") if ace_match else "",
                "ace_j": ace_match.get("ace_j", "") if ace_match else "",
                "ace_zscore": fmt_float(float(ace_match["ace_zscore"]), 6) if ace_match else "",
                "ace_sort": ace_match.get("ace_sort", "") if ace_match else "",
                "ace_group": ace_match.get("ace_group", "") if ace_match else "",
            }
        )
        anchor_rows.append(
            {
                **base,
                "state_a_ca_distance": fmt_float(dist_a),
                "state_b_ca_distance": fmt_float(dist_b),
                "abs_distance_change": fmt_float(delta_abs),
                "distance_class": dist_cls,
                "ace_match_mode": ace_mode,
                "ace_support_factor": fmt_float(ace_factor),
                "fold_switch_region_class": reg_cls,
                "fold_switch_enrichment_factor": fmt_float(fold_factor(reg_cls)),
                "transition_anchor_score": fmt_float(score, 6),
                "anchor_class": anchor_class,
            }
        )
        generator_rows.append(
            {
                "candidate_id": cid,
                "protein_id": meta.get("protein_id", ""),
                "uniprot_id": meta.get("uniprot_id", ""),
                "sequence_i": seq_i or "",
                "sequence_j": seq_j or "",
                "transition_anchor_score": fmt_float(score, 6),
                "anchor_class": anchor_class,
                "precursor_family": meta.get("precursor_family", ""),
                "generator_family": meta.get("generator_family", ""),
                "transition_family_pair": meta.get("transition_family_pair", ""),
                "novelty_class": meta.get("novelty_class", ""),
            }
        )

    # Add ACE-only rows to the intersection table for the top ACE contacts not represented in GREMLIN.
    gremlin_keys = {
        (str(r["candidate_id"]), tuple(sorted((int(r["sequence_i"]), int(r["sequence_j"])))))
        for r in gremlin_rows
        if r["sequence_i"] != "" and r["sequence_j"] != ""
    }
    for cid, rows in ace_by_candidate.items():
        for ace in sorted(rows, key=lambda r: float(r["ace_zscore"]), reverse=True)[: args.top_n_per_candidate]:
            key = (cid, (int(ace["ace_i"]), int(ace["ace_j"])))
            if key in gremlin_keys:
                continue
            meta = manifest.get(cid, {})
            intersection_rows.append(
                {
                    "candidate_id": cid,
                    "protein_id": meta.get("protein_id", ""),
                    "uniprot_id": meta.get("uniprot_id", ""),
                    "alignment_i": "",
                    "alignment_j": "",
                    "sequence_i": ace["ace_i"],
                    "sequence_j": ace["ace_j"],
                    "uniprot_i": "",
                    "uniprot_j": "",
                    "pdb_a_id": meta.get("reference_pdb1", ""),
                    "pdb_a_chain": meta.get("reference_chain1", ""),
                    "pdb_a_i": "",
                    "pdb_a_j": "",
                    "pdb_b_id": meta.get("reference_pdb2", ""),
                    "pdb_b_chain": meta.get("reference_chain2", ""),
                    "pdb_b_i": "",
                    "pdb_b_j": "",
                    "gremlin_rank": "",
                    "gremlin_zscore": "",
                    "sequence_separation": abs(int(ace["ace_j"]) - int(ace["ace_i"])),
                    "source_class": "ACE-only",
                    "ace_match_mode": "ace_only",
                    "ace_match_delta": "",
                    "ace_i": ace["ace_i"],
                    "ace_j": ace["ace_j"],
                    "ace_zscore": fmt_float(float(ace["ace_zscore"]), 6),
                    "ace_sort": ace["ace_sort"],
                    "ace_group": ace["ace_group"],
                }
            )

    anchor_rows.sort(key=lambda r: float(r["transition_anchor_score"] or 0.0), reverse=True)
    top_anchor_rows = anchor_rows[: args.top_anchor_count]

    enrichment_rows: list[dict[str, object]] = []
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in anchor_rows:
        grouped[str(row["candidate_id"])].append(row)
    for cid, rows in grouped.items():
        meta = manifest.get(cid, {})
        counts = Counter(str(r["fold_switch_region_class"]) for r in rows)
        class_counts = Counter(str(r["anchor_class"]) for r in rows)
        enrichment_rows.append(
            {
                "candidate_id": cid,
                "protein_id": meta.get("protein_id", ""),
                "total_gremlin_pairs": len(rows),
                "inside_switch_region": counts.get("inside_switch_region", 0),
                "connects_switch_region": counts.get("connects_switch_region", 0),
                "flanks_switch_region": counts.get("flanks_switch_region", 0),
                "outside_switch_region": counts.get("outside_switch_region", 0),
                "high_confidence_transition_anchor": class_counts.get("high_confidence_transition_anchor", 0),
                "possible_distal_transition_anchor": class_counts.get("possible_distal_transition_anchor", 0),
                "ordinary_structural_contact_like": class_counts.get("ordinary_structural_contact_like", 0),
                "max_transition_anchor_score": fmt_float(max(float(r["transition_anchor_score"]) for r in rows), 6) if rows else "",
            }
        )

    ranking_rows: list[dict[str, object]] = []
    for cid, rows in grouped.items():
        meta = manifest.get(cid, {})
        max_anchor = max(float(r["transition_anchor_score"]) for r in rows) if rows else 0.0
        top5_mean = sum(float(r["transition_anchor_score"]) for r in rows[:5]) / min(len(rows), 5) if rows else 0.0
        ace_supported = sum(1 for r in rows if r["ace_match_mode"] in {"exact", "near"})
        distance_shifted = sum(1 for r in rows if r["distance_class"] in {"far_close", "close_far"} or (float(r["abs_distance_change"] or 0.0) >= 8.0))
        peg_score = float(meta.get("peg_priority_score", 0.0) or 0.0)
        combined = peg_score + 0.15 * max_anchor + 0.05 * top5_mean + 0.02 * ace_supported + 0.02 * distance_shifted
        ranking_rows.append(
            {
                "candidate_id": cid,
                "protein_id": meta.get("protein_id", ""),
                "uniprot_id": meta.get("uniprot_id", ""),
                "peg_priority_score": fmt_float(peg_score, 6),
                "max_transition_anchor_score": fmt_float(max_anchor, 6),
                "top5_transition_anchor_mean": fmt_float(top5_mean, 6),
                "ace_supported_top_pairs": ace_supported,
                "distance_shifted_top_pairs": distance_shifted,
                "peg_plus_transition_anchor_score": fmt_float(combined, 6),
                "recommendation": "prioritize" if combined >= 1.5 else "follow_up" if combined >= 0.9 else "deprioritize",
            }
        )
    ranking_rows.sort(key=lambda r: float(r["peg_plus_transition_anchor_score"]), reverse=True)

    write_csv(root / "gremlin_coordinate_mapping.csv", coordinate_rows)
    write_csv(root / "inverted_coupling_distance_atlas.csv", distance_rows)
    write_csv(root / "ace_gremlin_intersection.csv", intersection_rows)
    write_csv(root / "switch_region_contact_enrichment.csv", enrichment_rows)
    write_csv(root / "transition_anchor_candidates.csv", top_anchor_rows)
    write_csv(root / "transition_anchor_generator_links.csv", generator_rows)
    write_csv(root / "transition_anchor_candidate_ranking.csv", ranking_rows)

    xrcc1_rows = [r for r in anchor_rows if r["protein_id"] == "XRCC1"]
    xrcc1_top = xrcc1_rows[0] if xrcc1_rows else {}
    target_34_63 = [
        r
        for r in xrcc1_rows
        if {str(r["sequence_i"]), str(r["sequence_j"])} == {"34", "63"}
    ]
    report = [
        "# XRCC1 Transition Anchor Report",
        "",
        "## Summary",
        "",
        f"- GREMLIN pairs evaluated: `{len(xrcc1_rows)}`",
                f"- Top transition-anchor candidate: `{xrcc1_top.get('sequence_i', '')}` <-> `{xrcc1_top.get('sequence_j', '')}`",
        f"- Top transition-anchor score: `{xrcc1_top.get('transition_anchor_score', '')}`",
        "",
        "## 34 <-> 63 check",
        "",
    ]
    if target_34_63:
        r = target_34_63[0]
        report.extend(
            [
                f"- GREMLIN z-score: `{r['gremlin_zscore']}`",
                f"- State A distance: `{r['state_a_ca_distance']}` Angstrom",
                f"- State B distance: `{r['state_b_ca_distance']}` Angstrom",
                f"- Absolute distance change: `{r['abs_distance_change']}` Angstrom",
                f"- Distance class: `{r['distance_class']}`",
                f"- ACE support: `{r['ace_match_mode']}`",
                f"- Fold-switch region class: `{r['fold_switch_region_class']}`",
                f"- Generator family: `{manifest.get('recex_ss_pair_904601192812', {}).get('generator_family', '')}`",
                f"- Precursor family: `{manifest.get('recex_ss_pair_904601192812', {}).get('precursor_family', '')}`",
                f"- Anchor class: `{r['anchor_class']}`",
                "",
            ]
        )
        if r["distance_class"] == "close_close" and float(r["abs_distance_change"] or 0.0) < 4.0:
            verdict = "The 34 <-> 63 pair currently looks more like a strong structural contact than a transition anchor."
        elif r["ace_match_mode"] in {"exact", "near"} and r["distance_class"] in {"far_close", "close_far"}:
            verdict = "The 34 <-> 63 pair has convergent GREMLIN/ACE support and a state-dependent distance change, consistent with a transition anchor."
        elif float(r["abs_distance_change"] or 0.0) >= 8.0:
            verdict = "The 34 <-> 63 pair has a strong GREMLIN signal and a large state-dependent distance shift; it is a plausible transition-anchor candidate but needs ACE/geometry corroboration."
        else:
            verdict = "The 34 <-> 63 pair is a strong GREMLIN coupling, but current structural evidence is not sufficient to call it a high-confidence transition anchor."
        report.extend(["## Verdict", "", verdict, ""])
    else:
        report.extend(["The 34 <-> 63 GREMLIN pair was not present in the selected pair set.", ""])
    report.extend(
        [
            "## Top XRCC1 candidates",
            "",
            "| Rank | Pair | GREMLIN z | State A | State B | Class | ACE | Score |",
            "|---:|---|---:|---:|---:|---|---|---:|",
        ]
    )
    for rank, r in enumerate(xrcc1_rows[:10], start=1):
        report.append(
            f"| {rank} | {r['sequence_i']}<->{r['sequence_j']} | {r['gremlin_zscore']} | "
            f"{r['state_a_ca_distance']} | {r['state_b_ca_distance']} | {r['distance_class']} | "
            f"{r['ace_match_mode']} | {r['transition_anchor_score']} |"
        )
    (root / "xrcc1_transition_anchor_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(
        {
            "gremlin_pairs": len(gremlin_rows),
            "transition_anchor_candidates": len(top_anchor_rows),
            "ranking_rows": len(ranking_rows),
            "outputs": str(root),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PEG inverted coupling / transition-anchor atlas.")
    parser.add_argument("--atlas-dir", default="data/peg_transition_anchor_atlas")
    parser.add_argument("--top-n-per-candidate", type=int, default=100)
    parser.add_argument("--top-anchor-count", type=int, default=50)
    parser.add_argument("--min-gremlin-z", type=float, default=2.0)
    parser.add_argument("--min-sequence-separation", type=int, default=5)
    parser.add_argument("--close-threshold", type=float, default=12.0)
    parser.add_argument("--ace-tolerance", type=int, default=2)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
