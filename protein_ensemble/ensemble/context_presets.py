from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ContextPreset:
    preset_id: str
    display_name: str
    pH: float
    ionic_strength_mM: float
    redox_state: str
    compartment: str
    crowding: str
    ions: tuple[str, ...] = ()
    metals: tuple[str, ...] = ()
    ligands: tuple[str, ...] = ()
    partner_chain_assumption: str = "none"
    membrane_assumption: str = "none"
    antibody_mode: str = "none"
    notes: str = ""

    def to_imprint(self) -> dict[str, object]:
        data = asdict(self)
        data["context_imprint_id"] = self.preset_id
        data["ions"] = list(self.ions)
        data["metals"] = list(self.metals)
        data["ligands"] = list(self.ligands)
        return data


PRESETS: dict[str, ContextPreset] = {
    "default_cellular": ContextPreset(
        preset_id="default_cellular",
        display_name="Default Cellular",
        pH=7.2,
        ionic_strength_mM=150.0,
        redox_state="reducing",
        compartment="cytosol_like",
        crowding="moderate",
        ions=("K", "Na", "Mg", "Cl"),
        metals=("Mg",),
        notes="Generic intracellular soluble-protein context.",
    ),
    "intracellular": ContextPreset(
        preset_id="intracellular",
        display_name="Intracellular",
        pH=7.2,
        ionic_strength_mM=150.0,
        redox_state="reducing",
        compartment="intracellular",
        crowding="protein_rich",
        ions=("K", "Na", "Mg", "Cl", "phosphate"),
        metals=("Mg",),
        partner_chain_assumption="transient_partner_possible",
        notes="Crowded reducing intracellular context imprint.",
    ),
    "human_body_serum": ContextPreset(
        preset_id="human_body_serum",
        display_name="Human Body / Serum-Like",
        pH=7.4,
        ionic_strength_mM=155.0,
        redox_state="oxidizing",
        compartment="serum",
        crowding="protein_rich",
        ions=("Na", "K", "Ca", "Cl", "HCO3"),
        metals=("Ca", "Mg", "Zn"),
        partner_chain_assumption="serum_partner_possible",
        notes="Extracellular serum-like context with oxidizing disulfide support.",
    ),
    "extracellular": ContextPreset(
        preset_id="extracellular",
        display_name="Extracellular",
        pH=7.4,
        ionic_strength_mM=150.0,
        redox_state="oxidizing",
        compartment="extracellular",
        crowding="moderate",
        ions=("Na", "Ca", "Cl"),
        metals=("Ca", "Zn"),
        partner_chain_assumption="partner_possible",
        notes="Generic secreted or cell-surface protein context.",
    ),
    "acidic_endosomal": ContextPreset(
        preset_id="acidic_endosomal",
        display_name="Acidic / Endosomal",
        pH=5.5,
        ionic_strength_mM=170.0,
        redox_state="mildly_oxidizing",
        compartment="endosome",
        crowding="moderate",
        ions=("Na", "K", "Cl", "H"),
        metals=("Ca",),
        partner_chain_assumption="recycling_partner_possible",
        notes="Low-pH endosomal/recycling context.",
    ),
    "lysosomal": ContextPreset(
        preset_id="lysosomal",
        display_name="Lysosomal",
        pH=4.8,
        ionic_strength_mM=180.0,
        redox_state="mildly_oxidizing",
        compartment="lysosome",
        crowding="protein_rich",
        ions=("Na", "K", "Cl", "H"),
        metals=("Ca", "Fe", "Zn"),
        partner_chain_assumption="protease_or_luminal_partner_possible",
        notes="Acidic lysosomal context imprint for low-pH stability and protease-rich compartments.",
    ),
    "tumor_microenvironment_like": ContextPreset(
        preset_id="tumor_microenvironment_like",
        display_name="Tumor Microenvironment-Like",
        pH=6.6,
        ionic_strength_mM=165.0,
        redox_state="mixed_redox",
        compartment="acidic_extracellular",
        crowding="high",
        ions=("Na", "K", "Ca", "Cl", "lactate"),
        metals=("Ca", "Zn"),
        partner_chain_assumption="matrix_or_receptor_partner_possible",
        notes="Acidic, crowded, protein-rich extracellular tumor-like context.",
    ),
    "membrane_like": ContextPreset(
        preset_id="membrane_like",
        display_name="Membrane-Like",
        pH=7.0,
        ionic_strength_mM=150.0,
        redox_state="mixed_redox",
        compartment="membrane_interface",
        crowding="high",
        ions=("Na", "K", "Ca", "Cl"),
        metals=("Ca", "Mg"),
        partner_chain_assumption="membrane_partner_possible",
        membrane_assumption="hydrophobic_interface",
        notes="Hydrophobic surface and membrane-interface compatible context.",
    ),
    "stable_soluble_antibody": ContextPreset(
        preset_id="stable_soluble_antibody",
        display_name="Stable Soluble Antibody",
        pH=7.4,
        ionic_strength_mM=150.0,
        redox_state="oxidizing",
        compartment="extracellular",
        crowding="moderate",
        ions=("Na", "Ca", "Cl"),
        metals=("Ca",),
        antibody_mode="stable_soluble",
        partner_chain_assumption="none",
        notes="Antibody stability context without explicit antigen binding.",
    ),
    "antigen_free": ContextPreset(
        preset_id="antigen_free",
        display_name="Antigen-Free Antibody",
        pH=7.4,
        ionic_strength_mM=150.0,
        redox_state="oxidizing",
        compartment="extracellular",
        crowding="moderate",
        ions=("Na", "Ca", "Cl"),
        metals=("Ca",),
        antibody_mode="antigen_free",
        partner_chain_assumption="none",
        notes="Antibody-like context with no explicit antigen interface.",
    ),
    "antibody_antigen_facing": ContextPreset(
        preset_id="antibody_antigen_facing",
        display_name="Antibody / Antigen-Facing",
        pH=7.4,
        ionic_strength_mM=150.0,
        redox_state="oxidizing",
        compartment="extracellular",
        crowding="protein_rich",
        ions=("Na", "Ca", "Cl"),
        metals=("Ca", "Zn"),
        antibody_mode="antigen_facing",
        partner_chain_assumption="antigen_bound_or_nearby",
        notes="Antibody CDR/antigen-facing context with interface support.",
    ),
    "antigen_bound": ContextPreset(
        preset_id="antigen_bound",
        display_name="Antigen-Bound",
        pH=7.4,
        ionic_strength_mM=150.0,
        redox_state="oxidizing",
        compartment="extracellular_complex",
        crowding="protein_rich",
        ions=("Na", "Ca", "Cl"),
        metals=("Ca", "Zn"),
        antibody_mode="antigen_bound",
        partner_chain_assumption="bound_partner",
        notes="Protein-rich bound-interface context, useful for antibodies.",
    ),
    "acidic_endosomal_recycling": ContextPreset(
        preset_id="acidic_endosomal_recycling",
        display_name="Acidic Endosomal / Recycling",
        pH=5.8,
        ionic_strength_mM=170.0,
        redox_state="mildly_oxidizing",
        compartment="endosomal_recycling",
        crowding="protein_rich",
        ions=("Na", "K", "Cl", "H"),
        metals=("Ca",),
        antibody_mode="acidic_recycling",
        partner_chain_assumption="FcRn_or_recycling_partner_possible",
        notes="Antibody recycling and low-pH stability context.",
    ),
    "tumor_like_extracellular": ContextPreset(
        preset_id="tumor_like_extracellular",
        display_name="Tumor-Like Extracellular",
        pH=6.6,
        ionic_strength_mM=165.0,
        redox_state="mixed_redox",
        compartment="tumor_extracellular",
        crowding="high",
        ions=("Na", "K", "Ca", "Cl", "lactate"),
        metals=("Ca", "Zn"),
        antibody_mode="tumor_extracellular",
        partner_chain_assumption="tumor_antigen_or_matrix_partner_possible",
        notes="Antibody/protein context for acidic crowded tumor extracellular space.",
    ),
    "high_ph_engineering_test": ContextPreset(
        preset_id="high_ph_engineering_test",
        display_name="High-pH Engineering Test",
        pH=8.8,
        ionic_strength_mM=120.0,
        redox_state="oxidizing",
        compartment="engineering_buffer",
        crowding="low",
        ions=("Na", "Cl"),
        antibody_mode="high_ph_stress_test",
        notes="Stress-test context for pH-sensitive conformational ranking.",
    ),
    "crowded_protein_rich": ContextPreset(
        preset_id="crowded_protein_rich",
        display_name="Crowded Protein-Rich Environment",
        pH=7.2,
        ionic_strength_mM=180.0,
        redox_state="mixed_redox",
        compartment="crowded_solution",
        crowding="very_high",
        ions=("Na", "K", "Mg", "Cl"),
        metals=("Mg", "Zn"),
        partner_chain_assumption="many_transient_partners",
        notes="High-crowding context emphasizing contact and packing compatibility.",
    ),
    "thermophile_like": ContextPreset(
        preset_id="thermophile_like",
        display_name="Thermophile-Like",
        pH=7.5,
        ionic_strength_mM=180.0,
        redox_state="mixed_redox",
        compartment="thermophile_cytosol_like",
        crowding="protein_rich",
        ions=("K", "Na", "Mg", "Cl", "phosphate"),
        metals=("Mg", "Mn", "Zn"),
        partner_chain_assumption="oligomeric_stabilization_possible",
        notes="Ecological imprint for compact, ion-supported, oligomer-friendly thermophile proteins; not a simulation temperature.",
    ),
    "halophile_like": ContextPreset(
        preset_id="halophile_like",
        display_name="Halophile-Like",
        pH=7.2,
        ionic_strength_mM=450.0,
        redox_state="mixed_redox",
        compartment="high_salt_cytosol_like",
        crowding="protein_rich",
        ions=("K", "Na", "Mg", "Cl"),
        metals=("Mg",),
        partner_chain_assumption="salt_stabilized_partner_possible",
        notes="High-ionic-strength ecological imprint for halophile-like proteins.",
    ),
    "acidophile_like": ContextPreset(
        preset_id="acidophile_like",
        display_name="Acidophile-Like",
        pH=4.2,
        ionic_strength_mM=220.0,
        redox_state="mixed_redox",
        compartment="acidic_environment",
        crowding="moderate",
        ions=("H", "Na", "K", "Cl", "sulfate"),
        metals=("Fe", "Mg", "Zn"),
        partner_chain_assumption="acid_stabilized_partner_possible",
        notes="Low-pH ecological imprint for acidophile-like proteins.",
    ),
    "deep_sea_like": ContextPreset(
        preset_id="deep_sea_like",
        display_name="Deep-Sea-Like",
        pH=7.6,
        ionic_strength_mM=520.0,
        redox_state="mixed_redox",
        compartment="marine_high_pressure_like",
        crowding="moderate",
        ions=("Na", "K", "Mg", "Ca", "Cl", "sulfate"),
        metals=("Mg", "Ca", "Zn"),
        partner_chain_assumption="pressure_adapted_partner_possible",
        notes="Marine/deep-sea context imprint for salt-rich pressure-adapted systems; not explicit pressure simulation.",
    ),
}

ALIASES = {
    "default": "default_cellular",
    "cellular": "default_cellular",
    "cytosol": "intracellular",
    "inside_cell": "intracellular",
    "serum": "human_body_serum",
    "serum_like": "human_body_serum",
    "human-body": "human_body_serum",
    "human_body": "human_body_serum",
    "acidic": "acidic_endosomal",
    "endosomal": "acidic_endosomal",
    "lysosome": "lysosomal",
    "tumor": "tumor_microenvironment_like",
    "membrane": "membrane_like",
    "antibody": "stable_soluble_antibody",
    "antibody_stable": "stable_soluble_antibody",
    "antigen-free": "antigen_free",
    "antigen_free_antibody": "antigen_free",
    "antibody_antigen": "antibody_antigen_facing",
    "recycling": "acidic_endosomal_recycling",
    "high_ph": "high_ph_engineering_test",
    "crowded": "crowded_protein_rich",
    "thermophile": "thermophile_like",
    "halophile": "halophile_like",
    "acidophile": "acidophile_like",
    "deep_sea": "deep_sea_like",
    "deep-sea": "deep_sea_like",
}


def normalize_preset_id(value: str) -> str:
    key = str(value or "default_cellular").strip().lower().replace(" ", "_")
    key = ALIASES.get(key, key)
    if key == "custom":
        return key
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown context preset '{value}'. Valid presets: {valid}")
    return key


def split_csv(value: str | None) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def build_context_imprint(
    preset_id: str = "default_cellular",
    *,
    pH: float | None = None,
    ionic_strength_mM: float | None = None,
    redox_state: str | None = None,
    ions: tuple[str, ...] | None = None,
    metals: tuple[str, ...] | None = None,
    ligands: tuple[str, ...] | None = None,
    crowding: str | None = None,
    partner_chain_assumption: str | None = None,
    membrane_assumption: str | None = None,
) -> ContextPreset:
    normalized = normalize_preset_id(preset_id)
    base = PRESETS["default_cellular"] if normalized == "custom" else PRESETS[normalized]
    final = replace(
        base,
        preset_id=normalized if normalized != "custom" else "custom_user_defined",
        display_name=base.display_name if normalized != "custom" else "Custom User-Defined",
        pH=base.pH if pH is None else float(pH),
        ionic_strength_mM=base.ionic_strength_mM if ionic_strength_mM is None else float(ionic_strength_mM),
        redox_state=base.redox_state if redox_state is None else redox_state,
        ions=base.ions if ions is None else ions,
        metals=base.metals if metals is None else metals,
        ligands=base.ligands if ligands is None else ligands,
        crowding=base.crowding if crowding is None else crowding,
        partner_chain_assumption=base.partner_chain_assumption if partner_chain_assumption is None else partner_chain_assumption,
        membrane_assumption=base.membrane_assumption if membrane_assumption is None else membrane_assumption,
    )
    return final


def write_context_imprint(path: str | Path, preset: ContextPreset) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(preset.to_imprint(), indent=2, sort_keys=True), encoding="utf-8")
