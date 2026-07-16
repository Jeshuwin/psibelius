from __future__ import annotations

import argparse
import json
from pathlib import Path

from protein_ensemble.simulation.openmm_prep import write_standard_protein_pdb


def _load_job(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _as_float(job: dict[str, object], key: str, default: float) -> float:
    try:
        return float(job.get(key, default))
    except (TypeError, ValueError):
        return default


def _as_int(job: dict[str, object], key: str, default: int) -> int:
    try:
        return int(float(job.get(key, default)))
    except (TypeError, ValueError):
        return default


def prepare_with_pdbfixer(pdb_path: str | Path, *, ph: float):
    """Load a stripped protein PDB and add missing standard atoms/hydrogens."""

    from pdbfixer import PDBFixer  # type: ignore

    fixer = PDBFixer(filename=str(pdb_path))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)
    return fixer.topology, fixer.positions


def prepare_without_pdbfixer(pdb_path: str | Path, *, forcefield, ph: float):
    from openmm import app

    pdb = app.PDBFile(str(pdb_path))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield, pH=ph)
    return modeller.topology, modeller.positions


def run_openmm_job(
    job_config: str | Path,
    *,
    steps: int | None = None,
    minimize_iterations: int | None = None,
    report_interval: int | None = None,
) -> dict[str, object]:
    from openmm import LangevinMiddleIntegrator, Platform, unit
    from openmm import app

    job = _load_job(job_config)
    run_dir = Path(str(job["run_dir"]))
    run_dir.mkdir(parents=True, exist_ok=True)

    prepared_pdb = Path(str(job["prepared_pdb_path"]))
    if not prepared_pdb.exists():
        summary = write_standard_protein_pdb(
            str(job["cif_path"]),
            str(job["chain_id"]),
            prepared_pdb,
        )
    else:
        summary = None

    forcefield = app.ForceField(str(job.get("forcefield", "amber14-all.xml")), str(job.get("water_model", "amber14/tip3pfb.xml")))
    ph = _as_float(job, "ph", 7.0)
    try:
        topology, positions = prepare_with_pdbfixer(prepared_pdb, ph=ph)
        prep_engine = "pdbfixer"
    except ImportError:
        topology, positions = prepare_without_pdbfixer(prepared_pdb, forcefield=forcefield, ph=ph)
        prep_engine = "openmm_modeller"

    system = forcefield.createSystem(
        topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
    )
    temperature = _as_float(job, "temperature_kelvin", 300.0) * unit.kelvin
    friction = _as_float(job, "friction_per_ps", 1.0) / unit.picosecond
    timestep = _as_float(job, "time_step_ps", 0.002) * unit.picoseconds
    integrator = LangevinMiddleIntegrator(temperature, friction, timestep)

    platform_name = str(job.get("platform", "CPU") or "CPU")
    try:
        platform = Platform.getPlatformByName(platform_name)
        simulation = app.Simulation(topology, system, integrator, platform)
    except Exception:
        platform = Platform.getPlatformByName("CPU")
        platform_name = "CPU"
        simulation = app.Simulation(topology, system, integrator, platform)
    simulation.context.setPositions(positions)

    minimize_max_iterations = minimize_iterations if minimize_iterations is not None else _as_int(job, "minimize_max_iterations", 100)
    if minimize_max_iterations > 0:
        simulation.minimizeEnergy(maxIterations=minimize_max_iterations)
    minimized_state = simulation.context.getState(getPositions=True, getEnergy=True)
    minimized_pdb = run_dir / "minimized.pdb"
    with minimized_pdb.open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(topology, minimized_state.getPositions(), handle)

    run_steps = steps if steps is not None else _as_int(job, "steps", 500)
    state_csv = run_dir / "state.csv"
    trajectory_pdb = run_dir / "trajectory.pdb"
    if run_steps > 0:
        interval = report_interval or max(1, run_steps // 10)
        simulation.reporters.append(
            app.StateDataReporter(
                str(state_csv),
                interval,
                step=True,
                potentialEnergy=True,
                temperature=True,
                speed=True,
                separator=",",
            )
        )
        simulation.reporters.append(app.PDBReporter(str(trajectory_pdb), interval))
        simulation.step(run_steps)

    final_state = simulation.context.getState(getPositions=True, getEnergy=True)
    final_pdb = run_dir / "final.pdb"
    with final_pdb.open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(topology, final_state.getPositions(), handle)

    result = {
        "job_id": job.get("job_id", ""),
        "job_config": str(job_config),
        "run_dir": str(run_dir),
        "prepared_pdb": str(prepared_pdb),
        "prepared_pdb_written": summary is not None,
        "prep_engine": prep_engine,
        "platform": platform_name,
        "steps": run_steps,
        "minimize_max_iterations": minimize_max_iterations,
        "minimized_pdb": str(minimized_pdb),
        "final_pdb": str(final_pdb),
        "state_csv": str(state_csv) if state_csv.exists() else "",
        "trajectory_pdb": str(trajectory_pdb) if trajectory_pdb.exists() else "",
        "minimized_potential_energy_kj_per_mol": minimized_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        "final_potential_energy_kj_per_mol": final_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
    }
    if summary is not None:
        result.update(
            {
                "prepared_atom_count": summary.atom_count,
                "prepared_residue_count": summary.residue_count,
                "prepared_skipped_residue_count": summary.skipped_residue_count,
            }
        )
    (run_dir / "openmm_run_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one Psibelius OpenMM protein-only smoke job.")
    parser.add_argument("job_config", type=Path)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--minimize-iterations", type=int, default=None)
    parser.add_argument("--report-interval", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_openmm_job(
        args.job_config,
        steps=args.steps,
        minimize_iterations=args.minimize_iterations,
        report_interval=args.report_interval,
    )
    print(f"Done: {result['job_id']} -> {result['run_dir']}")
    print(f"Final potential energy: {result['final_potential_energy_kj_per_mol']:.3f} kJ/mol")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
