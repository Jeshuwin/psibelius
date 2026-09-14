from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.coordinate_ensemble_corpus import build_coordinate_training_corpus


class CoordinateEnsembleCorpusTests(unittest.TestCase):
    def _record(self, path: Path, sequence: str, torsion_offset: float) -> None:
        length = len(sequence)
        coords = np.zeros((length, 4, 3), dtype=np.float32)
        for index in range(length):
            coords[index, :, 0] = index * 3.8
            coords[index, :, 1] = np.arange(4) * 0.2
        angles = np.full((length, 3), -1.0 + torsion_offset, dtype=np.float32)
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
        mask = ~np.isnan(angles)
        sincos = np.zeros((length, 3, 2), dtype=np.float32)
        sincos[..., 0] = np.where(mask, np.sin(angles), 0.0)
        sincos[..., 1] = np.where(mask, np.cos(angles), 0.0)
        np.savez_compressed(path, sequence=np.asarray(sequence), coords=coords, torsion_angles=angles, torsion_mask=mask, torsion_sincos=sincos, secondary_structure=np.asarray(["H"] * length))

    def test_same_sequence_records_share_a_nonleaky_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            geometry = source / "geometry_records"
            geometry.mkdir(parents=True)
            self._record(geometry / "a.npz", "ACDEFGHI", 0.0)
            self._record(geometry / "b.npz", "ACDEFGHI", 1.2)
            rows = [
                {"chain_key": "A_A", "pdb_id": "1AAA", "chain_id": "A", "uniprot_accession": "P00001", "sequence": "ACDEFGHI", "geometry_npz": str(geometry / "a.npz"), "resolution": "1.8", "context_scope": "biological_assembly_1", "assembly_class": "monomeric", "cluster_id": "family_a"},
                {"chain_key": "B_A", "pdb_id": "1AAB", "chain_id": "A", "uniprot_accession": "P00001", "sequence": "ACDEFGHI", "geometry_npz": str(geometry / "b.npz"), "resolution": "1.9", "context_scope": "biological_assembly_1", "assembly_class": "monomeric", "cluster_id": "family_a"},
            ]
            with (source / "corpus_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
                writer.writeheader()
                writer.writerows(rows)
            out = root / "out"
            metadata = build_coordinate_training_corpus(source_dirs=(source,), out_dir=out, basin_distance_threshold=0.1)
            self.assertEqual(metadata["coordinate_record_count"], 2)
            with (out / "coordinate_training_corpus.csv").open(encoding="utf-8", newline="") as handle:
                compiled = list(csv.DictReader(handle))
            self.assertEqual(len({row["split"] for row in compiled}), 1)
            self.assertEqual(len({row["same_sequence_group_id"] for row in compiled}), 1)
            self.assertEqual(len({row["empirical_basin_id"] for row in compiled}), 2)


if __name__ == "__main__":
    unittest.main()
