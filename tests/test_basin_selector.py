from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.ensemble.basin_selector import (
    FEATURE_NAMES,
    candidate_feature_dict,
    feature_vector_from_dict,
    save_model,
    score_candidate_rows,
    train_ranker,
)
from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.ensemble.peg_inference import fallback_basin_template_rows, read_csv, run_peg_inference


class BasinSelectorTests(unittest.TestCase):
    def test_synthetic_ranker_learns_alternate_basin(self) -> None:
        preset = build_context_imprint("extracellular")
        sequence = "ACDEFGHIKLMNPQRSTVWYACDEFGHIK"
        candidates = fallback_basin_template_rows(
            sequence=sequence,
            query_id="toy",
            preset=preset,
            candidate_count=3,
        )
        rows = []
        for repeat in range(12):
            for candidate in candidates:
                features = candidate_feature_dict(candidate, sequence=sequence, preset=preset)
                target = 0.9 if candidate["basin_id"] == "B" else 0.15
                row = {
                    "target_score": target,
                    "fold_id": 1,
                    "group_key": f"toy_{repeat}",
                    **{name: features[name] for name in FEATURE_NAMES},
                }
                rows.append(row)

        model = train_ranker(rows, holdout_fold=0)
        scored, metadata = score_candidate_rows(
            sequence=sequence,
            preset=preset,
            candidate_rows=candidates,
            model=model,
        )

        self.assertEqual(scored[0]["basin_id"], "B")
        self.assertGreater(float(metadata["learned_top_score"]), float(metadata["learned_second_score"]))

    def test_peg_learned_mode_falls_back_when_model_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "peg"
            metadata = run_peg_inference(
                sequence="ACDEFGHIKLMNPQRSTVWY",
                out_dir=out_dir,
                context_preset=build_context_imprint("default_cellular"),
                num_candidates=2,
                fallback_mode="learned",
                model_path=Path(tmp) / "missing_model.json",
                max_plot_groups=1,
            )
            ranked = read_csv(out_dir / "ranked_ensemble.csv")

            self.assertIn("model_missing", metadata["mode"])
            self.assertEqual(len(ranked), 2)

    def test_peg_learned_mode_uses_supplied_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            preset = build_context_imprint("extracellular")
            sequence = "ACDEFGHIKLMNPQRSTVWYACDE"
            candidates = fallback_basin_template_rows(
                sequence=sequence,
                query_id="toy",
                preset=preset,
                candidate_count=3,
            )
            rows = []
            for repeat in range(10):
                for candidate in candidates:
                    features = candidate_feature_dict(candidate, sequence=sequence, preset=preset)
                    rows.append(
                        {
                            "target_score": 0.95 if candidate["basin_id"] == "B" else 0.1,
                            "fold_id": 1,
                            "group_key": f"toy_{repeat}",
                            **{name: features[name] for name in FEATURE_NAMES},
                        }
                    )
            model_path = tmp_path / "model.json"
            save_model(train_ranker(rows, holdout_fold=0), model_path)

            metadata = run_peg_inference(
                sequence=sequence,
                out_dir=tmp_path / "peg",
                context_preset=preset,
                num_candidates=3,
                fallback_mode="learned",
                model_path=model_path,
                learned_confidence_threshold=0.0,
                max_plot_groups=1,
            )

            self.assertIn("learned_fallback", metadata["mode"])


if __name__ == "__main__":
    unittest.main()
