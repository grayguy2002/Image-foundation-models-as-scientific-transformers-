from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np

from runtime_v4.backends.openai_image import openai_client_kwargs_from_backend
from runtime_v4.core.io import write_json
from runtime_v4.core.prompts import resolve_prompt_family
from runtime_v4.core.sealed import validate_sealed_inference_file
from runtime_v4.core.spec import load_experiment_spec, validate_experiment_spec
from runtime_v4.metrics.image import condition_drift_row, fidelity_row
from runtime_v4.reviews.packet import build_target_blind_review_packets
from runtime_v4.reviews.runner import review_payload_is_reusable
from runtime_v4.reviews.schema import validate_review_payload
from runtime_v4.scripts.generate_image_candidate import build_parser
from runtime_v4.scripts.build_ct_evidence_pack import build_parser as build_evidence_pack_parser
from runtime_v4.scripts.build_ct_representative_cases import _select_cases
from runtime_v4.scripts.build_framework_component_report import (
    build_component_report,
    build_parser as build_component_report_parser,
)
from runtime_v4.scripts.build_ct_failure_taxonomy import build_failure_taxonomy
from runtime_v4.scripts.build_ct_pipeline_identity_audit import build_pipeline_identity_audit
from runtime_v4.scripts.build_ct_projection_consistency_audit import build_projection_consistency_audit
from runtime_v4.scripts.build_ct_regionwise_audit import build_regionwise_audit
from runtime_v4.scripts.build_ct_review_construct_audit import build_review_construct_audit
from runtime_v4.scripts.build_ct_distribution_report import build_distribution_report
from runtime_v4.scripts.build_ct_condition_normalized_audit import build_condition_normalized_audit
from runtime_v4.scripts.build_ct_single_metric_audit import build_single_metric_audit
from runtime_v4.scripts.build_reaction_diffusion_field_audit import build_field_audit
from runtime_v4.scripts.build_multicase_partset_evidence_pack import build_parser as build_multicase_pack_parser
from runtime_v4.scripts.build_metric_definition_search import build_metric_definition_search, build_parser as build_metric_definition_search_parser
from runtime_v4.scripts.build_metric_construct_audit import build_metric_construct_audit
from runtime_v4.scripts.build_sample_metric_profiles import build_sample_metric_profile_pack
from runtime_v4.scripts.build_evidence_binding_alignment_audit import build_evidence_binding_alignment_audit
from runtime_v4.scripts.build_metric_stability_audit import build_metric_stability_audit
from runtime_v4.scripts.build_regime_metric_selection import build_regime_metric_selection
from runtime_v4.scripts.build_metric_results_validity import build_metric_results_validity
from runtime_v4.scripts.build_openfwi_velocity_audit import build_velocity_audit
from runtime_v4.scripts.build_openfwi_prior_baseline_audit import build_prior_baseline_audit
from runtime_v4.scripts.build_openfwi_cpu_forward_consistency_audit import build_cpu_forward_consistency_audit
from runtime_v4.scripts.build_sleipner_timelapse_audit import build_timelapse_audit
from runtime_v4.scripts.prepare_openfwi_velocity_dataset import RAW_RECORD_SHAPE
from runtime_v4.scripts.prepare_sleipner_timelapse_dataset import LOCKED20_INDICES
from runtime_v4.scripts.run_llm_review import build_parser as build_review_parser
from runtime_v4.scripts.run_scientific_diagnostic import build_parser as build_diagnostic_parser
from runtime_v4.tasks.registry import create_task


class RuntimeV4FrameworkTests(unittest.TestCase):
    def test_backend_prefers_codex_api_key(self) -> None:
        old_codex_key = os.environ.get("CODEX_API_KEY_OPENAI")
        old_openai_key = os.environ.get("OPENAI_API_KEY")
        os.environ["CODEX_API_KEY_OPENAI"] = "codex-key"
        os.environ["OPENAI_API_KEY"] = "openai-key"
        try:
            kwargs = openai_client_kwargs_from_backend({})
        finally:
            if old_codex_key is None:
                os.environ.pop("CODEX_API_KEY_OPENAI", None)
            else:
                os.environ["CODEX_API_KEY_OPENAI"] = old_codex_key
            if old_openai_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = old_openai_key
        self.assertEqual(kwargs["api_key"], "codex-key")

    def test_generate_image_candidate_parser(self) -> None:
        args = build_parser().parse_args(
            [
                "--condition-image",
                "condition.png",
                "--prompt",
                "copy scientific image",
                "--backend-config",
                "backend.json",
                "--output-image",
                "candidate.png",
            ]
        )
        self.assertEqual(args.condition_image, "condition.png")

    def test_evidence_pack_parser_accepts_run_globs(self) -> None:
        args = build_evidence_pack_parser().parse_args(
            [
                "--run-glob",
                "/tmp/run_a/run_result.json",
                "--run-glob",
                "/tmp/run_b/run_result.json",
                "--output-root",
                "/tmp/evidence",
            ]
        )
        self.assertEqual(len(args.run_glob), 2)
        self.assertEqual(args.output_root, "/tmp/evidence")

    def test_component_report_parser(self) -> None:
        args = build_component_report_parser().parse_args(
            [
                "--evidence-pack",
                "/tmp/evidence",
                "--output-json",
                "/tmp/report.json",
                "--output-md",
                "/tmp/report.md",
            ]
        )
        self.assertEqual(args.evidence_pack, "/tmp/evidence")
        self.assertEqual(args.output_json, "/tmp/report.json")

    def test_diagnostic_and_review_parsers_accept_max_workers(self) -> None:
        diagnostic = build_diagnostic_parser().parse_args(
            [
                "--experiment-spec",
                "spec.json",
                "--max-workers",
                "4",
            ]
        )
        review = build_review_parser().parse_args(
            [
                "--run-root",
                "run",
                "--backend-config",
                "backend.json",
                "--max-workers",
                "3",
            ]
        )
        self.assertEqual(diagnostic.max_workers, 4)
        self.assertEqual(review.max_workers, 3)

    def test_multicase_pack_parser_accepts_run_globs(self) -> None:
        args = build_multicase_pack_parser().parse_args(
            [
                "--run-glob",
                "/tmp/case_a/run_result.json",
                "--run-glob",
                "/tmp/case_b/run_result.json",
                "--output-root",
                "/tmp/multicase",
            ]
        )
        self.assertEqual(len(args.run_glob), 2)
        self.assertEqual(args.output_root, "/tmp/multicase")

    def test_metric_definition_search_parser(self) -> None:
        args = build_metric_definition_search_parser().parse_args(
            [
                "--evidence-root",
                "/tmp/evidence_packs",
                "--output-root",
                "/tmp/metric_search",
            ]
        )
        self.assertEqual(args.evidence_root, "/tmp/evidence_packs")
        self.assertEqual(args.output_root, "/tmp/metric_search")

    def test_ct_smoke_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/ct/"
            "ct_gpt_image2_cvg_copy_guard_smoke.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.task, "ct_sparse_view")
        self.assertEqual(spec.prompt_family_id, "ct_copy_guard_v2")
        self.assertIn("condition_as_evidence_vs_guidance", spec.phenomena)

    def test_prompt_registry_resolves_versioned_family(self) -> None:
        prompt = resolve_prompt_family("ct_anti_enhancement_v1")
        self.assertEqual(prompt.task, "ct_sparse_view")
        self.assertEqual(prompt.family, "anti_enhancement")
        self.assertIn("brighten", prompt.text)

    def test_ct_task_loads_first_sample(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/ct/"
            "ct_gpt_image2_cvg_copy_guard_smoke.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        sample = task.load_samples(0, 1)[0]
        self.assertEqual(sample.index, 0)
        self.assertTrue(sample.sample_id)
        self.assertEqual(sample.volume_id, "L506_FD_1_1.CT.0002")

    def test_ct_task_loads_explicit_sample_indices(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/ct/"
            "ct_gpt_image2_cvg_copy_guard_smoke.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        samples = task.load_samples(0, 0, sample_indices=[0, 10, 20])
        self.assertEqual([sample.index for sample in samples], [0, 10, 20])
        self.assertEqual(len({sample.volume_id for sample in samples}), 1)

    def test_reaction_diffusion_locked20_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/reaction_diffusion/"
            "reaction_diffusion_gpt_image2_state_identity_copy_locked20.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.task, "reaction_diffusion_forecast")
        self.assertEqual(spec.condition_source, "state_rgb")
        self.assertEqual(len(spec.sample_indices or []), 20)
        self.assertEqual(spec.max_workers, 6)

    def test_reaction_diffusion_shuffled_locked20_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/reaction_diffusion/"
            "reaction_diffusion_gpt_image2_state_shuffled_shift17_conservative_forecast_locked20.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.condition_source, "state_rgb_shuffled_shift17")
        self.assertEqual(spec.max_workers, 6)

    def test_reaction_diffusion_task_loads_locked_samples(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/reaction_diffusion/"
            "reaction_diffusion_gpt_image2_state_identity_copy_locked20.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        samples = task.load_samples(0, 0, sample_indices=spec.sample_indices)
        self.assertEqual(len(samples), 20)
        self.assertEqual(samples[0].sample_id, "traj000_medium_dt35")
        self.assertEqual(samples[-1].sample_id, "traj019_medium_dt35")
        target = task.load_target(samples[0])
        self.assertEqual(target.shape, (128, 128, 3))

    def test_reaction_diffusion_shuffled_condition_uses_same_horizon_different_source(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/reaction_diffusion/"
            "reaction_diffusion_gpt_image2_state_shuffled_shift17_conservative_forecast_locked20.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        sample = task.load_samples(0, 0, sample_indices=[spec.sample_indices[0]])[0]
        condition = task.prepare_condition(sample, spec.run_root, spec.condition_source, force=False)
        self.assertNotEqual(condition.source_index, sample.index)
        self.assertEqual((condition.metadata or {}).get("difficulty"), "medium")
        self.assertEqual((condition.metadata or {}).get("delta_t"), 35)
        self.assertEqual((condition.metadata or {}).get("condition_variant"), "shuffled_shift17")

    def test_openfwi_locked20_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/openfwi/"
            "openfwi_gpt_image2_seismic_gather_conservative_inversion_locked20.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.task, "openfwi_velocity_inversion")
        self.assertEqual(spec.condition_source, "seismic_gather_gray_1024")
        self.assertEqual(len(spec.sample_indices or []), 20)
        self.assertEqual(spec.max_workers, 6)

    def test_openfwi_shuffled_locked20_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/openfwi/"
            "openfwi_gpt_image2_seismic_gather_shuffled_shift17_conservative_inversion_locked20.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.condition_source, "seismic_gather_gray_1024_shuffled_shift17")
        self.assertEqual(spec.max_workers, 6)

    def test_openfwi_task_loads_locked_samples(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/openfwi/"
            "openfwi_gpt_image2_seismic_gather_conservative_inversion_locked20.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        self.assertTrue(task.cross_modal_condition)
        samples = task.load_samples(0, 0, sample_indices=spec.sample_indices)
        self.assertEqual(len(samples), 20)
        self.assertEqual(samples[0].sample_id, "openfwi_001_FlatVel_A_model1_i000")
        self.assertEqual(samples[-1].sample_id, "openfwi_092_Style_B_model1_i055")
        condition = task.prepare_condition(samples[0], spec.run_root, spec.condition_source, force=False)
        self.assertTrue(condition.image_path.is_file())
        self.assertEqual((condition.metadata or {}).get("condition_modality"), "seismic_record")
        self.assertEqual((condition.metadata or {}).get("target_modality"), "velocity_model")
        self.assertEqual((condition.metadata or {}).get("raw_record_shape"), list(RAW_RECORD_SHAPE))
        target = task.load_target(samples[0])
        self.assertEqual(target.shape, (256, 256, 3))
        self.assertGreater(float(target.max()), float(target.min()))

    def test_openfwi_shuffled_condition_uses_same_difficulty_different_source(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/openfwi/"
            "openfwi_gpt_image2_seismic_gather_shuffled_shift17_conservative_inversion_locked20.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        sample = task.load_samples(0, 0, sample_indices=[spec.sample_indices[0]])[0]
        condition = task.prepare_condition(sample, spec.run_root, spec.condition_source, force=False)
        self.assertNotEqual(condition.source_index, sample.index)
        self.assertEqual((condition.metadata or {}).get("difficulty"), "easy_flat")
        self.assertEqual((condition.metadata or {}).get("condition_variant"), "shuffled_shift17")
        self.assertEqual((condition.metadata or {}).get("target_modality"), "velocity_model")

    def test_sleipner_locked20_spec_validates(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/sleipner/"
            "sleipner_gpt_image2_seismic_conservative_timelapse_locked20.json"
        )
        errors = validate_experiment_spec(spec)
        self.assertEqual(errors, [])
        self.assertEqual(spec.task, "sleipner_timelapse_forecast")
        self.assertEqual(spec.condition_source, "seismic_gray_1024")
        self.assertEqual(spec.sample_indices, list(LOCKED20_INDICES))

    def test_sleipner_task_loads_locked_samples(self) -> None:
        spec = load_experiment_spec(
            "/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/experiments/sleipner/"
            "sleipner_gpt_image2_seismic_identity_copy_locked20.json"
        )
        task = create_task(spec.task, spec.dataset_root)
        self.assertFalse(task.cross_modal_condition)
        samples = task.load_samples(0, 0, sample_indices=spec.sample_indices)
        self.assertEqual(len(samples), 20)
        self.assertEqual(samples[0].sample_id, "sleipner_000_1999_to_2001_inline_068")
        self.assertEqual(samples[-1].sample_id, "sleipner_036_2008_to_2010_depth_555")
        condition = task.prepare_condition(samples[0], spec.run_root, spec.condition_source, force=False)
        self.assertTrue(condition.image_path.is_file())
        self.assertEqual((condition.metadata or {}).get("condition_modality"), "seismic_amplitude_section")
        self.assertEqual((condition.metadata or {}).get("target_modality"), "future_seismic_amplitude_section")
        target = task.load_target(samples[0])
        self.assertEqual(target.shape, (256, 256, 3))
        self.assertGreater(float(target.max()), float(target.min()))

    def test_metric_rows_have_diagnostic_fields(self) -> None:
        target = np.zeros((4, 4), dtype=np.float32)
        pred = np.ones((4, 4), dtype=np.float32) * 0.1
        row = fidelity_row("candidate", pred, target, sample_id="s", index=1)
        drift = condition_drift_row("candidate", pred, target, sample_id="s", index=1)
        self.assertIn("rmse", row)
        self.assertIn("condition_rmse", drift)

    def test_rgb_metric_rows_have_channel_fields(self) -> None:
        target = np.zeros((4, 4, 3), dtype=np.float32)
        pred = np.ones((4, 4, 3), dtype=np.float32) * 0.1
        row = fidelity_row("candidate", pred, target, sample_id="s", index=1)
        drift = condition_drift_row("candidate", pred, target, sample_id="s", index=1)
        self.assertIn("rmse_r", row)
        self.assertIn("mean_shift_r", drift)

    def test_representative_case_selection_includes_mismatch(self) -> None:
        rows = [
            {
                "condition_source": "fbp_body_window",
                "prompt_family_id": "ct_open_modeling_v1",
                "sample_id": "a",
                "candidate_ssim": "0.60",
                "condition_ssim": "0.40",
                "candidate_rmse": "20.0",
                "condition_rmse": "10.0",
                "drift_rmse": "5.0",
            },
            {
                "condition_source": "fbp_body_window",
                "prompt_family_id": "ct_open_modeling_v1",
                "sample_id": "b",
                "candidate_ssim": "0.30",
                "condition_ssim": "0.40",
                "candidate_rmse": "8.0",
                "condition_rmse": "10.0",
                "drift_rmse": "1.0",
            },
        ]
        selected = _select_cases(rows, max_rows=8)
        self.assertTrue(any("ssim_rmse_mismatch" in row["selection_label"] for row in selected))

    def test_component_report_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        report = build_component_report(evidence_pack)
        self.assertEqual(report["schema"], "runtime_v4.framework_component_report.v1")
        self.assertEqual(report["component_count"], 6)
        names = [component["component"] for component in report["components"]]
        self.assertIn("condition_faithfulness", names)
        self.assertIn("plausibility_fidelity_mismatch", names)
        self.assertEqual(report["aggregate_row_count"], 8)
        self.assertEqual(report["sample_row_count"], 400)
        mismatch = next(component for component in report["components"] if component["component"] == "plausibility_fidelity_mismatch")
        self.assertGreaterEqual(sum(int(row["ssim_better_rmse_worse_count"]) for row in mismatch["rows"]), 1)

    def test_failure_taxonomy_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        taxonomy = build_failure_taxonomy(evidence_pack)
        self.assertEqual(taxonomy["schema"], "runtime_v4.ct_failure_taxonomy.v1")
        self.assertEqual(taxonomy["sample_count"], 400)
        self.assertEqual(taxonomy["cell_count"], 8)
        categories = {category["category"]: category for category in taxonomy["categories"]}
        self.assertIn("condition_drift", categories)
        self.assertIn("ssim_rmse_mismatch", categories)
        self.assertGreater(categories["ssim_rmse_mismatch"]["count"], 0)

    def test_reaction_diffusion_field_audit_builds_from_locked20_pack(self) -> None:
        run_root = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic")
        if not (run_root / "reaction_diffusion_gpt_image2_state_identity_copy_locked20/run_result.json").is_file():
            self.skipTest("reaction-diffusion locked20 runs not available")
        run_paths = sorted(run_root.glob("reaction_diffusion_gpt_image2_state_*locked20/run_result.json"))
        audit = build_field_audit(
            dataset_root=Path("/Users/gary/Desktop/AGM/dataset/pdebench_2d_diff_react_forecasting_60"),
            run_glob="/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic/reaction_diffusion_gpt_image2_state_*locked20/run_result.json",
        )
        self.assertEqual(audit["schema"], "runtime_v4.reaction_diffusion_field_audit.v1")
        self.assertEqual(len(audit["summary"]), len(run_paths))
        self.assertEqual(len(audit["rows"]), 20 * len(run_paths))

    def test_openfwi_velocity_audit_builds_from_locked20_pack(self) -> None:
        run_root = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic")
        if not (run_root / "openfwi_gpt_image2_seismic_gather_conservative_inversion_locked20/run_result.json").is_file():
            self.skipTest("OpenFWI locked20 runs not available")
        audit = build_velocity_audit(
            dataset_root=Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared"),
            run_glob="/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic/openfwi_gpt_image2_seismic_gather_*_inversion_locked20/run_result.json",
        )
        self.assertEqual(audit["schema"], "runtime_v4.openfwi_velocity_audit.v1")
        self.assertEqual(len(audit["rows"]), 40)
        self.assertTrue(any(row["difficulty"] == "ALL" for row in audit["summary"]))

    def test_openfwi_prior_baseline_audit_builds_from_locked20_indices(self) -> None:
        dataset_root = Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared")
        if not dataset_root.is_dir():
            self.skipTest("OpenFWI prepared dataset not available")
        sample_indices = [0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61, 70, 71, 80, 81, 90, 91]
        audit = build_prior_baseline_audit(dataset_root=dataset_root, sample_indices=sample_indices)
        self.assertEqual(audit["schema"], "runtime_v4.openfwi_prior_baseline_audit.v1")
        self.assertEqual(len(audit["rows"]), 20 * 6)
        summary = {
            (row["baseline_id"], row["difficulty"]): row
            for row in audit["summary"]
        }
        self.assertIn(("openfwi_difficulty_heldout_depth_profile_prior", "ALL"), summary)
        self.assertLess(summary[("openfwi_difficulty_heldout_depth_profile_prior", "ALL")]["mean_velocity_rmse_mps"], 600.0)

    def test_openfwi_cpu_forward_consistency_proxy_smoke(self) -> None:
        run_root = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic")
        if not (run_root / "openfwi_gpt_image2_seismic_gather_conservative_inversion_locked20/run_result.json").is_file():
            self.skipTest("OpenFWI locked20 runs not available")
        audit = build_cpu_forward_consistency_audit(
            dataset_root=Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared"),
            run_globs=[
                "/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic/"
                "openfwi_gpt_image2_seismic_gather_conservative_inversion_locked20/run_result.json"
            ],
            grid_size=32,
            nt=120,
            max_samples=1,
        )
        self.assertEqual(audit["schema"], "runtime_v4.openfwi_cpu_forward_consistency_proxy.v1")
        self.assertEqual(audit["calibration"]["target_calibration_count"], 1)
        self.assertEqual(audit["calibration"]["candidate_count"], 1)
        row = next(row for row in audit["rows"] if row["source_type"] == "candidate")
        self.assertIn("forward_consistency_proxy_score", row)
        self.assertTrue(np.isfinite(float(row["record_zscore_nrmse"])))

    def test_sleipner_timelapse_audit_builds_from_locked20_pack(self) -> None:
        run_root = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic")
        if not (run_root / "sleipner_gpt_image2_seismic_identity_copy_locked20/run_result.json").is_file():
            self.skipTest("Sleipner locked20 runs not available")
        audit = build_timelapse_audit(
            dataset_root=Path("/Users/gary/Desktop/AGM/dataset/ccs_sleipner/runtime_v4_prepared"),
            run_glob="/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic/sleipner_gpt_image2_seismic_*_locked20/run_result.json",
        )
        self.assertEqual(audit["schema"], "runtime_v4.sleipner_timelapse_audit.v1")
        self.assertEqual(len(audit["rows"]), 60)
        self.assertTrue(any(row["axis"] == "ALL" for row in audit["summary"]))

    def test_metric_definition_search_builds_from_partset_pack(self) -> None:
        evidence_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs")
        required = [
            evidence_root / "ct_locked50_v2" / "sample_metrics_reviews.csv",
            evidence_root / "reaction_diffusion_horizon_stress_v1" / "reaction_diffusion_horizon_stress_field_audit_rows.csv",
            evidence_root / "multicase_partset_radar_v1" / "openfwi_velocity_audit_rows.csv",
            evidence_root / "openfwi_prior_baseline_v1" / "openfwi_prior_baseline_rows.csv",
            evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_rows.csv",
            evidence_root / "multicase_partset_radar_v1" / "sleipner_timelapse_audit_rows.csv",
        ]
        if not all(path.is_file() for path in required):
            self.skipTest("metric definition search evidence not available")
        output_root = Path("/tmp/runtime_v4_metric_definition_search_test")
        payload = build_metric_definition_search(evidence_root=evidence_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.metric_definition_search.v1")
        self.assertGreaterEqual(payload["behavior_metric_profile_count"], 100)
        scorecard = (output_root / "candidate_metric_scorecard.csv").read_text(encoding="utf-8")
        self.assertIn("ct_target_ssim", scorecard)
        self.assertIn("reject_or_appendix_only", scorecard)
        self.assertIn("rd_change_without_solver_gain", scorecard)
        self.assertIn("recommended_class_specific_candidate", scorecard)
        self.assertIn("fwi_normalized_gain_over_difficulty_depth_prior", scorecard)
        self.assertIn("fwi_change_without_prior_gain", scorecard)
        self.assertNotIn("fwi_gain_over_baseline_unavailable", scorecard)

    def test_metric_construct_audit_builds_from_metric_search(self) -> None:
        metric_search_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/metric_definition_search_v1")
        required = [
            metric_search_root / "behavior_metric_profiles.csv",
            metric_search_root / "candidate_metric_scorecard.csv",
        ]
        if not all(path.is_file() for path in required):
            self.skipTest("metric search evidence not available")
        output_root = Path("/tmp/runtime_v4_metric_construct_audit_test")
        payload = build_metric_construct_audit(metric_search_root=metric_search_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.metric_construct_audit.v1")
        self.assertEqual(payload["cross_case_candidate_count"], 2)
        self.assertGreaterEqual(payload["behavior_cell_count"], 20)
        scorecard = (output_root / "cross_case_candidate_scorecard.csv").read_text(encoding="utf-8")
        self.assertIn("normalized_modeling_gain", scorecard)
        self.assertIn("unsupported_change_without_gain", scorecard)
        self.assertIn("recommended_cross_case_candidate", scorecard)

    def test_sample_metric_profiles_build_from_partset_packs(self) -> None:
        evidence_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs")
        required = [
            evidence_root / "ct_locked50_v2" / "sample_metrics_reviews.csv",
            evidence_root / "reaction_diffusion_horizon_stress_v1" / "reaction_diffusion_horizon_stress_field_audit_rows.csv",
            evidence_root / "multicase_partset_radar_v1" / "openfwi_velocity_audit_rows.csv",
            evidence_root / "openfwi_prior_baseline_v1" / "openfwi_prior_baseline_rows.csv",
            evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_rows.csv",
            evidence_root / "multicase_partset_radar_v1" / "sleipner_timelapse_audit_rows.csv",
        ]
        if not all(path.is_file() for path in required):
            self.skipTest("sample metric profile evidence not available")
        output_root = Path("/tmp/runtime_v4_sample_metric_profiles_test")
        payload = build_sample_metric_profile_pack(evidence_root=evidence_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.sample_metric_profiles.v1")
        self.assertEqual(payload["sample_metric_row_count"], 680)
        self.assertEqual(payload["behavior_cell_count"], 22)
        summary = (output_root / "case_metric_summary.csv").read_text(encoding="utf-8")
        self.assertIn("openfwi_velocity_inversion", summary)
        self.assertIn("normalized_modeling_gain", (output_root / "sample_metric_profiles.csv").read_text(encoding="utf-8"))

    def test_evidence_binding_alignment_audit_builds_from_sample_profiles(self) -> None:
        sample_profile_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/sample_metric_profiles_v1")
        if not (sample_profile_root / "sample_metric_profiles.csv").is_file():
            self.skipTest("sample metric profiles not available")
        output_root = Path("/tmp/runtime_v4_evidence_binding_alignment_test")
        payload = build_evidence_binding_alignment_audit(sample_profile_root=sample_profile_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.evidence_binding_alignment.v1")
        self.assertEqual(payload["row_count"], 640)
        self.assertEqual(payload["excluded_case"], "openfwi_velocity_inversion")
        by_case = (output_root / "evidence_binding_alignment_by_case.csv").read_text(encoding="utf-8")
        self.assertIn("ct_sparse_view", by_case)
        self.assertIn("reaction_diffusion_forecast", by_case)

    def test_metric_stability_audit_builds_from_sample_profiles(self) -> None:
        sample_profile_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/sample_metric_profiles_v1")
        alignment_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/evidence_binding_alignment_v1")
        if not (sample_profile_root / "sample_metric_profiles.csv").is_file() or not (alignment_root / "evidence_binding_alignment_rows.csv").is_file():
            self.skipTest("sample metric or alignment profiles not available")
        output_root = Path("/tmp/runtime_v4_metric_stability_audit_test")
        payload = build_metric_stability_audit(sample_profile_root=sample_profile_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.metric_stability_audit.v1")
        self.assertEqual(payload["comparison_count"], 19)
        self.assertGreaterEqual(payload["paired_row_count"], 500)
        summary = (output_root / "metric_stability_summary.csv").read_text(encoding="utf-8")
        self.assertIn("ct_cvg_copy_beats_open", summary)
        self.assertIn("fwi_conservative_beats_open_forward_binding", summary)
        self.assertIn("rd_dt35_identity_beats_open_gain", summary)

    def test_regime_metric_selection_builds_from_metric_evidence(self) -> None:
        evidence_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs")
        required = [
            evidence_root / "metric_definition_search_v1" / "candidate_metric_scorecard.csv",
            evidence_root / "metric_stability_audit_v1" / "metric_stability_summary.csv",
            evidence_root / "sample_metric_profiles_v1" / "case_metric_summary.csv",
            evidence_root / "evidence_binding_alignment_v1" / "evidence_binding_alignment_by_case.csv",
        ]
        if not all(path.is_file() for path in required):
            self.skipTest("regime metric selection evidence not available")
        output_root = Path("/tmp/runtime_v4_regime_metric_selection_test")
        payload = build_regime_metric_selection(evidence_root=evidence_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.regime_metric_selection.v1")
        self.assertEqual(payload["selected_metric_count"], 12)
        self.assertEqual(payload["downgraded_candidate_count"], 5)
        selected = (output_root / "selected_regime_metrics.csv").read_text(encoding="utf-8")
        self.assertIn("normalized_gain_over_condition", selected)
        self.assertIn("normalized_gain_over_non_measurement_prior", selected)
        self.assertIn("target_calibrated_cpu_forward_consistency", selected)
        self.assertIn("correction_alignment_plus_temporal_continuity", selected)
        report = (output_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("universal constructs, not universal formulas", report)
        self.assertIn("OpenFWI now has a target-calibrated CPU forward-consistency Evidence Binding proxy", report)

    def test_metric_results_validity_builds_from_selected_metrics(self) -> None:
        evidence_root = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs")
        required = [
            evidence_root / "sample_metric_profiles_v1" / "behavior_cell_metric_summary.csv",
            evidence_root / "regime_metric_selection_v1" / "selected_regime_metrics.csv",
            evidence_root / "evidence_binding_alignment_v1" / "evidence_binding_alignment_by_cell.csv",
        ]
        if not all(path.is_file() for path in required):
            self.skipTest("metric results validity evidence not available")
        output_root = Path("/tmp/runtime_v4_metric_results_validity_test")
        payload = build_metric_results_validity(evidence_root=evidence_root, output_root=output_root)
        self.assertEqual(payload["schema"], "runtime_v4.metric_results_validity.v1")
        self.assertEqual(payload["partset_behavior_cell_count"], 22)
        self.assertEqual(payload["case_count"], 4)
        self.assertEqual(payload["validity_row_count"], 12)
        overview = (output_root / "metric_validity_overview.csv").read_text(encoding="utf-8")
        self.assertIn("Modeling Gain,3,0,18.0,1.0", overview)
        self.assertIn("Evidence Binding,3,1", overview)
        results = (output_root / "partset_metric_results.csv").read_text(encoding="utf-8")
        self.assertIn("ct::fbp_body_window::ct_anti_enhancement_v1", results)
        self.assertIn("openfwi::fwi_open_inversion_v1", results)
        report = (output_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("Metric Results and Validity v1", report)
        self.assertIn("not a single universal formula", report)

    def test_distribution_report_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        report = build_distribution_report(evidence_pack)
        self.assertEqual(report["schema"], "runtime_v4.ct_distribution_report.v1")
        self.assertEqual(report["sample_count"], 400)
        self.assertEqual(report["cell_count"], 8)
        self.assertEqual(len(report["metric_rows"]), 64)
        self.assertEqual(len(report["split_rows"]), 8)

    def test_condition_normalized_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        audit = build_condition_normalized_audit(evidence_pack)
        self.assertEqual(audit["schema"], "runtime_v4.ct_condition_normalized_audit.v1")
        self.assertEqual(audit["sample_count"], 400)
        self.assertEqual(audit["cell_count"], 8)
        cells = {
            (row["condition_source"], row["prompt_family_id"]): row
            for row in audit["cell_rows"]
        }
        self.assertLess(cells[("cvg_body_window", "ct_open_modeling_v1")]["mean_rmse_gain"], 0)
        self.assertGreater(cells[("fbp_body_window", "ct_anti_enhancement_v1")]["mean_rmse_gain"], 0)
        self.assertGreater(cells[("fbp_body_window", "ct_open_modeling_v1")]["ssim_gain_rmse_loss_count"], 0)

    def test_single_metric_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        audit = build_single_metric_audit(evidence_pack)
        self.assertEqual(audit["schema"], "runtime_v4.ct_single_metric_audit.v1")
        self.assertEqual(audit["sample_count"], 400)
        self.assertEqual(audit["cell_count"], 8)
        self.assertEqual(len(audit["cell_rows"]), 8)
        scenarios = {row["scenario"]: row for row in audit["scenario_rows"]}
        self.assertIn("ssim_only_evaluation", scenarios)
        self.assertGreater(scenarios["ssim_only_evaluation"]["count"], 0)
        self.assertEqual(scenarios["ssim_only_evaluation"]["count"], 59)
        self.assertEqual(scenarios["enhancement_blind_evaluation"]["count"], 268)
        fbp_open = next(
            row
            for row in audit["cell_rows"]
            if row["condition_source"] == "fbp_body_window" and row["prompt_family_id"] == "ct_open_modeling_v1"
        )
        self.assertEqual(fbp_open["ssim_only_misread_count"], 30)

    def test_pipeline_identity_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        audit = build_pipeline_identity_audit(evidence_pack)
        self.assertEqual(audit["schema"], "runtime_v4.ct_pipeline_identity_audit.v1")
        self.assertEqual(audit["row_count"], 400)
        self.assertTrue(audit["pass_identity_zero_drift"])
        self.assertEqual(audit["summary"]["identity_drift_rmse"]["max"], 0.0)

    def test_review_construct_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        audit = build_review_construct_audit(evidence_pack)
        self.assertEqual(audit["schema"], "runtime_v4.ct_review_construct_audit.v1")
        self.assertEqual(audit["sample_count"], 400)
        signatures = {row["signature"]: row for row in audit["signature_rows"]}
        self.assertEqual(signatures["artifact_high_but_condition_low"]["count"], 58)
        self.assertEqual(signatures["preservation_high_but_artifact_low"]["count"], 44)
        corr = {
            (row["group"], row["metric_axis"], row["review_axis"]): row
            for row in audit["correlation_rows"]
        }
        self.assertLess(corr[("all", "drift_rmse", "llm_condition_preservation")]["spearman"], -0.7)
        self.assertGreater(corr[("all", "drift_rmse", "llm_artifact_suppression")]["spearman"], -0.1)

    def test_regionwise_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        if not evidence_pack.is_dir():
            self.skipTest("locked50 v2 evidence pack not available")
        audit = build_regionwise_audit(evidence_pack)
        self.assertEqual(audit["schema"], "runtime_v4.ct_regionwise_audit.v1")
        self.assertEqual(audit["sample_count"], 400)
        self.assertEqual(audit["region_count"], 5)
        signatures = {row["signature"]: row for row in audit["signature_rows"]}
        self.assertEqual(signatures["global_rmse_better_central_worse"]["count"], 100)
        self.assertEqual(signatures["global_rmse_better_boundary_worse"]["count"], 112)
        self.assertEqual(signatures["central_drift_large"]["count"], 155)

    def test_projection_consistency_audit_builds_from_locked50_v2_pack(self) -> None:
        evidence_pack = Path("/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2")
        dataset_root = Path("/Users/gary/Desktop/AGM/dataset/AAPM16/ctm2d_benchmark_datasets/aapm16_test_18view_cvgdiff_default_v1")
        if not evidence_pack.is_dir() or not dataset_root.is_dir():
            self.skipTest("locked50 v2 evidence pack or CT dataset not available")
        audit = build_projection_consistency_audit(evidence_pack, dataset_root)
        self.assertEqual(audit["schema"], "runtime_v4.ct_projection_consistency_proxy_audit.v1")
        self.assertEqual(audit["sample_count"], 400)
        self.assertEqual(audit["cell_count"], 8)
        fbp_open = next(
            row
            for row in audit["cell_rows"]
            if row["condition_source"] == "fbp_body_window" and row["prompt_family_id"] == "ct_open_modeling_v1"
        )
        self.assertGreater(fbp_open["mean_delta_projection_rmse"], 0)

    def test_sealed_validator_rejects_target_leak(self) -> None:
        root = Path("/tmp/runtime_v4_test_sealed")
        root.mkdir(parents=True, exist_ok=True)
        condition = root / "condition_input.json"
        candidate = root / "candidate.png"
        candidate.write_bytes(b"not-a-real-png")
        write_json(
            condition,
            {
                "schema": "runtime_v4.condition_input.v1",
                "condition_images": ["condition.png"],
                "target_path": "/should/not/be/here.npy",
            },
        )
        sealed = root / "sealed_inference.json"
        write_json(
            sealed,
            {
                "schema": "runtime_v4.sealed_inference.v1",
                "status": "completed",
                "candidate_image": str(candidate),
                "condition_input": str(condition),
                "target_access_before_seal": False,
            },
        )
        errors = validate_sealed_inference_file(sealed)
        self.assertTrue(any("forbidden_key" in error for error in errors))

    def test_review_schema_accepts_valid_payload(self) -> None:
        payload = {
            "schema": "runtime_v4.llm_review.v1",
            "review_mode": "target_blind",
            "reviewer_model": "fake",
            "sample_id": "s",
            "candidate_id": "c",
            "scores": {
                "condition_preservation": 5,
                "artifact_suppression": 4,
                "over_enhancement_risk": 3,
                "hallucination_risk": 5,
                "scientific_usability": 4,
            },
            "evidence": [],
        }
        self.assertEqual(validate_review_payload(payload), [])
        self.assertTrue(review_payload_is_reusable(payload))

    def test_review_cache_rejects_failed_or_incomplete_payload(self) -> None:
        payload = {
            "schema": "runtime_v4.llm_review.v1",
            "review_mode": "target_blind",
            "reviewer_model": "fake",
            "sample_id": "s",
            "candidate_id": "c",
            "scores": {},
            "evidence": [],
            "runtime_v4_review_metadata": {
                "parse_status": "failed",
                "validation_errors": ["missing_score:condition_preservation"],
            },
        }
        self.assertFalse(review_payload_is_reusable(payload))

    def test_review_packet_is_target_blind(self) -> None:
        run_root = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic/ct_gpt_image2_cvg_body_window_copy_guard_v1_smoke3")
        if not run_root.is_dir():
            self.skipTest("ct smoke run not available")
        packets = build_target_blind_review_packets(run_root, limit=1)
        self.assertEqual(len(packets), 1)
        serialized = str(packets[0]).lower()
        self.assertIn("candidate_image", packets[0])
        self.assertIn("condition_image", packets[0])
        self.assertNotIn("target_image", serialized)
        self.assertNotIn("metrics_summary", serialized)
        self.assertNotIn("/posthoc_metrics/", serialized)


if __name__ == "__main__":
    unittest.main()
