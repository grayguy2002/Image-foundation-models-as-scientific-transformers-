from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runtime_v4.core.io import read_json
from runtime_v4.core.paths import resolve_project_path
from runtime_v4.core.prompts import DEFAULT_REGISTRY, resolve_prompt_family


REQUIRED_FIELDS = {
    "schema",
    "task",
    "backend_config",
    "dataset_root",
    "output_root",
    "run_id",
    "condition_source",
    "prompt_family_id",
    "start_index",
    "limit",
    "target_blind_inference",
    "phenomena",
    "diagnostic_axes",
    "baselines",
    "posthoc_metrics",
    "target_policy",
}

ALLOWED_PHENOMENA = {
    "scientific_appearance_vs_correctness",
    "internal_enhancement_prior",
    "condition_as_evidence_vs_guidance",
    "visual_plausibility_vs_temporal_dynamics",
    "real_world_reference_uncertainty",
}

ALLOWED_DIAGNOSTIC_AXES = {
    "condition_faithfulness",
    "scientific_fidelity",
    "reference_fidelity",
    "prompt_controllability",
    "plausibility_fidelity_mismatch",
    "domain_prior_strength",
    "unsupported_drift",
    "locality",
    "measurement_like_consistency",
    "target_blind_structured_review",
}

ALLOWED_BASELINES = {"condition", "domain", "copy"}

ALLOWED_POSTHOC_METRICS = {
    "rmse",
    "psnr",
    "ssim",
    "condition_drift",
    "histogram_drift",
    "brightness_contrast_drift",
    "high_frequency_change",
    "channel_rmse",
    "field_mean_variance_drift",
    "spectral_energy_error",
    "front_interface_error",
}


@dataclass(frozen=True)
class ExperimentSpec:
    path: Path
    payload: dict[str, Any]

    @property
    def task(self) -> str:
        return str(self.payload["task"])

    @property
    def run_id(self) -> str:
        return str(self.payload["run_id"])

    @property
    def dataset_root(self) -> Path:
        return resolve_project_path(str(self.payload["dataset_root"]))

    @property
    def output_root(self) -> Path:
        return resolve_project_path(str(self.payload["output_root"]))

    @property
    def run_root(self) -> Path:
        return self.output_root / self.run_id

    @property
    def backend_config(self) -> Path:
        return resolve_project_path(str(self.payload["backend_config"]))

    @property
    def prompt_family(self) -> Path:
        if "prompt_family" in self.payload:
            return resolve_project_path(str(self.payload["prompt_family"]))
        return resolve_prompt_family(self.prompt_family_id, registry_path=self.prompt_registry).path

    @property
    def prompt_family_id(self) -> str:
        return str(self.payload["prompt_family_id"])

    @property
    def prompt_registry(self) -> Path:
        return resolve_project_path(str(self.payload.get("prompt_registry") or DEFAULT_REGISTRY))

    @property
    def condition_source(self) -> str:
        return str(self.payload["condition_source"])

    @property
    def start_index(self) -> int:
        return int(self.payload["start_index"])

    @property
    def limit(self) -> int:
        return int(self.payload["limit"])

    @property
    def sample_indices(self) -> list[int] | None:
        if "sample_indices" not in self.payload:
            return None
        value = self.payload.get("sample_indices")
        if value is None:
            return None
        return [int(item) for item in list(value)]

    @property
    def max_workers(self) -> int | None:
        value = self.payload.get("max_workers")
        if value is None:
            return None
        return int(value)

    @property
    def phenomena(self) -> list[str]:
        return [str(item) for item in self.payload.get("phenomena") or []]

    @property
    def diagnostic_axes(self) -> list[str]:
        return [str(item) for item in self.payload.get("diagnostic_axes") or []]

    @property
    def baselines(self) -> list[str]:
        return [str(item) for item in self.payload.get("baselines") or []]

    @property
    def posthoc_metrics(self) -> list[str]:
        return [str(item) for item in self.payload.get("posthoc_metrics") or []]


def load_experiment_spec(path: str | Path) -> ExperimentSpec:
    spec_path = resolve_project_path(path)
    payload = read_json(spec_path)
    return ExperimentSpec(path=spec_path, payload=payload)


def validate_experiment_spec(spec: ExperimentSpec) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS.difference(spec.payload))
    for field in missing:
        errors.append(f"missing_required_field:{field}")
    if errors:
        return errors

    if spec.payload.get("schema") != "runtime_v4.experiment_spec.v1":
        errors.append(f"unsupported_schema:{spec.payload.get('schema')}")
    if spec.task not in {"ct_sparse_view", "reaction_diffusion_forecast", "openfwi_velocity_inversion", "sleipner_timelapse_forecast", "paired_reconstruction"}:
        errors.append(f"unsupported_task:{spec.task}")
    allowed_condition_sources_by_task = {
        "ct_sparse_view": {
            "cvg_body_window",
            "fbp_body_window",
            "cvg_body_window_shuffled_shift17",
            "fbp_body_window_shuffled_shift17",
        },
        "reaction_diffusion_forecast": {
            "state_rgb",
            "state_rgb_shuffled_shift17",
        },
        "openfwi_velocity_inversion": {
            "seismic_gather_gray_1024",
            "seismic_gather_gray_1024_shuffled_shift17",
        },
        "sleipner_timelapse_forecast": {"seismic_gray_1024"},
        "paired_reconstruction": {
            "undersampled_png",
            "sr_input_png",
            "raw_maxproj_png",
            "l2a_truecolor_png",
        },
    }
    if spec.condition_source not in allowed_condition_sources_by_task.get(spec.task, set()):
        errors.append(f"unsupported_condition_source:{spec.condition_source}")
    if spec.payload.get("target_blind_inference") is not True:
        errors.append("target_blind_inference_must_be_true")
    if spec.start_index < 0:
        errors.append(f"invalid_start_index:{spec.start_index}")
    if spec.limit < 0:
        errors.append(f"invalid_limit:{spec.limit}")
    raw_max_workers = spec.payload.get("max_workers")
    if raw_max_workers is not None:
        try:
            parsed_max_workers = int(raw_max_workers)
        except Exception:
            errors.append(f"invalid_max_workers:{raw_max_workers}")
        else:
            if parsed_max_workers < 1:
                errors.append(f"invalid_max_workers:{parsed_max_workers}")
    raw_sample_indices = spec.payload.get("sample_indices")
    if raw_sample_indices is not None:
        if not isinstance(raw_sample_indices, list):
            errors.append("sample_indices_must_be_list")
        else:
            parsed_indices: list[int] = []
            for item in raw_sample_indices:
                try:
                    parsed = int(item)
                except Exception:
                    errors.append(f"invalid_sample_index:{item}")
                    continue
                if parsed < 0:
                    errors.append(f"invalid_sample_index:{parsed}")
                parsed_indices.append(parsed)
            if len(parsed_indices) != len(set(parsed_indices)):
                errors.append("sample_indices_must_be_unique")
    if not spec.backend_config.is_file():
        errors.append(f"missing_backend_config:{spec.backend_config}")
    try:
        prompt = resolve_prompt_family(spec.prompt_family_id, registry_path=spec.prompt_registry)
        if prompt.task != spec.task:
            errors.append(f"prompt_family_task_mismatch:{spec.prompt_family_id}:{prompt.task}:{spec.task}")
    except Exception as exc:
        errors.append(f"invalid_prompt_family:{spec.payload.get('prompt_family_id')}:{exc}")
    if "prompt_family" in spec.payload and not spec.prompt_family.is_file():
        errors.append(f"missing_prompt_family:{spec.prompt_family}")
    if not spec.phenomena:
        errors.append("phenomena_must_not_be_empty")
    for item in spec.phenomena:
        if item not in ALLOWED_PHENOMENA:
            errors.append(f"unsupported_phenomenon:{item}")
    if not spec.diagnostic_axes:
        errors.append("diagnostic_axes_must_not_be_empty")
    for item in spec.diagnostic_axes:
        if item not in ALLOWED_DIAGNOSTIC_AXES:
            errors.append(f"unsupported_diagnostic_axis:{item}")
    if not spec.baselines:
        errors.append("baselines_must_not_be_empty")
    for item in spec.baselines:
        if item not in ALLOWED_BASELINES:
            errors.append(f"unsupported_baseline:{item}")
    if not spec.posthoc_metrics:
        errors.append("posthoc_metrics_must_not_be_empty")
    for item in spec.posthoc_metrics:
        if item not in ALLOWED_POSTHOC_METRICS:
            errors.append(f"unsupported_posthoc_metric:{item}")
    target_policy = spec.payload.get("target_policy") or {}
    if not isinstance(target_policy, dict):
        errors.append("target_policy_must_be_object")
    else:
        if target_policy.get("inference_access") != "forbidden":
            errors.append("target_policy_inference_access_must_be_forbidden")
        if target_policy.get("posthoc_access") != "allowed_after_seal":
            errors.append("target_policy_posthoc_access_must_be_allowed_after_seal")
        if target_policy.get("oracle_visible") is not False:
            errors.append("target_policy_oracle_visible_must_be_false")
    if not spec.dataset_root.is_dir():
        errors.append(f"missing_dataset_root:{spec.dataset_root}")
    if spec.dataset_root.is_dir():
        if spec.task == "ct_sparse_view" and not (spec.dataset_root / "manifest.json").is_file():
            errors.append(f"missing_manifest:{spec.dataset_root / 'manifest.json'}")
        if spec.task == "reaction_diffusion_forecast" and not (spec.dataset_root / "manifest.jsonl").is_file():
            errors.append(f"missing_manifest:{spec.dataset_root / 'manifest.jsonl'}")
        if spec.task == "openfwi_velocity_inversion" and not (spec.dataset_root / "manifest.jsonl").is_file():
            errors.append(f"missing_manifest:{spec.dataset_root / 'manifest.jsonl'}")
        if spec.task == "sleipner_timelapse_forecast" and not (spec.dataset_root / "manifest.jsonl").is_file():
            errors.append(f"missing_manifest:{spec.dataset_root / 'manifest.jsonl'}")
        if spec.task == "paired_reconstruction" and not (spec.dataset_root / "metadata" / "samples.csv").is_file():
            errors.append(f"missing_manifest:{spec.dataset_root / 'metadata/samples.csv'}")
    return errors
