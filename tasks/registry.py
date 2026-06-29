from __future__ import annotations

from pathlib import Path

from runtime_v4.tasks.base import ScientificTask
from runtime_v4.tasks.ct_sparse_view.data import CTSparseViewTask
from runtime_v4.tasks.openfwi_velocity_inversion.data import OpenFWIVelocityInversionTask
from runtime_v4.tasks.paired_reconstruction.data import PairedReconstructionTask
from runtime_v4.tasks.reaction_diffusion_forecast.data import ReactionDiffusionForecastTask
from runtime_v4.tasks.sleipner_timelapse.data import SleipnerTimelapseTask


def create_task(task_name: str, dataset_root: str | Path) -> ScientificTask:
    if task_name == "ct_sparse_view":
        return CTSparseViewTask(dataset_root)
    if task_name == "reaction_diffusion_forecast":
        return ReactionDiffusionForecastTask(dataset_root)
    if task_name == "openfwi_velocity_inversion":
        return OpenFWIVelocityInversionTask(dataset_root)
    if task_name == "sleipner_timelapse_forecast":
        return SleipnerTimelapseTask(dataset_root)
    if task_name == "paired_reconstruction":
        return PairedReconstructionTask(dataset_root)
    raise ValueError(f"unsupported_task:{task_name}")
