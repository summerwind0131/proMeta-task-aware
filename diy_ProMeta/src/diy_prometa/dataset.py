from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import TaskConfig


@dataclass(frozen=True)
class PreparedTask:
    """Stores row indices for one disease task after deterministic sampling."""

    disease: str
    support_cases: np.ndarray
    support_controls: np.ndarray
    query_cases: np.ndarray
    query_controls: np.ndarray


class FewShotDiseaseDataset(Dataset):
    """Turns disease case/control dictionaries into few-shot tasks.

    Each item corresponds to one disease. The returned support set is balanced
    1:1, while the query set follows the requested case fraction.
    """

    def __init__(
        self,
        features: np.ndarray,
        cases_by_disease: Mapping[str, Sequence[str]],
        controls_by_disease: Mapping[str, Sequence[str]],
        sample_id_to_row: Mapping[str, int],
        config: TaskConfig,
    ) -> None:
        config.validate()
        self.features = np.asarray(features, dtype=np.float32)
        self.config = config
        self.tasks = self._prepare_tasks(
            cases_by_disease=cases_by_disease,
            controls_by_disease=controls_by_disease,
            sample_id_to_row=sample_id_to_row,
        )

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        task = self.tasks[index]

        support_rows = np.concatenate([task.support_cases, task.support_controls])
        query_rows = np.concatenate([task.query_cases, task.query_controls])

        support_y = np.concatenate(
            [
                np.ones(len(task.support_cases), dtype=np.float32),
                np.zeros(len(task.support_controls), dtype=np.float32),
            ]
        )
        query_y = np.concatenate(
            [
                np.ones(len(task.query_cases), dtype=np.float32),
                np.zeros(len(task.query_controls), dtype=np.float32),
            ]
        )

        return {
            "disease": task.disease,
            "support_x": torch.tensor(self.features[support_rows], dtype=torch.float32),
            "support_y": torch.tensor(support_y, dtype=torch.float32),
            "query_x": torch.tensor(self.features[query_rows], dtype=torch.float32),
            "query_y": torch.tensor(query_y, dtype=torch.float32),
        }

    def _prepare_tasks(
        self,
        cases_by_disease: Mapping[str, Sequence[str]],
        controls_by_disease: Mapping[str, Sequence[str]],
        sample_id_to_row: Mapping[str, int],
    ) -> list[PreparedTask]:
        tasks: list[PreparedTask] = []
        diseases = sorted(set(cases_by_disease).intersection(controls_by_disease))

        support_per_class = self.config.support_size // 2
        reserved_support_per_class = self.config.max_support_size // 2
        query_cases_target = max(1, int(round(self.config.query_size * self.config.query_case_fraction)))

        for disease_index, disease in enumerate(diseases):
            case_rows = self._ids_to_rows(cases_by_disease[disease], sample_id_to_row)
            control_rows = self._ids_to_rows(controls_by_disease[disease], sample_id_to_row)

            rng = np.random.default_rng(self.config.seed + disease_index)
            rng.shuffle(case_rows)
            rng.shuffle(control_rows)

            if len(case_rows) < reserved_support_per_class + 1:
                continue
            if len(control_rows) < reserved_support_per_class + 1:
                continue

            support_cases = case_rows[:support_per_class]
            support_controls = control_rows[:support_per_class]

            remaining_cases = case_rows[reserved_support_per_class:]
            remaining_controls = control_rows[reserved_support_per_class:]
            query_case_count = min(len(remaining_cases), query_cases_target)
            query_control_count = min(len(remaining_controls), self.config.query_size - query_case_count)
            query_cases = remaining_cases[:query_case_count]
            query_controls = remaining_controls[:query_control_count]

            if len(query_cases) == 0 or len(query_controls) == 0:
                continue
            if len(query_cases) + len(query_controls) != self.config.query_size:
                continue

            tasks.append(
                PreparedTask(
                    disease=disease,
                    support_cases=support_cases,
                    support_controls=support_controls,
                    query_cases=query_cases,
                    query_controls=query_controls,
                )
            )

        return tasks

    @staticmethod
    def _ids_to_rows(ids: Sequence[str], sample_id_to_row: Mapping[str, int]) -> np.ndarray:
        rows = [sample_id_to_row[str(sample_id)] for sample_id in ids if str(sample_id) in sample_id_to_row]
        return np.asarray(rows, dtype=np.int64)
