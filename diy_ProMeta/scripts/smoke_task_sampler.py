from pathlib import Path
import sys

import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diy_prometa.config import TaskConfig
from diy_prometa.dataset import FewShotDiseaseDataset


def main() -> None:
    rng = np.random.default_rng(0)
    sample_ids = [f"S{i:03d}" for i in range(80)]
    sample_id_to_row = {sample_id: i for i, sample_id in enumerate(sample_ids)}
    features = rng.normal(size=(len(sample_ids), 10)).astype(np.float32)

    cases_by_disease = {
        "disease_a": sample_ids[:30],
        "disease_b": sample_ids[10:45],
    }
    controls_by_disease = {
        "disease_a": sample_ids[30:],
        "disease_b": sample_ids[:10] + sample_ids[45:],
    }

    config = TaskConfig(support_size=4, max_support_size=8, query_size=12, seed=7)
    dataset = FewShotDiseaseDataset(
        features=features,
        cases_by_disease=cases_by_disease,
        controls_by_disease=controls_by_disease,
        sample_id_to_row=sample_id_to_row,
        config=config,
    )

    print(f"tasks: {len(dataset)}")
    item = dataset[0]
    print(f"first disease: {item['disease']}")
    print(f"support_x: {tuple(item['support_x'].shape)}, support_y: {item['support_y'].tolist()}")
    print(f"query_x: {tuple(item['query_x'].shape)}, query_y positives: {int(item['query_y'].sum())}")

    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    print(f"batched support_x: {tuple(batch['support_x'].shape)}")
    print(f"batched query_x: {tuple(batch['query_x'].shape)}")


if __name__ == "__main__":
    main()
