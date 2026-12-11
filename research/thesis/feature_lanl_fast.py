"""Batch the exact MFIOD granule calculation without changing its formula."""

import numpy as np
import torch
from cert_mkmad_chronological import query_scores
from mfiod import MFIOD


class BatchedMFIOD(MFIOD):
    """Preserve author distances, radii, fitting and granule scoring."""

    def _score_granules(self, granules):
        result = torch.empty(len(granules), dtype=torch.float32, device=self.device_)
        relation = self._relation
        complement = 1 - relation
        for start in range(0, len(granules), self.batch_size):
            stop = start + self.batch_size
            unique, inverse = torch.unique(
                granules[start:stop], dim=0, return_inverse=True
            )
            mass = unique.mean(dim=1)
            lower = torch.maximum(complement, unique[:, None, :]).min(dim=2).values
            upper = torch.minimum(relation, unique[:, None, :]).max(dim=2).values
            accuracy = torch.where(
                mass == 0, 0, lower.sum(dim=1) / upper.sum(dim=1)
            ).clamp(0, 1)
            result[start:stop] = ((1 - accuracy * mass) * (1 - mass ** (1 / 3)))[
                inverse
            ]
        return result


def paper_scores(reference, matrix, sigma):
    distinct, inverse = np.unique(matrix, axis=0, return_inverse=True)
    model = BatchedMFIOD(device="cpu", batch_size=128)
    model.fit(reference, nominals=np.zeros(reference.shape[1], dtype=bool))
    mfiod = model.predict_score(distinct)[inverse]
    mkmad = query_scores(reference, distinct, sigma=sigma)[inverse]
    return mfiod, mkmad, model.lambdas_.tolist(), len(distinct)
