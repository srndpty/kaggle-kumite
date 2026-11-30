"""船の接触部を、収縮マーカーと最近傍割り当てで分離する。"""

import numpy as np
from masks import components, encode
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects, label


def split_touching(mask: np.ndarray) -> list[str]:
    structure = np.ones((3, 3), dtype=bool)
    regions = np.empty(mask.shape, dtype=np.int32)
    seeds = np.empty(mask.shape, dtype=np.int32)
    label(mask, structure=structure, output=regions)
    count = label(binary_erosion(mask, structure=structure), structure=structure, output=seeds)
    if not isinstance(count, int):
        raise TypeError("収縮後の成分数が返されませんでした")
    if count < 2:
        return components(mask)
    combined = np.zeros_like(regions)
    next_id = 0
    for i, box in enumerate(find_objects(regions), 1):
        if box is None:
            continue
        component = regions[box] == i
        markers = np.where(component, seeds[box], 0)
        ids = np.unique(markers[markers != 0])
        target = combined[box]
        if len(ids) < 2:
            next_id += 1
            target[component] = next_id
            continue
        nearest = np.empty((2, *markers.shape), dtype=np.int32)
        distance_transform_edt(
            markers == 0, return_distances=False, return_indices=True, indices=nearest
        )
        allocation = markers[nearest[0], nearest[1]]
        target[component] = next_id + 1 + np.searchsorted(ids, allocation[component])
        next_id += len(ids)
    return [encode(combined == i) for i in range(1, next_id + 1)]
