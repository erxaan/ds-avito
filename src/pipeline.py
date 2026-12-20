"""ансамбль обученных поправок"""

import numpy as np
from calibration import calibrate


def update(inputs, past, future, train, predict):
    # усредняем три модели поправки
    return np.mean(
        [
            calibrate(
                inputs,
                past,
                future,
                train,
                predict,
                steps=steps,
                seed=seed,
                rate=rate,
                leaves=leaves,
            )
            for steps, seed, rate, leaves in [
                (65, 421, 0.11, 9),
                (70, 927, 0.095, 11),
                (90, 177, 0.085, 7),
            ]
        ],
        axis=0,
    )
