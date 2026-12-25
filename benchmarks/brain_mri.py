"""How much do shared patients inflate brain tumor classification?

Data: Cheng et al., 3,064 MRI slices from 233 patients, https://doi.org/10.6084/m9.figshare.1512427
Not yet run on the real data.
Unzip all .mat files into one folder. Needs `pip install h5py`.

    python benchmarks/brain_mri.py path/to/folder
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from leakgap import measure

SIDE = 32


def load(path):
    with h5py.File(path) as file:
        data = file["cjdata"]
        image = np.array(data["image"], dtype=float)
        patient = "".join(chr(code) for code in np.array(data["PID"]).ravel())
        label = int(np.array(data["label"]).item())
    block = min(image.shape) // SIDE
    image = image[:block * SIDE, :block * SIDE].reshape(SIDE, block, SIDE, block).mean(axis=(1, 3))
    return image.ravel() / image.max(), label, patient


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).rglob("*.mat"))
    slices = [load(path) for path in files if path.stem.isdigit()]
    X, y, patients = map(np.array, zip(*slices))
    print(f"{len(X)} slices, {len(set(patients))} patients")
    print(measure(KNeighborsClassifier(1), X, y, scoring="accuracy", groups=patients, random_state=0))
