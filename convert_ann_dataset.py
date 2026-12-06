import h5py
import numpy as np
import sys
from pathlib import Path

input_file = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)


def save_bin(path, matrix, dtype):

    with open(path, "wb") as f:
        np.asarray(
            [matrix.shape[0], matrix.shape[1]],
            dtype=np.uint32
        ).tofile(f)

        for start in range(0, matrix.shape[0], 4096):
            np.asarray(matrix[start:start + 4096], dtype=dtype, order="C").tofile(f)


with h5py.File(input_file, "r") as h5:
    print("Contenido HDF5:", list(h5.keys()))

    train = h5["train"]
    test = h5["test"]
    neighbors = h5["neighbors"]

    print("train:", train.shape, train.dtype)
    print("test:", test.shape, test.dtype)
    print("neighbors:", neighbors.shape, neighbors.dtype)

    save_bin(
        output_dir / "base.fbin",
        train,
        np.float32
    )

    save_bin(
        output_dir / "queries.fbin",
        test,
        np.float32
    )

    save_bin(
        output_dir / "groundtruth.ibin",
        neighbors,
        np.uint32
    )

print("Conversión terminada.")
