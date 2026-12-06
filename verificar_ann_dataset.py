import argparse
from pathlib import Path

import h5py
import numpy as np


def verificar(origen, carpeta, filas, dimension, consultas=10000):
    with h5py.File(origen) as h5:
        if h5.attrs["distance"] != "euclidean":
            raise ValueError("Se esperaba un dataset euclidiano")
        for clave, archivo, forma, tipo in (
            ("train", "base.fbin", (filas, dimension), "<f4"),
            ("test", "queries.fbin", (consultas, dimension), "<f4"),
            ("neighbors", "groundtruth.ibin", (consultas, 100), "<u4"),
        ):
            ruta = carpeta / archivo
            with ruta.open("rb") as f:
                cabecera = tuple(np.fromfile(f, dtype="<u4", count=2))
            if cabecera != forma or h5[clave].shape != forma:
                raise ValueError(f"Forma incorrecta: {clave}, {cabecera}, {h5[clave].shape}")
            if ruta.stat().st_size != 8 + np.prod(forma) * np.dtype(tipo).itemsize:
                raise ValueError(f"Tamaño de archivo incorrecto: {ruta}")
            matriz = np.memmap(ruta, dtype=tipo, mode="r", offset=8, shape=forma)
            for i in range(0, forma[0], 4096):
                if not np.array_equal(matriz[i:i+4096], h5[clave][i:i+4096]):
                    raise ValueError(f"{clave} difiere del HDF5 a partir de la fila {i}")
            print(f"{clave}: {forma}, orden y valores verificados", flush=True)
            if clave == "train":
                train = matriz
            elif clave == "test":
                test = matriz
            else:
                vecinos = matriz

        for i in range(0, len(test), 64):
            ids = vecinos[i:i+64]
            if np.any(ids >= filas) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
                raise ValueError(f"Ground truth con IDs inválidos cerca de la consulta {i}")
            delta = train[ids].astype(np.float64) - test[i:i+64, None, :]
            distancias = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
            np.testing.assert_allclose(distancias, h5["distances"][i:i+64], rtol=2e-5, atol=1e-4)
        print(f"Distancias de los 100 vecinos oficiales verificadas para {consultas} consultas", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("convertido", type=Path)
    parser.add_argument("filas", type=int)
    parser.add_argument("dimension", type=int)
    parser.add_argument("consultas", nargs="?", type=int, default=10000)
    args = parser.parse_args()
    verificar(args.hdf5, args.convertido, args.filas, args.dimension, args.consultas)
