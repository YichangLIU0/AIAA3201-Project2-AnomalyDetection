"""Isolated CPU FAISS worker for the backend parity audit on Windows."""
import sys

import faiss
import numpy as np


def normalized(values):
    array = np.ascontiguousarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def main():
    source, target = sys.argv[1:]
    faiss.omp_set_num_threads(2)
    distances = {}
    with np.load(source, allow_pickle=False) as archive:
        for shots in (1, 2, 4, 8):
            bank = normalized(archive[f'bank_{shots}'])
            index = faiss.IndexFlatL2(bank.shape[1])
            index.add(bank)
            for sample in range(2):
                query = normalized(archive[f'query_{sample}'])
                if len(query):
                    scores, _ = index.search(query, 1)
                    distances[f'dist_{shots}_{sample}'] = np.maximum(scores[:, 0], 0) / 2
                else:
                    distances[f'dist_{shots}_{sample}'] = np.empty(0, dtype=np.float32)
    np.savez(target, **distances)


if __name__ == '__main__':
    main()
