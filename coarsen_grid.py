import argparse

import numpy as np

from fluid_strain_analysis import *


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("chunk_size", type=int, default=64, help="Chunk size")
    parser.add_argument("--workers", type=int, required=False, help="")
    return parser.parse_args()


def main():
    args = parse_arguments()

    dataset_pattern, dataset_size = get_dataset_metadata(args.dataset)

    vel_grad_tensor, eps = process_arrow_files_parallel(
        file_pattern=dataset_pattern,
        grid_size=dataset_size,
        num_chunks=args.chunk_size,
        max_workers=args.workers
    )

    output = f"{args.dataset}_{args.chunk_size}"

    np.savez_compressed(f"{output}.npz", vel_grad_tensor=vel_grad_tensor, eps=eps)


if __name__ == "__main__":
    main()