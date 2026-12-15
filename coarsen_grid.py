import argparse

import numpy as np

from fluid_strain_analysis import *


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=str, help="Dataset name")
    parser.add_argument("num_chunks", type=int, default=64, help="Number of chunks")
    parser.add_argument("--use_representative_points", "--use_rep", action="store_true", help="Whether to use representative points")
    parser.add_argument("--workers", type=int, required=False, help="")
    return parser.parse_args()


def main():
    args = parse_arguments()

    dataset_pattern, dataset_size = get_dataset_metadata(args.dataset)

    if args.use_representative_points:
        vel_grad_tensor, eps = process_arrow_files_parallel_rep(
            file_pattern=dataset_pattern,
            grid_size=dataset_size,
            num_chunks=args.num_chunks,
            max_workers=args.workers
        )
    else:
        vel_grad_tensor, eps = process_arrow_files_parallel_avg(
            file_pattern=dataset_pattern,
            grid_size=dataset_size,
            num_chunks=args.num_chunks,
            max_workers=args.workers
        )

    output = f"{args.dataset}_{args.num_chunks}"

    np.savez_compressed(f"{output}.npz", vel_grad_tensor=vel_grad_tensor, eps=eps)


if __name__ == "__main__":
    main()