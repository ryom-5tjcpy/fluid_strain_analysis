import glob
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
from numba import njit


# DEFINE CONSISTANT VALUE
# =======================
NUM_FACES = 6
NUM_VEL_VARS = 3
# =======================

# Logger
logger = logging.getLogger(__name__)
file_handler = logging.FileHandler("fluid_strain_analysis.log")
logger.addHandler(file_handler)
logger.setLevel(logging.INFO)


def _init_worker():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def get_dataset_metadata(dataset_name: str) -> tuple[str, int]:
    """
    Get the arrow file path pattern and size for a given dataset name.

    ### Parameters
    #### dataset_name: str
        The name of the dataset for which to retrieve metadata.

    ### Returns
    #### file_pattern: str
        The pattern for matching arrow files.
    #### dataset_size: int
        The size of the dataset.
    """
    try:
        resource = files("fluid_strain_analysis").joinpath("dataset_options.json").read_text()
        dataset_options = json.loads(resource)
    except Exception:
        with open("dataset_options.json", "r") as f:
            dataset_options = json.load(f)

    dataset = dataset_options[dataset_name]
    base_path = f"/mnt/arrow_files/{dataset['data_type']}_{dataset['data_size']}_{dataset['step']}"
    file_pattern = f"{base_path}/data/{dataset['data_type']}_{dataset['data_size']}_*.arrow"
    size = dataset['data_size']

    return file_pattern, size


@njit(fastmath=True, cache=True)
def accumulate_cell_metrics(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        eps: np.ndarray,
        chunk_size: np.int32,
        face_vel_sums: np.ndarray,
        face_counts: np.ndarray,
        cell_eps_sums: np.ndarray,
        cell_counts: np.ndarray
):
    """
    Accumulate cell metrics for fluid analysis.

    The metrics that are accumulated are the velocity components on each face of a cell
    and the dissipation rate for the cell as a whole.

    ### Parameter
    #### x: np.ndarray
        Array of positive integer x-coordinates
    #### y: np.ndarray
        Array of positive integer y-coordinates
    #### z: np.ndarray
        Array of positive integer z-coordinates
    #### u: np.ndarray
        Array of u-velocity components.
    #### v: np.ndarray
        Array of v-velocity components.
    #### w: np.ndarray
        Array of w-velocity components.
    #### eps: np.ndarray
        Array of dissipation rates.
    #### chunk_size: np.int32
        Size of each chunk for processing.
    #### face_vel_sums: np.ndarray
        Array to store the sum of velocity components on each face.
    #### face_counts: np.ndarray
        Array to store the count of cells on each face.
    #### cell_eps_sums: np.ndarray
        Array to store the sum of dissipation rates for each cell.
    #### cell_counts: np.ndarray
        Array to store the count of cells for each cell.
    """
    n = len(x)
    last_idx = chunk_size - 1

    for i in range(n):
        xi = x[i] - 1
        yi = y[i] - 1
        zi = z[i] - 1

        chunk_x = xi // chunk_size
        chunk_y = yi // chunk_size
        chunk_z = zi // chunk_size

        local_x = xi % chunk_size
        local_y = yi % chunk_size
        local_z = zi % chunk_size

        cell_eps_sums[chunk_x, chunk_y, chunk_z] += eps[i]
        cell_counts[chunk_x, chunk_y, chunk_z] += 1

        if local_x == 0:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 0, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 0, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 0, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 0] += 1

        if local_x == last_idx:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 1, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 1, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 1, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 1] += 1

        if local_y == 0:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 2, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 2, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 2, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 2] += 1

        if local_y == last_idx:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 3, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 3, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 3, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 3] += 1

        if local_z == 0:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 4, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 4, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 4, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 4] += 1

        if local_z == last_idx:
            face_vel_sums[chunk_x, chunk_y, chunk_z, 5, 0] += u[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 5, 1] += v[i]
            face_vel_sums[chunk_x, chunk_y, chunk_z, 5, 2] += w[i]
            face_counts[chunk_x, chunk_y, chunk_z, 5] += 1


def compute_face_average_velocity(face_vel_sums, face_counts):
    """
    Compute the mean velocity on each face.
    """
    safe_face_counts = np.maximum(face_counts[..., np.newaxis], 1)
    face_mean_velocities = face_vel_sums / safe_face_counts
    return face_mean_velocities


def compute_eps_avg(cell_eps_sums, cell_counts):
    """
    Compute the mean epsilon for each cell.
    """
    safe_cell_counts = np.maximum(cell_counts, 1)
    mean_eps = cell_eps_sums / safe_cell_counts
    return mean_eps


def compute_velocity_grad_tensor(face_velocities: np.ndarray, chunk_size: int, grid_size: int) -> np.ndarray:
    """
    Compute the velocity gradient tensor for each cell.

    ### Parameter
    #### face_velocities: np.ndarray
        Array containing the velocities on each face.
    #### chunk_size: int
        Size of each chunk.
    #### grid_size: int
        Size of the grid.

    ### Return value
    #### np.ndarray
        Array containing the velocity gradient tensors for each cell.
    """
    if chunk_size < 2:
        raise ValueError("chunk_size must be at least 2")

    spacing = 2 * np.pi / (chunk_size - 1) / grid_size
    dv_dx = (face_velocities[:, :, :, 1, :] - face_velocities[:, :, :, 0, :]) / spacing
    dv_dy = (face_velocities[:, :, :, 3, :] - face_velocities[:, :, :, 2, :]) / spacing
    dv_dz = (face_velocities[:, :, :, 5, :] - face_velocities[:, :, :, 4, :]) / spacing
    return np.stack([dv_dx, dv_dy, dv_dz], axis=-1)


def _process_file_chunk(
        file_paths: list[str],
        num_chunks: int,
        chunk_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Process a chunk of arrow files and accumulate metrics.
    """
    local_face_vel_sums = np.zeros(
        (num_chunks, num_chunks, num_chunks, NUM_FACES, NUM_VEL_VARS), dtype=np.float64
    )

    local_face_counts = np.zeros(
        (num_chunks, num_chunks, num_chunks, NUM_FACES), dtype=np.int32
    )

    local_cell_eps_sums = np.zeros(
        (num_chunks, num_chunks, num_chunks), dtype=np.float64
    )

    local_cell_counts = np.zeros(
        (num_chunks, num_chunks, num_chunks), dtype=np.int32
    )

    target_columns = ["gnx", "gny", "nn", "u", "v", "w", "eps"]
    for path in file_paths:
        logger.debug(f"Processing file: {path}")
        with pa.memory_map(path, "r") as source:
            try:
                logger.info(f"Opening file: {path}")

                reader = ipc.open_file(source)
                num_batches = reader.num_record_batches
                batches = [reader.get_batch(i).select(target_columns) for i in range(num_batches)]

                logger.debug(f"Processing batches from {path}")
                logger.debug(f"Number of batches: {len(batches)}")
            except pa.ArrowInvalid:
                logger.error(f"Invalid Arrow file: {path}")
                logger.debug(f"Skipping file: {path}")

                source.seek(0)
                reader = ipc.open_stream(source)
                batches = [b.select(target_columns) for b in reader]

                logger.debug(f"Processing stream from {path}")
                logger.debug(f"Number of batches: {len(batches)}")

            for batch in batches:
                x = batch["gnx"].to_numpy(zero_copy_only=True)
                y = batch["gny"].to_numpy(zero_copy_only=True)
                z = batch["nn"].to_numpy(zero_copy_only=True)
                u = batch["u"].to_numpy(zero_copy_only=True)
                v = batch["v"].to_numpy(zero_copy_only=True)
                w = batch["w"].to_numpy(zero_copy_only=True)
                eps = batch["eps"].to_numpy(zero_copy_only=True)

                accumulate_cell_metrics(
                    x, y, z, u, v, w,
                    eps, chunk_size,
                    local_face_vel_sums,
                    local_face_counts, 
                    local_cell_eps_sums,
                    local_cell_counts
                )

    return (local_face_vel_sums, local_face_counts, local_cell_eps_sums, local_cell_counts)


def _split_into_chunks(item: list[str], num_chunks: int) -> list[list[str]]:
    """
    Split a list of file paths into chunks for parallel processing.
    """
    k, m = np.divmod(len(item), num_chunks)
    return [item[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num_chunks)]


def process_arrow_files_parallel_avg(
        file_pattern: list[str],
        grid_size: int, num_chunks: int,
        max_workers: int | None = None,
        chunks_per_worker: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process arrow files in parallel and return the velocity gradient tensor and the dissipation rate average.

    ### Parameters
    #### file_pattern: list[str]
        A list of file paths to process.
    #### grid_size: int
        The size of the grid.
    #### num_chunks: int
        The number of chunks to split the grid into.
    #### max_workers: int | None
        The maximum number of worker processes to use.
    #### chunks_per_worker: int
        The number of chunks to assign to each worker.

    ### Returns
    #### velocity_grad_tensor: np.ndarray
        The computed velocity gradient tensor.
    #### eps_avg: np.ndarray
        The computed dissipation rate average.
    """
    file_paths = sorted(glob.glob(file_pattern))
    total_files = len(file_paths)
    if total_files == 0:
        raise ValueError("No files found matching the pattern.")

    if max_workers == None:
        max_workers = os.cpu_count() or 4

    chunk_size = grid_size // num_chunks

    num_file_chunks = min(total_files, max_workers * chunks_per_worker)
    file_chunks = _split_into_chunks(file_paths, num_file_chunks)

    logger.info(f"Splitting files into {len(file_chunks)} chunks.")
    logger.info(f"Processing {len(file_chunks)} file chunks in parallel.")

    total_face_vel_sums = np.zeros(
        (num_chunks, num_chunks, num_chunks, NUM_FACES, NUM_VEL_VARS), dtype=np.float64
    )

    total_face_counts = np.zeros(
        (num_chunks, num_chunks, num_chunks, NUM_FACES), dtype=np.int32
    )

    total_cell_eps_sums = np.zeros(
        (num_chunks, num_chunks, num_chunks), dtype=np.float64
    )

    total_cell_counts = np.zeros(
        (num_chunks, num_chunks, num_chunks), dtype=np.int32
    )

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
        futures = [
            executor.submit(
                _process_file_chunk,
                file_chunk,
                num_chunks,
                chunk_size
            )
            for file_chunk in file_chunks
        ]

        for future in futures:
            logger.debug(f"Processing file chunk: {future}")
            face_vel_sums, face_counts, cell_eps_sums, cell_counts = future.result()

            total_face_vel_sums += face_vel_sums
            total_face_counts += face_counts
            total_cell_eps_sums += cell_eps_sums
            total_cell_counts += cell_counts

    face_average_velocity = compute_face_average_velocity(total_face_vel_sums, total_face_counts)
    velocity_grad_tensor = compute_velocity_grad_tensor(face_average_velocity, chunk_size, grid_size)
    eps_avg = compute_eps_avg(total_cell_eps_sums, total_cell_counts)

    return (velocity_grad_tensor, eps_avg)


@njit(fastmath=True, cache=True)
def extract_cell_metrics(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        eps: np.ndarray,
        chunk_size: int,
        face_velocities: np.ndarray,
        cell_eps_sums: np.ndarray,
        cell_counts: np.ndarray
):
    """
    Extract cell metrics from the given arrays.

    ### Parameters
    #### x: np.ndarray
        Array of x-coordinates.
    #### y: np.ndarray
        Array of y-coordinates.
    #### z: np.ndarray
        Array of z-coordinates.
    #### u: np.ndarray
        Array of u-velocities.
    #### v: np.ndarray
        Array of v-velocities.
    #### w: np.ndarray
        Array of w-velocities.
    #### eps: np.ndarray
        Array of strain rates.
    #### chunk_size: int
        Size of each chunk.
    #### face_velocities: np.ndarray
        Array to store face velocities.
    #### cell_eps_sums: np.ndarray
        Array to store sums of strain rates for each cell.
    #### cell_counts: np.ndarray
        Array to store counts for each cell.
    """
    n = len(x)
    last_idx = chunk_size - 1
    mid_idx = (chunk_size - 1) // 2

    for i in range(n):
        x_i = x[i] - 1
        y_i = y[i] - 1
        z_i = z[i] - 1

        chunk_x = x_i // chunk_size
        chunk_y = y_i // chunk_size
        chunk_z = z_i // chunk_size

        local_x = x_i % chunk_size
        local_y = y_i % chunk_size
        local_z = z_i % chunk_size

        cell_eps_sums[chunk_x, chunk_y, chunk_z] += eps[i]
        cell_counts[chunk_x, chunk_y, chunk_z] += 1

        if local_x == 0 and local_y == mid_idx and local_z == mid_idx:
            face_velocities[chunk_x, chunk_y, chunk_z, 0, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 0, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 0, 2] = w[i]

        if local_x == last_idx and local_y == mid_idx and local_z == mid_idx:
            face_velocities[chunk_x, chunk_y, chunk_z, 1, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 1, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 1, 2] = w[i]

        if local_x == mid_idx and local_y == 0 and local_z == mid_idx:
            face_velocities[chunk_x, chunk_y, chunk_z, 2, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 2, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 2, 2] = w[i]

        if local_x == mid_idx and local_y == last_idx and local_z == mid_idx:
            face_velocities[chunk_x, chunk_y, chunk_z, 3, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 3, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 3, 2] = w[i]

        if local_x == mid_idx and local_y == mid_idx and local_z == 0:
            face_velocities[chunk_x, chunk_y, chunk_z, 4, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 4, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 4, 2] = w[i]

        if local_x == mid_idx and local_y == mid_idx and local_z == last_idx:
            face_velocities[chunk_x, chunk_y, chunk_z, 5, 0] = u[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 5, 1] = v[i]
            face_velocities[chunk_x, chunk_y, chunk_z, 5, 2] = w[i]


def _worker_task(file_paths: list[str], num_chunks: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_face_velocities = np.zeros((num_chunks, num_chunks, num_chunks, 6, 3), dtype=np.float64)
    local_cell_eps_sums = np.zeros((num_chunks, num_chunks, num_chunks), dtype=np.float64)
    local_cell_counts = np.zeros((num_chunks, num_chunks, num_chunks), dtype=np.int32)

    target_columns = ["gnx", "gny", "nn", "u", "v", "w", "eps"]
    for file_path in file_paths:
        with pa.memory_map(file_path, "r") as source:
            logger.debug(f"Processing file: {file_path}")
            try:
                logger.debug(f"Opening file: {file_path}")

                reader = ipc.open_file(source)
                num_batches = reader.num_record_batches
                batches = [reader.get_batch(i).select(target_columns) for i in range(num_batches)]

                logger.debug(f"File opened successfully: {file_path}")
                logger.debug(f"Number of batches in {file_path}: {num_batches}")
            except pa.ArrowInvalid:
                logger.error(f"Invalid Arrow data in file: {file_path}")
                logger.debug(f"Error occurred while processing file: {file_path}")
                logger.debug(f"Skipping file: {file_path}")

                source.seek(0)
                reader = ipc.open_stream(source)
                batches = [batch.select(target_columns) for batch in reader]

                logger.debug(f"Number of batches in {file_path}: {len(batches)}")

            for batch in batches:
                gnx = batch["gnx"].to_numpy(zero_copy_only=True)
                gny = batch["gny"].to_numpy(zero_copy_only=True)
                nn = batch["nn"].to_numpy(zero_copy_only=True)
                u = batch["u"].to_numpy(zero_copy_only=True)
                v = batch["v"].to_numpy(zero_copy_only=True)
                w = batch["w"].to_numpy(zero_copy_only=True)
                eps = batch["eps"].to_numpy(zero_copy_only=True)

                extract_cell_metrics(
                    gnx, gny, nn, u, v, w,
                    eps, chunk_size,
                    local_face_velocities,
                    local_cell_eps_sums,
                    local_cell_counts
                )

    return (local_face_velocities, local_cell_eps_sums, local_cell_counts)


def process_arrow_files_parallel_rep(
        file_pattern: str,
        grid_size: int, num_chunks: int,
        max_workers: int = None,
        chunks_per_workers: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process Arrow files in parallel and return the computed velocity gradient tensor and dissipation rate average.

    ### Parameters
    #### file_pattern: str
        Pattern to match the Arrow files.
    #### grid_size: int
        Size of the grid.
    #### num_chunks: int
        Number of chunks to divide the grid into.
    #### max_workers: int
        Maximum number of worker processes to use.
    #### chunks_per_workers: int
        Number of chunks to assign to each worker.
    """
    file_paths = sorted(glob.glob(file_pattern))
    total_files = len(file_paths)
    if total_files == 0:
        raise ValueError("No files found matching the pattern.")

    if max_workers is None:
        max_workers = os.cpu_count() or 4

    chunk_size = grid_size // num_chunks

    num_file_chunks = min(total_files, max_workers * chunks_per_workers)
    file_chunks = _split_into_chunks(file_paths, num_file_chunks)

    logger.info(f"Processing {total_files} files in {len(file_chunks)} chunks")

    face_velocities = np.zeros((num_chunks, num_chunks, num_chunks, NUM_FACES, NUM_VEL_VARS), dtype=np.float64)
    total_cell_eps_sums = np.zeros((num_chunks, num_chunks, num_chunks), dtype=np.float64)
    total_cell_counts = np.zeros((num_chunks, num_chunks, num_chunks), dtype=np.int32)

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
        futures = [
            executor.submit(
                _worker_task,
                file_chunk,
                num_chunks,
                chunk_size
            ) for file_chunk in file_chunks
        ]

        for future in futures:
            (
                local_face_velocities,
                local_cell_eps_sums,
                local_cell_counts
            ) = future.result()

            face_velocities += local_face_velocities
            total_cell_eps_sums += local_cell_eps_sums
            total_cell_counts += local_cell_counts

    velocity_grad_tensor = compute_velocity_grad_tensor(face_velocities, chunk_size, grid_size)
    eps_avg = compute_eps_avg(total_cell_eps_sums, total_cell_counts)

    return (velocity_grad_tensor, eps_avg)
