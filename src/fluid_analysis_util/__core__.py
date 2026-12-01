import numpy as np
import pyarrow as pa
from numba import njit


njit(fastmath=True, cache=True)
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
        cell_counts:np.ndarray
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


def compute_face_mean_velocity(face_vel_sums, face_counts):
    """
    Compute the mean velocity on each face.
    """
    safe_face_counts = np.maximum(face_counts[..., np.newaxis], 1)
    face_mean_velocities = face_vel_sums / safe_face_counts
    return face_mean_velocities


def compute_mean_eps(cell_eps_sums, cell_counts):
    """
    Compute the mean epsilon for each cell.
    """
    safe_cell_counts = np.maximum(cell_counts, 1)
    mean_eps = cell_eps_sums / safe_cell_counts
    return mean_eps


def compute_velocity_grad_tensor(face_mean_velocities: np.ndarray, chunk_size: int, grid_size: int) -> np.ndarray:
    """
    Compute the velocity gradient tensor for each cell.

    ### Parameter
    #### face_mean_velocities: np.ndarray
        Array containing the mean velocities on each face.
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
    dv_dx = (face_mean_velocities[:, :, :, 1, :] - face_mean_velocities[:, :, :, 0, :]) / spacing
    dv_dy = (face_mean_velocities[:, :, :, 3, :] - face_mean_velocities[:, :, :, 2, :]) / spacing
    dv_dz = (face_mean_velocities[:, :, :, 5, :] - face_mean_velocities[:, :, :, 4, :]) / spacing
    return np.stack([dv_dx, dv_dy, dv_dz], axis=-1)
