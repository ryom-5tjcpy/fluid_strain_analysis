import numpy as np

from fluid_analysis_util.__core__ import (
    accumulate_cell_metrics,
    compute_face_mean_velocity,
    compute_mean_eps,
)


def test_accumulate_cell_metrics_counts_faces_and_cell_eps() -> None:
    chunk_size = np.int32(4)
    face_vel_sums = np.zeros((1, 1, 1, 6, 3), dtype=np.float64)
    face_counts = np.zeros((1, 1, 1, 6), dtype=np.int64)
    cell_eps_sums = np.zeros((1, 1, 1), dtype=np.float64)
    cell_counts = np.zeros((1, 1, 1), dtype=np.int64)

    x = np.array([1, 4, 2], dtype=np.int32)
    y = np.array([1, 4, 2], dtype=np.int32)
    z = np.array([1, 4, 2], dtype=np.int32)
    u = np.array([1.0, 4.0, 10.0], dtype=np.float64)
    v = np.array([2.0, 5.0, 20.0], dtype=np.float64)
    w = np.array([3.0, 6.0, 30.0], dtype=np.float64)
    eps = np.array([5.0, 15.0, 20.0], dtype=np.float64)

    accumulate_cell_metrics(
        x,
        y,
        z,
        u,
        v,
        w,
        eps,
        chunk_size,
        face_vel_sums,
        face_counts,
        cell_eps_sums,
        cell_counts,
    )

    assert cell_counts[0, 0, 0] == 3
    assert cell_eps_sums[0, 0, 0] == 40.0

    np.testing.assert_array_equal(
        face_counts[0, 0, 0],
        np.array([1, 1, 1, 1, 1, 1]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 0],
        np.array([1.0, 2.0, 3.0]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 1],
        np.array([4.0, 5.0, 6.0]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 2],
        np.array([1.0, 2.0, 3.0]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 3],
        np.array([4.0, 5.0, 6.0]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 4],
        np.array([1.0, 2.0, 3.0]),
    )
    np.testing.assert_array_equal(
        face_vel_sums[0, 0, 0, 5],
        np.array([4.0, 5.0, 6.0]),
    )


def test_accumulate_cell_metrics_groups_points_by_chunk() -> None:
    chunk_size = np.int32(2)
    face_vel_sums = np.zeros((2, 1, 1, 6, 3), dtype=np.float64)
    face_counts = np.zeros((2, 1, 1, 6), dtype=np.int64)
    cell_eps_sums = np.zeros((2, 1, 1), dtype=np.float64)
    cell_counts = np.zeros((2, 1, 1), dtype=np.int64)

    x = np.array([1, 3], dtype=np.int32)
    y = np.array([1, 1], dtype=np.int32)
    z = np.array([1, 1], dtype=np.int32)
    u = np.array([2.0, 6.0], dtype=np.float64)
    v = np.array([3.0, 7.0], dtype=np.float64)
    w = np.array([4.0, 8.0], dtype=np.float64)
    eps = np.array([10.0, 30.0], dtype=np.float64)

    accumulate_cell_metrics(
        x,
        y,
        z,
        u,
        v,
        w,
        eps,
        chunk_size,
        face_vel_sums,
        face_counts,
        cell_eps_sums,
        cell_counts,
    )

    np.testing.assert_array_equal(cell_counts[:, 0, 0], np.array([1, 1]))
    np.testing.assert_array_equal(cell_eps_sums[:, 0, 0], np.array([10.0, 30.0]))


def test_compute_face_mean_velocity_avoids_zero_division() -> None:
    face_vel_sums = np.array(
        [
            [[
                [0.0, 0.0, 0.0],
                [8.0, 12.0, 16.0],
            ]],
        ]
    )
    face_counts = np.array([[[0, 2]]])

    result = compute_face_mean_velocity(face_vel_sums, face_counts)

    np.testing.assert_array_equal(
        result,
        np.array([
            [[
                [0.0, 0.0, 0.0],
                [4.0, 6.0, 8.0],
            ]],
        ]),
    )


def test_compute_mean_eps_avoids_zero_division() -> None:
    cell_eps_sums = np.array([[5.0, 0.0], [12.0, 18.0]])
    cell_counts = np.array([[1, 0], [3, 2]])

    result = compute_mean_eps(cell_eps_sums, cell_counts)

    np.testing.assert_array_equal(
        result,
        np.array([[5.0, 0.0], [4.0, 9.0]]),
    )
