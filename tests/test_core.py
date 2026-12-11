import numpy as np

from fluid_strain_analysis.__core__ import (
    _split_into_chunks,
    accumulate_cell_metrics,
    compute_face_average_velocity,
    compute_eps_avg,
    compute_velocity_grad_tensor,
    get_dataset_metadata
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


def test_compute_face_average_velocity_avoids_zero_division() -> None:
    face_vel_sums = np.array(
        [
            [[
                [0.0, 0.0, 0.0],
                [8.0, 12.0, 16.0],
            ]],
        ]
    )
    face_counts = np.array([[[0, 2]]])

    result = compute_face_average_velocity(face_vel_sums, face_counts)

    np.testing.assert_array_equal(
        result,
        np.array([
            [[
                [0.0, 0.0, 0.0],
                [4.0, 6.0, 8.0],
            ]],
        ]),
    )


def test_compute_eps_avg_avoids_zero_division() -> None:
    cell_eps_sums = np.array([[5.0, 0.0], [12.0, 18.0]])
    cell_counts = np.array([[1, 0], [3, 2]])

    result = compute_eps_avg(cell_eps_sums, cell_counts)

    np.testing.assert_array_equal(
        result,
        np.array([[5.0, 0.0], [4.0, 9.0]]),
    )


def test_compute_velocity_grad_tensor_has_chunk_cube_shape() -> None:
    chunk_size = 3
    face_mean_velocities = np.zeros(
        (chunk_size, chunk_size, chunk_size, 6, 3),
        dtype=np.float64,
    )

    result = compute_velocity_grad_tensor(
        face_mean_velocities,
        chunk_size=chunk_size,
        grid_size=4096,
    )

    assert result.shape == (chunk_size, chunk_size, chunk_size, 3, 3)


def test_compute_velocity_grad_tensor_calculates_velocity_derivatives() -> None:
    chunk_size = 2
    grid_size = 4096
    spacing = 2 * np.pi / (chunk_size - 1) / grid_size

    face_mean_velocities = np.zeros((chunk_size, chunk_size, chunk_size, 6, 3))

    face_mean_velocities[:, :, :, 0, :] = 0.0
    face_mean_velocities[:, :, :, 1, :] = spacing * np.array([1.0, 2.0, 3.0])
    face_mean_velocities[:, :, :, 2, :] = 0.0
    face_mean_velocities[:, :, :, 3, :] = spacing * np.array([4.0, 5.0, 6.0])
    face_mean_velocities[:, :, :, 4, :] = 0.0
    face_mean_velocities[:, :, :, 5, :] = spacing * np.array([7.0, 8.0, 9.0])

    result = compute_velocity_grad_tensor(
        face_mean_velocities,
        chunk_size=chunk_size,
        grid_size=grid_size,
    )

    expected = np.array(
        [
            [1.0, 4.0, 7.0],
            [2.0, 5.0, 8.0],
            [3.0, 6.0, 9.0],
        ]
    )
    expected = np.broadcast_to(
        expected,
        (chunk_size, chunk_size, chunk_size, 3, 3),
    )
    np.testing.assert_allclose(result, expected)


def test_split_into_chunks_distributes_remainder_to_earlier_chunks() -> None:
    items = ["a", "b", "c", "d", "e", "f", "g"]

    chunks = _split_into_chunks(items, 3)

    assert chunks == [["a", "b", "c"], ["d", "e"], ["f", "g"]]


def test_split_into_chunks_returns_requested_number_of_chunks() -> None:
    items = ["a", "b"]

    chunks = _split_into_chunks(items, 4)

    assert chunks == [["a"], ["b"], [], []]


def test_split_into_chunks_handles_empty_items() -> None:
    chunks = _split_into_chunks([], 3)

    assert chunks == [[], [], []]


def test_dataset_metadata():
    file_pattern, size = get_dataset_metadata("keta2_4096")

    assert file_pattern == "/mnt/arrow_files/keta2_4096_12800/data/keta2_4096_*.arrow"
    assert size == 4096
