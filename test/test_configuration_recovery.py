# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for configuration_recovery submodule."""

import itertools
import unittest
import warnings

import numpy as np
import pytest
from qiskit_sqd.configuration_recovery import (
    recover_configurations,
    recover_configurations_single_species,
)


class TestConfigurationRecovery(unittest.TestCase):
    def test_recover_configurations(self):
        with self.subTest("Empty test"):
            num_orbs = 6
            ham_l = 1
            ham_r = 0
            empty_mat = np.empty((0, num_orbs))
            empty_probs = np.empty((0,))
            occs = (np.full(num_orbs // 2, 0.5), np.full(num_orbs // 2, 0.5))
            mat_rec, probs_rec = recover_configurations(
                empty_mat, empty_probs, occs, num_elec_a=ham_r, num_elec_b=ham_l
            )
            self.assertEqual(0, mat_rec.size)
            self.assertEqual(0, probs_rec.size)
        with self.subTest("Basic test. Zeros to ones."):
            bs_mat = np.array([[False, False, False, False]])
            probs = np.array([1.0])
            occs = (np.array([1.0, 1.0]), np.array([1.0, 1.0]))
            num_a = 2
            num_b = 2
            expected_mat = np.array([[True, True, True, True]])
            expected_probs = np.array([1.0])
            mat_rec, probs_rec = recover_configurations(
                bs_mat, probs, occs, num_a, num_b, rand_seed=4224
            )
            self.assertTrue((expected_mat == mat_rec).all())
            self.assertTrue((expected_probs == probs_rec).all())
        with self.subTest("Basic test. Ones to zeros."):
            bs_mat = np.array([[True, True, True, True]])
            probs = np.array([1.0])
            occs = (np.array([0.0, 0.0]), np.array([0.0, 0.0]))
            num_a = 0
            num_b = 0
            expected_mat = np.array([[False, False, False, False]])
            expected_probs = np.array([1.0])
            mat_rec, probs_rec = recover_configurations(
                bs_mat, probs, occs, num_a, num_b, rand_seed=4224
            )
            self.assertTrue((expected_mat == mat_rec).all())
            self.assertTrue((expected_probs == probs_rec).all())
        with self.subTest("Basic test. Mismatching orbitals."):
            bs_mat = np.array([[True, True, True, True]])
            probs = np.array([1.0])
            occs = (np.array([0.0, 0.0]), np.array([1.0, 0.0]))
            num_a = 0
            num_b = 1
            expected_mat = np.array([[False, True, False, False]])
            expected_probs = np.array([1.0])
            mat_rec, probs_rec = recover_configurations(
                bs_mat, probs, occs, num_a, num_b, rand_seed=4224
            )
            self.assertTrue((expected_mat == mat_rec).all())
            self.assertTrue((expected_probs == probs_rec).all())
        with self.subTest("Test with more than 72 bits. Ones to zeros."):
            n_bits = 74
            rng = np.random.default_rng(554)
            bs_mat = rng.integers(2, size=(1, n_bits), dtype=bool)
            probs = np.array([1.0])
            occs = (np.zeros(n_bits // 2), np.zeros(n_bits // 2))
            num_a = 0
            num_b = 0
            expected_mat = np.zeros((1, n_bits), dtype=bool)
            expected_probs = np.array([1.0])
            mat_rec, probs_rec = recover_configurations(
                bs_mat, probs, occs, num_a, num_b, rand_seed=4224
            )
            self.assertTrue((expected_mat == mat_rec).all())
            self.assertTrue((expected_probs == probs_rec).all())
        with self.subTest("Bad hamming."):
            bs_mat = np.array([[True, True, True, True]])
            probs = np.array([1.0])
            occs = (np.array([0.0, 0.0]), np.array([0.0, 0.0]))
            num_a = 0
            num_b = -1
            with pytest.raises(ValueError) as e_info:
                recover_configurations(bs_mat, probs, occs, num_a, num_b, rand_seed=4224)
            assert (
                e_info.value.args[0]
                == "The numbers of electrons must be specified as non-negative integers."
            )
        with self.subTest("Mismatched probabilities length."):
            bs_mat = np.array([[True, False, True, False], [False, True, False, True]])
            occs = (np.array([0.5, 0.5]), np.array([0.5, 0.5]))
            for probs in (np.array([1.0]), np.array([0.5, 0.25, 0.25])):
                with pytest.raises(ValueError):
                    recover_configurations(bs_mat, probs, occs, 1, 1, rand_seed=4224)

    def test_recover_configurations_single_species(self):
        with self.subTest("Only the total Hamming weight is conserved"):
            num_particles = 2
            bs_mat = np.array([[False, False, True, True]])
            probs = np.array([1.0])
            occs = np.array([0.5, 0.5, 0.5, 0.5])
            mat_rec, probs_rec = recover_configurations_single_species(
                bs_mat, probs, occs, num_particles, rand_seed=4224
            )
            self.assertTrue((mat_rec == bs_mat).all())
            self.assertTrue((probs_rec == np.array([1.0])).all())
        with self.subTest("Basic test. Zeroes to ones."):
            num_particles = 1
            bs_mat = np.array([[False, False, False, False]])
            expected_mat = np.array([[False, True, False, False]])
            probs = np.array([1.0])
            occs = np.array([0.0, 0.0, 1.0, 0.0])
            mat_rec, probs_rec = recover_configurations_single_species(
                bs_mat, probs, occs, num_particles, rand_seed=4224
            )
            self.assertTrue((mat_rec == expected_mat).all())
            self.assertTrue((probs_rec == np.array([1.0])).all())
        with self.subTest("Basic test. Ones to zeroes."):
            num_particles = 3
            bs_mat = np.array([[True, True, True, True]])
            expected_mat = np.array([[True, False, True, True]])
            probs = np.array([1.0])
            occs = np.array([1.0, 1.0, 0.0, 1.0])
            mat_rec, probs_rec = recover_configurations_single_species(
                bs_mat, probs, occs, num_particles, rand_seed=4224
            )
            self.assertTrue((mat_rec == expected_mat).all())
            self.assertTrue((probs_rec == np.array([1.0])).all())
        with self.subTest("Test with more than 72 bits. Ones to zeros."):
            n_bits = 74
            rng = np.random.default_rng(554)
            bs_mat = rng.integers(2, size=(1, n_bits), dtype=bool)
            probs = np.array([1.0])
            occs = np.zeros(n_bits)
            num_particles = 0
            expected_mat = np.zeros((1, n_bits), dtype=bool)
            expected_probs = np.array([1.0])
            mat_rec, probs_rec = recover_configurations_single_species(
                bs_mat, probs, occs, num_particles, rand_seed=4224
            )
            self.assertTrue((expected_mat == mat_rec).all())
            self.assertTrue((expected_probs == probs_rec).all())
        with self.subTest("Bad hamming."):
            bs_mat = np.array([[True, True]])
            probs = np.array([1.0])
            occs = np.array([0.0, 0.0])
            num_particles = -1
            with pytest.raises(ValueError) as e_info:
                recover_configurations_single_species(
                    bs_mat, probs, occs, num_particles, rand_seed=4224
                )
            assert (
                e_info.value.args[0]
                == "The number of particles must be specified as a non-negative integer."
            )


# The public layout: the left half of each row is beta (spin-down), the right half
# is alpha (spin-up), and orbital 0 of each half is its rightmost column.
def _alpha_col(norb, k):
    return 2 * norb - 1 - k


def _beta_col(norb, k):
    return norb - 1 - k


def _one_hot(norb, k):
    occ = np.zeros(norb)
    occ[k] = 1.0
    return occ


@pytest.mark.parametrize(
    "norb, num_a, num_b",
    [
        (4, 1, 3),
        (4, 3, 1),
        (5, 0, 5),
        (5, 5, 0),
        (6, 2, 4),
        # Rows of 64 bits and wider.
        (32, 7, 25),
        (33, 20, 3),
        (40, 13, 31),
    ],
)
def test_hamming_weight_of_each_half(norb, num_a, num_b):
    rng = np.random.default_rng(norb * 100 + num_a)
    n_samples = 100
    bs_mat = rng.integers(2, size=(n_samples, 2 * norb), dtype=bool)
    probs = rng.random(n_samples)
    occs = (rng.uniform(0.05, 0.95, norb), rng.uniform(0.05, 0.95, norb))
    mat_rec, probs_rec = recover_configurations(bs_mat, probs, occs, num_a, num_b, rand_seed=1)
    assert mat_rec.dtype == bool
    assert mat_rec.ndim == 2
    assert mat_rec.shape[1] == 2 * norb
    assert mat_rec.shape[0] == probs_rec.shape[0]
    np.testing.assert_array_equal(mat_rec[:, norb:].sum(axis=1), num_a)
    np.testing.assert_array_equal(mat_rec[:, :norb].sum(axis=1), num_b)
    assert len({tuple(row) for row in mat_rec.tolist()}) == mat_rec.shape[0]
    assert np.all(probs_rec >= 0)
    assert probs_rec.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("norb", [3, 40])
def test_orbital_to_column_mapping(norb):
    # One-hot occupancies make the correction deterministic, so each case
    # pins exactly which column holds a given orbital of a given spin.
    for k_a, k_b in [(0, norb - 1), (norb - 1, 0), (1, norb // 2), (norb // 2, 1)]:
        # Adding electrons: the only nonzero flip weight is on the occupied orbital.
        mat_rec, _ = recover_configurations(
            np.zeros((1, 2 * norb), dtype=bool),
            np.array([1.0]),
            (_one_hot(norb, k_a), _one_hot(norb, k_b)),
            1,
            1,
            rand_seed=1,
        )
        expected = np.zeros(2 * norb, dtype=bool)
        expected[_alpha_col(norb, k_a)] = True
        expected[_beta_col(norb, k_b)] = True
        np.testing.assert_array_equal(mat_rec, [expected])

        # Removing electrons: the only nonzero flip weight is on the empty orbital.
        mat_rec, _ = recover_configurations(
            np.ones((1, 2 * norb), dtype=bool),
            np.array([1.0]),
            (1 - _one_hot(norb, k_a), 1 - _one_hot(norb, k_b)),
            norb - 1,
            norb - 1,
            rand_seed=1,
        )
        np.testing.assert_array_equal(mat_rec, [~expected])


def test_alpha_and_beta_targets_not_swapped():
    norb = 4
    # Start with the alpha half full and the beta half empty.  Alpha must lose
    # orbitals 2 and 3; beta must gain orbital 0 only.
    bs = np.zeros(2 * norb, dtype=bool)
    bs[norb:] = True
    occ_a = np.array([1.0, 1.0, 0.0, 0.0])
    occ_b = np.array([1.0, 0.0, 0.0, 0.0])
    mat_rec, _ = recover_configurations(
        np.array([bs]), np.array([1.0]), (occ_a, occ_b), 2, 1, rand_seed=1
    )
    expected = np.zeros(2 * norb, dtype=bool)
    expected[[_alpha_col(norb, 0), _alpha_col(norb, 1), _beta_col(norb, 0)]] = True
    np.testing.assert_array_equal(mat_rec, [expected])


def test_occupancies_slightly_outside_unit_interval():
    # Occupancies from a numerical solver can stray past 0 or 1 by rounding.
    norb = 3
    tiny = 1e-12
    occ_a = np.array([-tiny, 1 + tiny, -tiny])
    occ_b = np.array([1 + tiny, -tiny, -tiny])
    mat_rec, _ = recover_configurations(
        np.zeros((1, 2 * norb), dtype=bool), np.array([1.0]), (occ_a, occ_b), 1, 1, rand_seed=1
    )
    expected = np.zeros(2 * norb, dtype=bool)
    expected[[_alpha_col(norb, 1), _beta_col(norb, 0)]] = True
    np.testing.assert_array_equal(mat_rec, [expected])


def test_correct_bitstrings_pass_through_in_order():
    # Rows that already have the target weights are left alone, so the output
    # is exactly the deduplicated input, in order of first appearance.
    bs_mat = np.array(
        [
            [0, 1, 1, 0, 0, 1],
            [1, 0, 1, 0, 1, 0],
            [0, 1, 1, 0, 0, 1],
            [1, 1, 0, 1, 0, 0],
            [1, 0, 1, 0, 1, 0],
        ],
        dtype=bool,
    )
    # Raw counts: the output must be normalized regardless.
    counts = [3, 1, 2, 4, 2]
    occs = (np.full(3, 0.5), np.full(3, 0.5))
    mat_rec, probs_rec = recover_configurations(bs_mat, counts, occs, 1, 2, rand_seed=1)
    np.testing.assert_array_equal(mat_rec, bs_mat[[0, 1, 3]])
    np.testing.assert_allclose(probs_rec, np.array([5, 3, 4]) / 12)


def test_merged_duplicates_keep_first_appearance_order():
    # Distinct inputs that correct to the same output are merged at the
    # position where that output first appears.
    occs = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    bs_mat = np.array(
        [
            [0, 0, 1, 1],  # alpha too full -> [1, 0, 0, 1]
            [1, 0, 1, 0],  # already correct, distinct output
            [1, 1, 0, 0],  # beta too full, alpha empty -> [1, 0, 0, 1]
            [1, 0, 0, 1],  # already the target
        ],
        dtype=bool,
    )
    mat_rec, probs_rec = recover_configurations(
        bs_mat, np.array([0.1, 0.2, 0.3, 0.4]), occs, 1, 1, rand_seed=1
    )
    np.testing.assert_array_equal(mat_rec, [[1, 0, 0, 1], [1, 0, 1, 0]])
    np.testing.assert_allclose(probs_rec, [0.8, 0.2])


def test_inputs_not_mutated():
    rng = np.random.default_rng(3)
    norb = 5
    bs_mat = rng.integers(2, size=(20, 2 * norb), dtype=bool)
    probs = rng.random(20)
    occs = (rng.uniform(0.05, 0.95, norb), rng.uniform(0.05, 0.95, norb))
    bs_copy, probs_copy = bs_mat.copy(), probs.copy()
    occs_copy = (occs[0].copy(), occs[1].copy())
    recover_configurations(bs_mat, probs, occs, 2, 3, rand_seed=1)
    np.testing.assert_array_equal(bs_mat, bs_copy)
    np.testing.assert_array_equal(probs, probs_copy)
    np.testing.assert_array_equal(occs[0], occs_copy[0])
    np.testing.assert_array_equal(occs[1], occs_copy[1])


def test_reproducible_with_seed():
    rng = np.random.default_rng(5)
    norb = 6
    bs_mat = rng.integers(2, size=(50, 2 * norb), dtype=bool)
    probs = rng.random(50)
    occs = (rng.uniform(0.05, 0.95, norb), rng.uniform(0.05, 0.95, norb))
    args = (bs_mat, probs, occs, 2, 4)
    for seed_a, seed_b in [(42, 42), (np.random.default_rng(42), np.random.default_rng(42))]:
        mat_1, probs_1 = recover_configurations(*args, rand_seed=seed_a)
        mat_2, probs_2 = recover_configurations(*args, rand_seed=seed_b)
        np.testing.assert_array_equal(mat_1, mat_2)
        np.testing.assert_array_equal(probs_1, probs_2)


def _p_flip_0_to_1(ratio_exp, occ, eps=0.01):
    # The flip weight of Robledo-Moreno et al., restated so that this test is
    # independent of the implementation under test.
    if occ < ratio_exp:
        return occ * eps / ratio_exp
    slope = (1 - eps) / (1 - ratio_exp)
    return occ * slope + 1 - slope


def _subset_distribution(weights, num_flip):
    """Exact distribution of the index set drawn by successive weighted sampling."""
    dist = {}
    for order in itertools.permutations(range(len(weights)), num_flip):
        p = 1.0
        remaining = sum(weights)
        for i in order:
            p *= weights[i] / remaining
            remaining -= weights[i]
        key = frozenset(order)
        dist[key] = dist.get(key, 0.0) + p
    return dist


@pytest.mark.parametrize(
    "occ_a, num_a, occ_b, num_b",
    [
        # Both flip-weight branches (occupancy above and below the filling
        # ratio), with one half gaining and the other losing electrons.
        ([0.95, 0.85, 0.75], 2, [0.1, 0.3, 0.2], 1),
        ([0.2, 0.1, 0.3], 1, [0.6, 0.9, 0.7], 3),
    ],
)
def test_flip_distribution(occ_a, num_a, occ_b, num_b):
    # Repeating one row many times turns the output probabilities into the
    # empirical distribution of corrected bitstrings.
    norb = 3
    n_rows = 20_000
    alpha_start = num_a > 1  # alpha half all ones if it must lose electrons
    beta_start = not alpha_start
    row = np.zeros(2 * norb, dtype=bool)
    row[norb:] = alpha_start
    row[:norb] = beta_start
    # Exact per-half distributions, as sets of flipped orbitals.
    halves = []
    for occ, num, start in [(occ_a, num_a, alpha_start), (occ_b, num_b, beta_start)]:
        ratio = num / norb
        if start:
            weights = [_p_flip_0_to_1(1 - ratio, 1 - o) for o in occ]
            num_flip = norb - num
        else:
            weights = [_p_flip_0_to_1(ratio, o) for o in occ]
            num_flip = num
        halves.append(_subset_distribution(weights, num_flip))
    expected = {}
    for flips_a, p_a in halves[0].items():
        for flips_b, p_b in halves[1].items():
            bs = row.copy()
            bs[[_alpha_col(norb, k) for k in flips_a]] ^= True
            bs[[_beta_col(norb, k) for k in flips_b]] ^= True
            expected[tuple(bs.tolist())] = p_a * p_b

    mat_rec, probs_rec = recover_configurations(
        np.tile(row, (n_rows, 1)),
        np.full(n_rows, 1 / n_rows),
        (np.array(occ_a), np.array(occ_b)),
        num_a,
        num_b,
        rand_seed=2024,
    )
    observed = dict(zip(map(tuple, mat_rec.tolist()), probs_rec, strict=True))
    assert set(observed) <= set(expected)
    for bs, p in expected.items():
        sigma = np.sqrt(p * (1 - p) / n_rows)
        assert observed.get(bs, 0.0) == pytest.approx(p, abs=5 * sigma + 1e-12), bs


def _valid_inputs():
    """Return arguments that recover_configurations accepts, for 2 spatial orbitals."""
    bs_mat = np.array([[True, False, True, False], [False, True, False, True]])
    probs = np.array([0.5, 0.5])
    occs = (np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    return bs_mat, probs, occs, 1, 1


@pytest.mark.parametrize(
    "replace",
    [
        pytest.param({"bs_mat": np.array([True, False, True, False])}, id="1d-matrix"),
        pytest.param({"bs_mat": np.zeros((2, 5), dtype=bool)}, id="odd-width"),
        pytest.param(
            {
                "bs_mat": np.zeros((2, 0), dtype=bool),
                "occs": (np.empty(0), np.empty(0)),
                "num_a": 0,
                "num_b": 0,
            },
            id="zero-width",
        ),
        pytest.param({"num_a": -1}, id="negative-alpha"),
        pytest.param({"num_b": -1}, id="negative-beta"),
        pytest.param({"num_a": 3}, id="too-many-alpha"),
        pytest.param({"num_b": 3}, id="too-many-beta"),
        pytest.param({"probs": np.array([0.5, -0.5])}, id="negative-probability"),
        pytest.param({"probs": np.array([0.5, np.nan])}, id="nan-probability"),
        pytest.param({"probs": np.array([0.5, np.inf])}, id="inf-probability"),
        pytest.param({"probs": np.array([0.0, 0.0])}, id="all-zero-probabilities"),
        pytest.param({"probs": np.array([[0.5, 0.5]])}, id="2d-probabilities"),
        pytest.param({"occs": (np.array([0.5, 0.5]),)}, id="one-occupancy-array"),
        pytest.param({"occs": (np.full(3, 0.5), np.full(2, 0.5))}, id="occupancies-too-long"),
        pytest.param({"occs": (np.full(2, 0.5), np.full(1, 0.5))}, id="occupancies-too-short"),
        pytest.param({"occs": (np.array([0.5, np.nan]), np.full(2, 0.5))}, id="nan-occupancy"),
        pytest.param({"occs": (np.full(2, 0.5), np.array([np.inf, 0.5]))}, id="inf-occupancy"),
    ],
)
def test_invalid_inputs_raise(replace):
    bs_mat, probs, occs, num_a, num_b = _valid_inputs()
    args = {"bs_mat": bs_mat, "probs": probs, "occs": occs, "num_a": num_a, "num_b": num_b}
    args.update(replace)
    with pytest.raises(ValueError):
        recover_configurations(
            args["bs_mat"], args["probs"], args["occs"], args["num_a"], args["num_b"], 1
        )


@pytest.mark.parametrize(
    "num_a, num_b", [(1.5, 1), (1, 1.5), (1.0, 1)], ids=["alpha", "beta", "integral-float"]
)
def test_non_integer_electron_counts_raise(num_a, num_b):
    bs_mat, probs, occs, _, _ = _valid_inputs()
    with pytest.raises(TypeError):
        recover_configurations(bs_mat, probs, occs, num_a, num_b, rand_seed=1)


def test_numpy_integer_electron_counts_accepted():
    bs_mat, probs, occs, num_a, num_b = _valid_inputs()
    expected = recover_configurations(bs_mat, probs, occs, num_a, num_b, rand_seed=1)
    actual = recover_configurations(
        bs_mat, probs, occs, np.int64(num_a), np.uint8(num_b), rand_seed=1
    )
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize(
    "row, occ_a, num_a",
    [
        # Adding an electron, but every empty orbital has occupancy 0.
        ([False, False, False], [0.0, 0.0, 0.0], 1),
        # Adding two electrons, but only one empty orbital has nonzero occupancy.
        ([False, False, False], [0.0, 0.0, 0.5], 2),
        # Removing an electron, but both occupied orbitals (0 and 1, the rightmost
        # columns) have occupancy 1.
        ([False, True, True], [1.0, 1.0, 0.0], 1),
    ],
)
def test_impossible_correction_raises(row, occ_a, num_a):
    # Only the alpha (right) half needs correcting; the beta half is already right.
    norb = 3
    bs_mat = np.array([[False, False, False, *row]])
    occs = (np.array(occ_a), np.zeros(norb))
    with pytest.raises(ValueError):
        recover_configurations(bs_mat, np.array([1.0]), occs, num_a, 0, rand_seed=1)


@pytest.mark.parametrize("norb", [1, 2, 3])
def test_1d_occupancies_raise(norb):
    # At norb=1 the 1D array has two entries, like a valid (alpha, beta) pair, so it
    # gets past the pair check and is rejected by the per-array shape check instead.
    bs_mat = np.ones((1, 2 * norb), dtype=bool)
    occs = np.full(2 * norb, 0.5)
    with pytest.raises(ValueError):
        recover_configurations(bs_mat, np.array([1.0]), occs, norb, norb, rand_seed=1)


@pytest.mark.parametrize(
    "occ_a, num_a",
    [
        pytest.param([0.0, 0.0, 0.5], 2, id="too-few-positive"),
        pytest.param([1.0, 1.0, 0.0], 1, id="too-many-full"),
    ],
)
def test_inconsistent_occupancies_raise_without_a_row_needing_them(occ_a, num_a):
    # The check depends on the occupancies alone, not on which rows were sampled.
    norb = 3
    bs_mat = np.zeros((1, 2 * norb), dtype=bool)
    bs_mat[0, 2 * norb - num_a :] = True
    occs = (np.array(occ_a), np.zeros(norb))
    with pytest.raises(ValueError):
        recover_configurations(bs_mat, np.array([1.0]), occs, num_a, 0, rand_seed=1)


def test_empty_input_returns_empty_bool_matrix():
    norb = 3
    occs = (np.full(norb, 0.5), np.full(norb, 0.5))
    mat_rec, probs_rec = recover_configurations(
        np.empty((0, 2 * norb), dtype=bool), np.empty(0), occs, 1, 2, rand_seed=1
    )
    assert mat_rec.shape == (0, 2 * norb)
    assert mat_rec.dtype == bool
    assert probs_rec.shape == (0,)


def test_no_correction_needed_with_all_weights_zero():
    # Regression test for #274: a half that needs no flip must not divide by zero.
    bs_mat = np.array([[False, False, True, True, False, False, True, True]])
    occs = (np.array([1.0, 1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0, 0.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mat_rec, probs_rec = recover_configurations(bs_mat, np.array([1.0]), occs, 2, 2, 1)
    np.testing.assert_array_equal(mat_rec, bs_mat)
    np.testing.assert_array_equal(probs_rec, [1.0])


def test_integer_matrix_matches_bool():
    rng = np.random.default_rng(7)
    norb = 5
    bs_bool = rng.integers(2, size=(30, 2 * norb)).astype(bool)
    probs = rng.random(30)
    occs = (rng.random(norb), rng.random(norb))
    expected = recover_configurations(bs_bool, probs, occs, 2, 3, rand_seed=11)
    actual = recover_configurations(bs_bool.astype(np.int64), probs, occs, 2, 3, rand_seed=11)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize("seed", range(20))
def test_consistent_occupancies_always_correctable(seed):
    # Occupancies averaged over strings of the target weight, as an SCI state's are,
    # leave enough nonzero weights for any correction, even when some are exactly 0 or 1.
    rng = np.random.default_rng(seed)
    norb = int(rng.integers(2, 9))
    num_elec = [int(rng.integers(0, norb + 1)) for _ in range(2)]
    occs = []
    for n in num_elec:
        strings = np.zeros((int(rng.integers(1, 4)), norb))
        for row in strings:
            row[rng.choice(norb, n, replace=False)] = 1
        weights = rng.random(len(strings))
        occs.append(weights / weights.sum() @ strings)
    bs_mat = rng.integers(2, size=(50, 2 * norb)).astype(bool)
    mat_rec, _ = recover_configurations(
        bs_mat, np.full(50, 0.02), tuple(occs), num_elec[0], num_elec[1], rand_seed=seed
    )
    np.testing.assert_array_equal(mat_rec[:, norb:].sum(axis=1), num_elec[0])
    np.testing.assert_array_equal(mat_rec[:, :norb].sum(axis=1), num_elec[1])
