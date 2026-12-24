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

# Reminder: update the RST file in docs/apidocs when adding new interfaces.
"""Functions for performing self-consistent configuration recovery."""

from __future__ import annotations

import operator
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ._coheriq_domain import _acceleration_candidate


@_acceleration_candidate
def recover_configurations(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine bitstrings based on average orbital occupancy and a target hamming weight for each spin species.

    This function refines each bit in isolation in an attempt to transform the Hilbert space
    represented by the input ``bitstring_matrix`` into a space closer to that which supports
    the ground state.

    .. note::

        This function makes the assumption that bit ``i`` represents the spin-down orbital
        corresponding to the spin-up orbital in bit ``i + N`` where ``N`` is the number of
        spatial orbitals and ``i < N``.

    Args:
        bitstring_matrix: A 2D array of bit values such that each row represents a single
            bitstring. Each row must have an even number of bits. An array of a non-``bool``
            dtype, such as ``0``/``1`` integers, is converted to ``bool``.
        probabilities: A 1D array specifying a probability distribution over the bitstrings.
            The entries must be finite and non-negative, and must not all be zero.
        avg_occupancies: A length-2 tuple of arrays holding the mean occupancy of the spin-up
            and spin-down orbitals, respectively. The occupancies should be formatted as:
            ``(array([occ_a_0, ..., occ_a_{N-1}]), array([occ_b_0, ..., occ_b_{N-1}]))``
            Each array must be finite and hold one entry per spatial orbital.
        num_elec_a: The number of spin-up electrons in the system.
        num_elec_b: The number of spin-down electrons in the system.
        rand_seed: A seed for controlling randomness. An acceleration engine may draw from a
            different random stream, so a given seed can produce different output under it.

    Returns:
        A refined bitstring matrix and an updated probability array.

    Raises:
        TypeError: The numbers of electrons must be integers.
        ValueError: The numbers of electrons must be non-negative.
        ValueError: ``bitstring_matrix`` must be 2D, with a nonzero, even number of columns.
        ValueError: The numbers of electrons must not exceed the number of spatial orbitals.
        ValueError: The number of elements in ``probabilities`` must equal the number of rows in ``bitstring_matrix``.
        ValueError: ``probabilities`` must be finite, non-negative, and not all zero.
        ValueError: ``avg_occupancies`` must hold two finite arrays, each with one entry per spatial orbital.
        ValueError: ``avg_occupancies`` cannot correct every bitstring: for some spin, fewer
            orbitals than electrons have positive occupancy, or more orbitals than
            electrons have occupancy at least 1. Occupancies in [0, 1] that sum to the
            number of electrons never raise this.

    References:
        [1]: J. Robledo-Moreno, et al., `Chemistry Beyond Exact Solutions on a Quantum-Centric Supercomputer <https://arxiv.org/abs/2405.05068>`_,
             arXiv:2405.05068 [quant-ph].
    """
    try:
        num_elec_a = operator.index(num_elec_a)
        num_elec_b = operator.index(num_elec_b)
    except TypeError:
        raise TypeError(
            "The numbers of electrons must be integers, not "
            f"{type(num_elec_a).__name__} and {type(num_elec_b).__name__}."
        ) from None
    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError("The numbers of electrons must be specified as non-negative integers.")

    bitstring_matrix = np.asarray(bitstring_matrix, dtype=bool)
    if (
        bitstring_matrix.ndim != 2
        or bitstring_matrix.shape[1] == 0
        or bitstring_matrix.shape[1] % 2 != 0
    ):
        raise ValueError(
            "The bitstring matrix must be a 2D array with a nonzero, even number of columns, "
            f"not shape {bitstring_matrix.shape}."
        )
    norb = bitstring_matrix.shape[1] // 2
    if num_elec_a > norb or num_elec_b > norb:
        raise ValueError(
            f"The numbers of electrons ({num_elec_a}, {num_elec_b}) must not exceed "
            f"the number of spatial orbitals ({norb})."
        )

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (bitstring_matrix.shape[0],):
        raise ValueError(
            "The number of elements in the probabilities array must match the number of rows in the bitstring matrix."
        )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("The probabilities must be finite and non-negative.")
    if probabilities.size and not np.any(probabilities):
        raise ValueError("The probabilities must not all be zero.")

    if len(avg_occupancies) != 2:
        raise ValueError("avg_occupancies must hold exactly two arrays (spin-up, spin-down).")
    occ_a, occ_b = (np.asarray(occ, dtype=float) for occ in avg_occupancies)
    for spin, occ, num_elec in (("alpha", occ_a, num_elec_a), ("beta", occ_b, num_elec_b)):
        if occ.shape != (norb,):
            raise ValueError(
                f"Each array of avg_occupancies must have shape ({norb},), matching half "
                f"the bitstring width, not {occ.shape}."
            )
        if not np.all(np.isfinite(occ)):
            raise ValueError("The occupancies must be finite.")
        # A bit's weight for adding an electron is zero exactly when its occupancy is at
        # most 0, and for removing one exactly when it is at least 1. These bounds let
        # every bitstring reach num_elec, whatever its weight.
        if np.count_nonzero(occ > 0) < num_elec or np.count_nonzero(occ >= 1) > num_elec:
            raise ValueError(
                f"The {spin} occupancies cannot correct every bitstring to {num_elec} "
                f"electrons: at least {num_elec} must be positive, and at most {num_elec} "
                "may be 1 or more."
            )

    if bitstring_matrix.shape[0] == 0:
        return np.empty((0, 2 * norb), dtype=bool), np.empty(0)

    return _recover_configurations(
        bitstring_matrix, probabilities, (occ_a, occ_b), num_elec_a, num_elec_b, rand_seed
    )


# A protected candidate (see _coheriq_domain): engines may override this
# instead of recover_configurations, to inherit the checks above.
@_acceleration_candidate
def _recover_configurations(
    bitstring_matrix: np.ndarray,
    probabilities: np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Implement :func:`recover_configurations` on inputs it has already validated."""
    rng = np.random.default_rng(rand_seed)

    corrected_dict: defaultdict[str, float] = defaultdict(float)
    occs_array = np.flip(avg_occupancies).flatten()
    for bitstring, freq in zip(bitstring_matrix, probabilities, strict=True):
        bs_corrected = _bitstring_correcting(
            bitstring,
            occs_array,
            [num_elec_b, num_elec_a],
            rng=rng,
        )
        bs_str = "".join("1" if bit else "0" for bit in bs_corrected)
        corrected_dict[bs_str] += freq
    bs_mat_out = np.array([[bit == "1" for bit in bs] for bs in corrected_dict])
    freqs_out = np.array([f for f in corrected_dict.values()])
    freqs_out = np.abs(freqs_out) / np.sum(np.abs(freqs_out))

    return bs_mat_out, freqs_out


def recover_configurations_single_species(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: np.ndarray,
    num_particles: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine bitstrings based on average orbital occupancy and a target hamming weight for a single species.

    This function refines each bit in isolation in an attempt to transform the Hilbert space
    represented by the input ``bitstring_matrix`` into a space closer to that which supports
    the ground state.

    .. note::

        This function makes the assumption that ``avg_occupancies[i]`` lines up with
        bit ``i`` counted from the right of each bitstring. Equivalently, ``avg_occupancies[N-1-i]``
        lines up with bit ``i`` counted from the left where ``N`` is the number of orbitals.

    Args:
        bitstring_matrix: A 2D array of bit values such that each row represents a single
            bitstring. An array of a non-``bool`` dtype, such as ``0``/``1`` integers, is
            converted to ``bool``.
        probabilities: A 1D array specifying a probability distribution over the bitstrings
        avg_occupancies: A 1D array holding the mean occupancy of each orbital. The occupancies
            should be formatted as: ``array([occ_0, ..., occ_{N-1}])``
        num_particles: The number of particles in the system.
        rand_seed: A seed for controlling randomness

    Returns:
        A refined bitstring matrix and an updated probability array.

    Raises:
        TypeError: The number of particles must be an integer.
        ValueError: The number of particles must be non-negative.
        ValueError: ``bitstring_matrix`` must be 2D, with a nonzero number of columns.
        ValueError: The number of particles must not exceed the number of orbitals.
        ValueError: The number of elements in ``probabilities`` must equal the number of rows in ``bitstring_matrix``.
        ValueError: ``probabilities`` must be finite, non-negative, and not all zero.
        ValueError: ``avg_occupancies`` must be a finite array with one entry per orbital.
        ValueError: ``avg_occupancies`` cannot correct every bitstring: fewer orbitals than
            particles have positive occupancy, or more orbitals than particles have
            occupancy at least 1. Occupancies in [0, 1] that sum to the number of
            particles never raise this.

    References:
        [1]: J. Robledo-Moreno, et al., `Chemistry Beyond Exact Solutions on a Quantum-Centric Supercomputer <https://arxiv.org/abs/2405.05068>`_,
             arXiv:2405.05068 [quant-ph].
    """
    rng = np.random.default_rng(rand_seed)

    # Validation
    try:
        num_particles = operator.index(num_particles)
    except TypeError:
        raise TypeError(
            f"The number of particles must be an integer, not {type(num_particles).__name__}."
        ) from None
    if num_particles < 0:
        raise ValueError("The number of particles must be specified as a non-negative integer.")

    bitstring_matrix = np.asarray(bitstring_matrix, dtype=bool)
    if bitstring_matrix.ndim != 2 or bitstring_matrix.shape[1] == 0:
        raise ValueError(
            "The bitstring matrix must be a 2D array with a nonzero number of columns, "
            f"not shape {bitstring_matrix.shape}."
        )
    norb = bitstring_matrix.shape[1]
    if num_particles > norb:
        raise ValueError(
            f"The number of particles ({num_particles}) must not exceed "
            f"the number of orbitals ({norb})."
        )

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (bitstring_matrix.shape[0],):
        raise ValueError(
            "The number of elements in the probabilities array must match the number of rows in the bitstring matrix."
        )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("The probabilities must be finite and non-negative.")
    if probabilities.size and not np.any(probabilities):
        raise ValueError("The probabilities must not all be zero.")

    avg_occupancies = np.asarray(avg_occupancies, dtype=float)
    if avg_occupancies.shape != (norb,):
        raise ValueError(
            f"avg_occupancies must have shape ({norb},), matching "
            f"the bitstring width, not {avg_occupancies.shape}."
        )
    if not np.all(np.isfinite(avg_occupancies)):
        raise ValueError("The occupancies must be finite.")

    # A bit's weight for adding a particle is zero exactly when its occupancy is at
    # most 0, and for removing one exactly when it is at least 1. These bounds let
    # every bitstring reach num_particles, whatever its weight.
    if (
        np.count_nonzero(avg_occupancies > 0) < num_particles
        or np.count_nonzero(avg_occupancies >= 1) > num_particles
    ):
        raise ValueError(
            f"The occupancies cannot correct every bitstring to {num_particles} "
            f"particles: at least {num_particles} must be positive, and at most {num_particles} "
            "may be 1 or more."
        )

    if bitstring_matrix.shape[0] == 0:
        return np.empty((0, norb), dtype=bool), np.empty(0)

    corrected_dict: defaultdict[str, float] = defaultdict(float)
    occs_array = np.flip(avg_occupancies)
    for bitstring, freq in zip(bitstring_matrix, probabilities, strict=True):
        bs_corrected = _bitstring_correcting(
            bitstring,
            occs_array,
            [num_particles],
            rng=rng,
        )
        bs_str = "".join("1" if bit else "0" for bit in bs_corrected)
        corrected_dict[bs_str] += freq
    bs_mat_out = np.array([[bit == "1" for bit in bs] for bs in corrected_dict])
    freqs_out = np.array([f for f in corrected_dict.values()])
    freqs_out = freqs_out / np.sum(freqs_out)

    return bs_mat_out, freqs_out


def _p_flip_0_to_1(ratio_exp: float, occ: float, eps: float = 0.01) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 0 to 1.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occ: The occupancy of a particular bit, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    # Occupancy is < than naive expectation.
    # Flip 0s to 1 with small (<eps) probability in this case
    if occ < ratio_exp:
        return occ * eps / ratio_exp

    # Occupancy is >= naive expectation.
    # The probability weight to flip the bit increases linearly from ``eps`` to
    # ``1.0`` as the occupation deviates further from the expected ratio
    if ratio_exp == 1.0:
        return eps
    slope = (1 - eps) / (1 - ratio_exp)
    intercept = 1 - slope
    return occ * slope + intercept


def _p_flip_1_to_0(ratio_exp: float, occ: float, eps: float = 0.01) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 1 to 0.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occ: The occupancy of a particular bit, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    return _p_flip_0_to_1(1 - ratio_exp, 1 - occ, eps)


def _bitstring_correcting(
    bit_array: np.ndarray,
    avg_occupancies: np.ndarray,
    hamming_weights: Sequence[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Use occupancy information and target hamming weight(s) to correct a bitstring.

    Args:
        bit_array: A 1D array of ``bool`` representations of bit values
        avg_occupancies: A 1D array containing the mean occupancy of each orbital.
        hamming_weights: A 1D array containing the target hamming weight(s). In the
            case of a 2 particle system, the target hamming weight of the left half
            of the bitstring comes first.
        rng: A random number generator

    Returns:
        A corrected bitstring

    """
    # This function must not mutate the input arrays.
    bit_array = bit_array.copy()

    num_bits = bit_array.shape[0]
    num_species = len(hamming_weights)

    partition_size = num_bits // num_species

    # Get the probability of flipping each bit based on the avg occupancy of each bit and the target hamming weight
    probs_table = np.zeros((num_species, partition_size))
    offset = 0
    for s in range(num_species):
        for i in range(partition_size):
            if bit_array[i + offset]:
                probs_table[s][i] = _p_flip_1_to_0(
                    hamming_weights[s] / partition_size, avg_occupancies[i + offset], 0.01
                )
            else:
                probs_table[s][i] = _p_flip_0_to_1(
                    hamming_weights[s] / partition_size, avg_occupancies[i + offset], 0.01
                )

        # Force probabilities to be beween 0 and 1, which can fail due to floating point precision
        probs_table[s] = np.minimum(1, np.maximum(0, probs_table[s]))
        offset += partition_size

    ######################## Handle bits starting with left then right ########################
    start_idx = 0
    end_idx = partition_size
    for s in range(num_species):
        # Get difference between # of 1s and expected # of 1s
        n = np.sum(bit_array[start_idx:end_idx])
        n_diff = n - hamming_weights[s]

        if n_diff != 0:
            # Normalize
            probs_table[s] /= np.sum(probs_table[s])

            # Too many electrons
            if n_diff > 0:
                indices_occupied = np.where(bit_array[start_idx:end_idx])[0]
                # Get the probabilities that each 1 should be flipped to 0
                p_choice = probs_table[s][bit_array[start_idx:end_idx]] / np.sum(
                    probs_table[s][bit_array[start_idx:end_idx]]
                )
                # Correct the hamming by probabilistically flipping some bits to flip to 0
                indices_to_flip = rng.choice(
                    indices_occupied, size=round(n_diff), replace=False, p=p_choice
                )
                bit_array[start_idx:end_idx][indices_to_flip] = False

            # Too few electrons
            if n_diff < 0:
                indices_empty = np.where(np.logical_not(bit_array[start_idx:end_idx]))[0]
                # Get the probabilities that each 0 should be flipped to 1
                p_choice = probs_table[s][np.logical_not(bit_array[start_idx:end_idx])] / np.sum(
                    probs_table[s][np.logical_not(bit_array[start_idx:end_idx])]
                )
                # Correct the hamming by probabilistically flipping some bits to flip to 1
                indices_to_flip = rng.choice(
                    indices_empty, size=round(np.abs(n_diff)), replace=False, p=p_choice
                )
                bit_array[start_idx:end_idx][indices_to_flip] = np.logical_not(
                    bit_array[start_idx:end_idx][indices_to_flip]
                )

        start_idx += partition_size
        end_idx += partition_size

    return bit_array
