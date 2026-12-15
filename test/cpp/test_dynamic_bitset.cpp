// This code is a Qiskit project.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

// Randomized comparison of DynamicBitset against std::vector<bool>.
//
// recover_configurations masks each half of a bitstring with a left shift
// followed by a right shift, so a shift that mishandles a 64-bit block boundary
// silently miscounts a spin sector.  Widths run past several block boundaries,
// and shifts run past the width, to cover the carry and the clear-all paths.

#include <cstddef>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include "dynamic_bitset.hpp"

using qiskit_sqd_accel::DynamicBitset;

static DynamicBitset from_reference(const std::vector<bool> &ref)
{
    DynamicBitset bs(ref.size());
    for (std::size_t j = 0; j < ref.size(); ++j) {
        if (ref[j]) {
            bs.set(j);
        }
    }
    return bs;
}

static std::vector<bool>
shifted_reference(const std::vector<bool> &ref, std::size_t shift, bool left)
{
    const std::size_t n = ref.size();
    std::vector<bool> out(n, false);
    for (std::size_t j = 0; j < n; ++j) {
        if (left && j >= shift) {
            out[j] = ref[j - shift];
        } else if (!left && j + shift < n) {
            out[j] = ref[j + shift];
        }
    }
    return out;
}

int main()
{
    constexpr int num_trials = 200000;
    constexpr std::size_t max_width = 300;
    std::mt19937_64 rng(1234);
    int failures = 0;

    for (int trial = 0; trial < num_trials && failures < 10; ++trial) {
        const std::size_t n = rng() % max_width;
        std::vector<bool> ref(n);
        for (std::size_t j = 0; j < n; ++j) {
            ref[j] = (rng() & 1) != 0;
        }
        DynamicBitset bs = from_reference(ref);

        // A few past the width, so `shift >= size()` is exercised too.
        const std::size_t shift = rng() % (n + 3);
        const bool left = (rng() & 1) != 0;
        if (left) {
            bs <<= shift;
        } else {
            bs >>= shift;
        }
        const std::vector<bool> expected = shifted_reference(ref, shift, left);

        bool ok = bs.size() == n;
        std::size_t expected_count = 0;
        for (std::size_t j = 0; ok && j < n; ++j) {
            ok = bs[j] == expected[j];
            expected_count += expected[j] ? 1 : 0;
        }
        ok = ok && bs.count() == expected_count;

        // Equality and hashing depend on the unused high bits staying zero, so
        // compare against a bitset built directly from the expected bits.
        const DynamicBitset direct = from_reference(expected);
        ok = ok && bs == direct;
        ok = ok && std::hash<DynamicBitset>{}(bs) == std::hash<DynamicBitset>{}(direct);

        if (!ok) {
            std::fprintf(
                stderr, "mismatch: width %zu, %s shift by %zu\n", n, left ? "left" : "right",
                shift
            );
            ++failures;
        }
    }

    if (failures != 0) {
        return 1;
    }
    std::printf("OK: %d randomized DynamicBitset shifts\n", num_trials);
    return 0;
}
