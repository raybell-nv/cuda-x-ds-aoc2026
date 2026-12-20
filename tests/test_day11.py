"""Day 11 checks. Set DAY11_TEST_GPU=1 to exercise the GPU kernels."""

import os
import random
import unittest

import numpy as np

import day11

TARGET = 2026


def reference(text):
    """Execute literally, then enumerate both possible predecessors per step."""
    instructions = []
    for line in text.strip().splitlines():
        expr, _, test = line.partition(" if acc ")
        lhs, op, rhs = expr.removeprefix("acc = ").split()
        offset = int(rhs if op == "+" else lhs)
        instructions.append((op, offset, test))

    def applies(x, test):
        if not test:
            return True
        threshold = int(test[2:])
        return x < threshold if test[0] == "<" else x > threshold

    value = TARGET
    for op, offset, test in instructions:
        if applies(value, test):
            value = value + offset if op == "+" else offset - value

    starts = {TARGET}
    for op, offset, test in reversed(instructions):
        previous = set()
        for y in starts:
            if not applies(y, test):
                previous.add(y)
            x = y - offset if op == "+" else offset - y
            if applies(x, test):
                previous.add(x)
        starts = previous
    return value, starts


def folds(n):
    # Each reverse step adds an adjacent block of equal length below the last.
    return "\n".join(
        f"acc = acc + {1 << i} if acc < {TARGET + 1 - (1 << i)}"
        for i in reversed(range(n))
    )


class TestAccumulator(unittest.TestCase):
    def test_public_example(self):
        p = day11.parse(day11.EXAMPLE.strip().replace("\n", "\r\n") + "\r\n")
        self.assertEqual(day11.solve(p, 1), 3545)
        self.assertEqual(day11.solve(p, 2), 40)
        _, starts = reference(day11.EXAMPLE)
        self.assertEqual((len(starts), min(starts), max(starts)), (40, 412, 507))

    def test_signed_cuts(self):
        p = day11.parse("acc = acc + -5 if acc < -7\nacc = -3 - acc if acc > -4")
        self.assertEqual(p.dtype, np.int64)
        self.assertTrue(p.flags.c_contiguous)
        np.testing.assert_array_equal(p, [(1, -5, -1, -7), (-1, -3, 1, -3)])

    def test_invalid_programs(self):
        for text in (
            "",
            "acc = acc - 1",
            "acc = acc + 3 if acc <= 4",
            "acc = 7 - acc if acc >",
            "acc = acc + 2 trailing",
            f"acc = acc + {2**63}",
            f"acc = 0 - acc if acc > {2**63 - 1}",
        ):
            with (
                self.subTest(text=text),
                self.assertRaises((ValueError, OverflowError)),
            ):
                day11.parse(text)

    def test_threshold_equality_and_negative_starts(self):
        for text, result, count in (
            ("acc = acc + 1 if acc < 2026", 2026, 2),
            ("acc = acc + -1 if acc > 2026", 2026, 2),
            ("acc = 4052 - acc if acc < 2026", 2026, 1),
            ("acc = acc + -1 if acc < 2027", 2025, 0),
            ("acc = acc + 9007199254740993 if acc < 0", 2026, 2),
            ("acc = -9007199254740993 - acc if acc < 2026", 2026, 2),
            ("acc = -9007199254740993 - acc", -(2**53 + 1) - TARGET, 1),
        ):
            with self.subTest(text=text):
                p = day11.parse(text)
                self.assertEqual(day11.solve(p, 1), result)
                self.assertEqual(day11.solve(p, 2), count)

    def test_large_count(self):
        p = day11.parse(folds(45))
        self.assertEqual(day11.solve(p, 1), TARGET)
        self.assertEqual(day11.solve(p, 2), 2**45)

    def test_random_programs(self):
        rng = random.Random(2026)
        for _ in range(120):
            lines = []
            for _ in range(rng.randint(1, 15)):
                # Center reflections and guards near the target to exercise ties.
                x = rng.randint(-8, 8)
                expr = rng.choice((f"acc + {x}", f"{2 * TARGET + x} - acc"))
                test = rng.choice(("", " if acc < ", " if acc > "))
                if test:
                    test += str(TARGET + rng.randint(-8, 8))
                lines.append("acc = " + expr + test)
            text = "\n".join(lines)
            with self.subTest(program=text):
                value, starts = reference(text)
                p = day11.parse(text)
                self.assertEqual(day11.solve(p, 1), value)
                self.assertEqual(day11.solve(p, 2), len(starts))

    def test_batch(self):
        batch = day11.synthetic(33, 2026)
        self.assertEqual(batch.shape, (33, 64, 4))
        np.testing.assert_array_equal(batch, day11.synthetic(33, 2026))
        for part in (1, 2):
            expected = [day11.solve(p, part) for p in batch]
            for parallel in (False, True):
                actual = day11.cpu(batch, part, parallel=parallel)
                np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(os.getenv("DAY11_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        first = day11.synthetic(33, 2026)
        second = day11.synthetic(33, 2027)
        gpu = day11.Gpu(first)
        for batch in (first, second, first):
            for part in (1, 2):
                expected = day11.cpu(batch, part)
                np.testing.assert_array_equal(gpu.solve(batch, part), expected)
                np.testing.assert_array_equal(gpu.solve(None, part), expected)
                columns = gpu.solve(batch, part, columns="cupy")
                np.testing.assert_array_equal(columns, expected)

    @unittest.skipUnless(os.getenv("DAY11_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_columns_mixed_conditions(self):
        # Programs disagree on which instructions are conditional.
        rng = random.Random(7)
        programs = []
        for _ in range(40):
            lines = []
            for _ in range(12):
                x = rng.randint(-8, 8)
                expr = rng.choice((f"acc + {x}", f"{2 * TARGET + x} - acc"))
                test = rng.choice(("", " if acc < ", " if acc > "))
                if test:
                    test += str(TARGET + rng.randint(-8, 8))
                lines.append("acc = " + expr + test)
            programs.append(day11.parse("\n".join(lines)))
        batch = np.stack(programs)
        gpu = day11.Gpu(batch)
        expected = day11.cpu(batch, 2)
        np.testing.assert_array_equal(gpu.solve(batch, 2, columns="cupy"), expected)
        np.testing.assert_array_equal(gpu.solve(None, 2, columns="cupy"), expected)

    @unittest.skipUnless(os.getenv("DAY11_TEST_GPU") == "1", "requires CUDA")
    def test_large_signed_gpu_values(self):
        # The largest offset starts in lane 31 of the warp reduction.
        text = "acc = acc + 0\n" * 31 + f"acc = {2**60 + 1} - acc if acc < 3000"
        batch = day11.parse(text)[None, :, :]
        gpu = day11.Gpu(batch)
        for part in (1, 2):
            expected = day11.reference(batch[0], part)
            self.assertEqual(gpu.solve(batch, part)[0], expected)
            self.assertEqual(gpu.solve(batch, part, columns="cupy")[0], expected)
        for backend in ("cupy", "cudf"):
            self.assertEqual(
                gpu.solve(batch, 1, columns=backend)[0], 2**60 + 1 - TARGET
            )


if __name__ == "__main__":
    unittest.main()
