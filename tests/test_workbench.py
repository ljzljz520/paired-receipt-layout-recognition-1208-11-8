"""End-to-end checks for the pairing workbench.

Run with:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import model, samples, training, validation  # noqa: E402


class SampleTests(unittest.TestCase):
    def test_pair_count_and_shape(self):
        pairs = samples.validation_pairs()
        self.assertEqual(len(pairs), 36)
        seen = set()
        for pair in pairs:
            for ticket in (pair.left, pair.right):
                self.assertEqual(len(ticket.items), samples.ITEMS_PER_TICKET)
                self.assertEqual(ticket.subtotal, sum(ticket.items))
                self.assertEqual(len(ticket.digits), samples.AMOUNT_ROWS)
                self.assertTrue(all(len(d) == samples.DIGITS_PER_AMOUNT for d in ticket.digits))
                self.assertNotIn(ticket.uid, seen)
                seen.add(ticket.uid)

    def test_validation_and_training_are_disjoint(self):
        val = {t.uid for p in samples.validation_pairs() for t in (p.left, p.right)}
        train = {t.uid for p in samples.training_pairs() for t in (p.left, p.right)}
        self.assertFalse(val & train)

    def test_compose_geometry(self):
        pair = samples.validation_pairs()[0]
        comp = samples.compose(samples.render_ticket(pair.left),
                               samples.render_ticket(pair.right))
        self.assertEqual(len(comp), samples.COMP_H)
        self.assertEqual(len(comp[0]), samples.COMP_W)


class OcrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = model.DigitModel(training.run_training(plan="central").weights)

    def test_read_both_halves(self):
        pair = samples.validation_pairs()[0]
        comp = samples.compose(samples.render_ticket(pair.left),
                               samples.render_ticket(pair.right))
        for side, ticket in ((0, pair.left), (1, pair.right)):
            read = self.model.read_region(validation.half(comp, side), side)
            self.assertEqual(read.digits, ticket.digits)

    def test_reads_swapped_layout(self):
        pair = samples.validation_pairs()[2]
        comp = samples.compose(samples.render_ticket(pair.right),
                               samples.render_ticket(pair.left))
        for side, ticket in ((0, pair.right), (1, pair.left)):
            read = self.model.read_region(validation.half(comp, side), side)
            self.assertEqual(read.digits, ticket.digits)

    def test_pattern_dims(self):
        for digit, rows in samples.DIGIT_FONT.items():
            self.assertEqual(len(rows), 7, digit)
            self.assertTrue(all(len(r) == 5 for r in rows), digit)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.central = training.run_training(plan="central")
        cls.parallel = training.run_training(plan="parallel")

    def test_three_rounds(self):
        self.assertEqual(len(self.central.rounds), 3)
        self.assertEqual(len(self.parallel.rounds), 3)

    def test_converges(self):
        self.assertGreaterEqual(self.central.rounds[-1].accuracy, 0.99)
        self.assertGreaterEqual(self.parallel.rounds[-1].accuracy, 0.99)

    def test_plans_agree(self):
        diff = max(
            abs(self.central.weights[k][j] - self.parallel.weights[k][j])
            for k in range(model.NUM_CLASSES)
            for j in range(model.FEATURE_DIM)
        )
        self.assertLess(diff, 1e-9)

    def test_same_initial_weights(self):
        fresh = model.init_weights()
        self.assertEqual(fresh, model.init_weights())
        self.assertEqual(fresh[0][0], model.init_weights()[0][0])


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.central = training.run_training(plan="central")
        cls.parallel = training.run_training(plan="parallel")

    def test_swap_tolerance(self):
        check = validation.run_swap_check(self.central.weights, self.parallel.weights)
        self.assertEqual(check.regions, 144)
        self.assertTrue(check.passed, check.max_delta)
        self.assertLessEqual(check.max_delta, validation.TOLERANCE)

    def test_throughput(self):
        bench = validation.benchmark_throughput(self.parallel.weights, seconds=1.0)
        self.assertTrue(bench["passed"], bench)
        self.assertGreaterEqual(bench["regions_per_second"], validation.MIN_REGIONS_PER_SEC)


if __name__ == "__main__":
    unittest.main()
