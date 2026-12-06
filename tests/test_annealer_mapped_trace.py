import tempfile
import unittest
from pathlib import Path
import numpy as np
from qubo_solvers.annealer import anneal, build_info


class MappedTraceTests(unittest.TestCase):
    def test_disk_trace_matches_clean_and_ram(self):
        rng = np.random.default_rng(52)
        q = rng.normal(size=(17, 17))
        q = (q + q.T) / 2
        h = rng.normal(size=17)
        options = dict(num_runs=7, num_sweeps=19, master_seed=24,
                       threads=2 if "OpenMP=" in build_info() else 1)
        clean = anneal(q, h, **options)
        ram = anneal(q, h, record=True, **options)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'energies.npy'
            disk = anneal(q, h, trace_path=path, **options)
            self.assertIsInstance(disk.energies, np.memmap)
            self.assertTrue(np.shares_memory(disk.final_energies, disk.energies))
            np.testing.assert_array_equal(disk.energies, ram.energies)
            np.testing.assert_array_equal(disk.states, clean.states)
            np.testing.assert_array_equal(disk.final_energies, clean.final_energies)
            np.testing.assert_array_equal(np.load(path, mmap_mode='r'), ram.energies)
            with self.assertRaises(AssertionError):
                anneal(q, h, trace_path=path, **options)
        self.assertIsNone(clean.energies)
        default = anneal(q, h, num_runs=2, num_sweeps=3)
        self.assertEqual(default.states.shape, (2, 17))
        self.assertEqual(default.states.dtype, np.uint8)
        self.assertTrue(np.isin(default.states, [0, 1]).all())
        self.assertIsNone(default.energies)


if __name__ == '__main__':
    unittest.main()
