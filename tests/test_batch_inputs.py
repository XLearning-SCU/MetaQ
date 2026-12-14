import os

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse

from metaq_progress import progress_bar
from streaming_data import validate_raw_counts

ROOT = Path(__file__).resolve().parents[1]


class BatchCompatibilityTest(unittest.TestCase):
    def test_progress_disabled(self):
        cases = [("win32", True, False), ("darwin", True, True), ("linux", False, False)]
        for platform, is_tty, disabled in cases:
            with self.subTest(platform=platform, is_tty=is_tty, disabled=disabled):
                with patch("metaq_progress.sys.platform", platform), patch(
                    "metaq_progress.sys.stdout.isatty", return_value=is_tty
                ), patch.dict(sys.modules, {"alive_progress": None}):
                    with progress_bar(3, disabled=disabled) as advance:
                        for _ in range(3):
                            self.assertIsNone(advance())

    def test_progress_enabled_on_interactive_non_windows(self):
        with patch("metaq_progress.sys.platform", "linux"), patch(
            "metaq_progress.sys.stdout.isatty", return_value=True
        ), patch("alive_progress.alive_bar") as bar:
            self.assertIs(progress_bar(7), bar.return_value)
            bar.assert_called_once_with(7, enrich_print=False)

    def test_dense_and_sparse_validation(self):
        for make in (np.array, sparse.csr_matrix, sparse.csc_matrix):
            self.assertFalse(validate_raw_counts(make([[0.0, 1.0]]), "sample", "RNA"))
            self.assertFalse(validate_raw_counts(make([[0.0, 1.0 + 1e-8]]), "sample", "RNA"))
            self.assertTrue(validate_raw_counts(make([[0.0, 1.25]]), "sample", "RNA"))
            for value in (-1, np.nan, np.inf):
                with self.subTest(make=make, value=value):
                    with self.assertRaisesRegex(ValueError, r"sample.*RNA.*raw counts"):
                        validate_raw_counts(make([[0.0], [value]]), "sample", "RNA")

    def run_metaq(self, work, filename, name, *flags):
        return subprocess.run(
            [sys.executable, str(ROOT / "MetaQ.py"), "--data_path", filename,
             "--data_type", "RNA", "--save_name", name, "--metacell_num", "4",
             "--device", "cpu", "--train_epoch", "2", "--batch_size", "32",
             "--skip_pairwise_metrics", "--skip_visualization", *flags],
            cwd=work, capture_output=True, encoding="ascii", errors="strict",
            env={**os.environ, "PYTHONIOENCODING": "ascii",
                 "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1",
                 "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"},
            timeout=120,
        )

    def test_cli_uses_valid_472_gene_panel_and_rejects_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            rng = np.random.default_rng(12)
            x = rng.poisson(1.0, (64, 472)).astype(np.float32)
            ad.AnnData(x).write_h5ad(work / "valid.h5ad")
            for run_name, flags in (("automatic", ()), ("explicit", ("--no_progress",))):
                result = self.run_metaq(work, "valid.h5ad", run_name, *flags)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Training Done", result.stdout)
                self.assertNotIn(".X contains non-integer values", result.stderr)
                self.assertTrue((work / "save" / f"{run_name}_4metacell_ids.h5ad").is_file())
            ad.AnnData(sparse.csr_matrix(x)).write_zarr(work / "valid.zarr")
            result = self.run_metaq(work, "valid.zarr", "validzarr", "--chunk_size", "16")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((work / "save" / "validzarr_4metacell_ids.h5ad").is_file())

            x[-1, -1] += 0.25
            fraction = ad.AnnData(sparse.csr_matrix(x))
            fraction.write_h5ad(work / "fraction.h5ad")
            fraction.write_zarr(work / "fraction.zarr")
            for filename, run_name in (("fraction.h5ad", "frac-h5ad"),
                                       ("fraction.zarr", "frac-zarr"),
                                       ("fraction.zarr", "frac-zarr")):
                result = self.run_metaq(work, filename, run_name, "--chunk_size", "16")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(result.stderr.count(".X contains non-integer values"), 1)
                self.assertIn("Training Done", result.stdout)

            x[-1, -1] = -1
            bad = ad.AnnData(sparse.csr_matrix(x))
            bad.write_h5ad(work / "bad.h5ad")
            bad.write_zarr(work / "bad.zarr")
            for filename in ("bad.h5ad", "bad.zarr"):
                result = self.run_metaq(work, filename, "invalid", "--chunk_size", "16")
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Training Start", result.stdout)
                self.assertIn(f"{filename} (RNA): .X contains negative", result.stderr)


if __name__ == "__main__":
    unittest.main()
