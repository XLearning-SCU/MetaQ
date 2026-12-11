"""Regression tests for RNA feature selection across input backends."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import anndata as ad
import numpy as np
import zarr

from data_utils import load_data
from streaming_data import RNA_FEATURE_POLICY


class RNAFeatureSelectionTest(unittest.TestCase):
    def setUp(self):
        workdir = TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.path = Path(workdir.name)
        self.rng = np.random.default_rng(2026)

    def _load(self, n_vars, fmt):
        counts = self.rng.poisson(
            self.rng.uniform(0.5, 5, size=(1, n_vars)), size=(24, n_vars)
        ).astype(np.float32)
        adata = ad.AnnData(counts)
        path = self.path / f"rna-{n_vars}.{fmt}"
        cache = self.path / f"cache-{n_vars}-{fmt}"
        if fmt == "h5ad":
            adata.write_h5ad(path)
        else:
            adata.write_zarr(path)
        args = SimpleNamespace(
            data_path=[str(path)], data_type=["RNA"], metacell_num=3,
            batch_size=8, num_workers=0, chunk_size=8, cache_path=str(cache),
            random_seed=1, save_name="rna-test",
        )
        return args, load_data(args)

    def test_small_and_wide_rna_inputs(self):
        for fmt in ("h5ad", "zarr"):
            for n_vars, expected in ((500, 500), (5000, 5000), (6000, 3000)):
                with self.subTest(format=fmt, n_vars=n_vars):
                    _, (_, train, _, dims) = self._load(n_vars, fmt)
                    self.assertEqual(dims, [expected])
                    batch = (
                        next(iter(train))
                        if fmt == "h5ad"
                        else next(train.dataset.iter_batches(shuffle=False, epoch=0))
                    )
                    self.assertEqual(batch["x"][0].shape[1], expected)
                    self.assertTrue(np.isfinite(batch["x"][0].numpy()).all())

    def test_old_rna_cache_is_rebuilt(self):
        args, (_, train, _, _) = self._load(500, "zarr")
        cache = train.dataset.cache_paths[0]
        group = zarr.open_group(cache, mode="a")
        del group.attrs["rna_feature_policy"]
        group.attrs["complete"] = True
        group.create_dataset("old_policy_sentinel", data=np.array([1]))
        _, _, _, dims = load_data(args)
        group = zarr.open_group(cache, mode="r")
        self.assertEqual(dims, [500])
        self.assertEqual(group.attrs["rna_feature_policy"], RNA_FEATURE_POLICY)
        self.assertNotIn("old_policy_sentinel", group)


if __name__ == "__main__":
    unittest.main()
