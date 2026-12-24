"""FW-FIT-01: FeatureWrap learns its column state from TRAIN only."""

from __future__ import annotations

import pickle
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, base_dir, run_in_tree, synthetic_frame, tree_bytes  # noqa: E402

from TINTOlib.featureWrap import FeatureWrap  # noqa: E402

PARITY_CODE = """
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from TINTOlib.featureWrap import FeatureWrap
from e1_support import synthetic_frame

out = Path(sys.argv[2])
frame = synthetic_frame(17, 6, 23)
frame["f2"] = 0.5  # constant column
frames = {
    "float64": frame,
    "float32": frame.astype(np.float32),
    "int": (frame * 1000).astype(np.int64),
}
for dtype, data in frames.items():
    for label, transformer in (("minmax", MinMaxScaler()), ("none", None)):
        FeatureWrap(problem="unsupervised", transformer=transformer, size=(3, 5), bins=7, zoom=2,
                    format="both").fit_transform(data, str(out / f"{dtype}-{label}"))
"""

LEGACY_CODE = """
from TINTOlib.featureWrap import FeatureWrap
from e1_support import synthetic_frame

model = FeatureWrap(problem="unsupervised", size=(4, 4), bins=4)
model.fit(synthetic_frame(8, 4, 29))
model.saveHyperparameters(sys.argv[2])
"""


class Letters:
    """User transformer producing one text column (the only route to categories)."""

    def fit_transform(self, x):
        return self.transform(x)

    def transform(self, x):
        out = x.astype(float)
        out[x.columns[0]] = ["low" if v < 0.5 else "mid" if v < 2 else "new" for v in x.iloc[:, 0]]
        return out


class FeatureWrapTrainStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="e1-fw-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.serial = 0
        self.train = synthetic_frame(20, 5, 31)
        self.test = synthetic_frame(6, 5, 32)

    def folder(self):
        self.serial += 1
        return self.root / f"out{self.serial:03d}"

    def model(self, **kwargs):
        kwargs.setdefault("format", "npy")
        kwargs.setdefault("size", (4, 4))
        kwargs.setdefault("bins", 6)
        return FeatureWrap(problem="unsupervised", **kwargs)

    def images(self, model, frame):
        out = self.folder()
        model.transform(frame, str(out))
        routes = pd.read_csv(out / "unsupervised.csv")["images"]
        return [np.load(out / route) for route in routes]

    def fitted(self, **kwargs):
        model = self.model(**kwargs)
        model.fit(self.train)
        return model

    def assert_images_equal(self, first, second):
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_sample_alone_in_batch_and_permuted(self):
        for transformer_kwargs in ({}, {"transformer": None}):
            with self.subTest(**{k: str(v) for k, v in transformer_kwargs.items()}):
                model = self.fitted(**transformer_kwargs)
                batch = self.images(model, self.test)
                alone = [self.images(model, self.test.iloc[[i]])[0] for i in range(len(self.test))]
                self.assert_images_equal(batch, alone)
                order = [3, 0, 5, 1, 4, 2]
                self.assert_images_equal(self.images(model, self.test.iloc[order]), [batch[i] for i in order])

    def test_extremes_do_not_change_other_samples_and_clamp_to_train_range(self):
        model = self.fitted(transformer=None)
        extremes = pd.DataFrame([[-50.0] * 5, [50.0] * 5], columns=self.train.columns)
        with_extremes = self.images(model, pd.concat([self.test, extremes], ignore_index=True))
        self.assert_images_equal(with_extremes[:6], self.images(model, self.test))
        limits = pd.DataFrame([self.train.min(), self.train.max()]).reset_index(drop=True)
        self.assert_images_equal(with_extremes[6:], self.images(model, limits))

    def test_fit_then_transform_equals_fit_transform(self):
        out = self.folder()
        self.model().fit_transform(self.train, str(out))
        other = self.folder()
        self.fitted().transform(self.train, str(other))
        self.assertEqual(tree_bytes(out), tree_bytes(other))

    def test_fit_transform_is_byte_identical_to_base(self):
        found = {}
        for label, tree in (("base", base_dir()), ("candidate", CANDIDATE_DIR)):
            out = self.root / label
            out.mkdir()
            run_in_tree(tree, PARITY_CODE, [out], out)
            found[label] = tree_bytes(out)
        self.assertEqual(found["base"], found["candidate"])

    def test_png_npy_and_both_agree(self):
        outputs = {}
        for fmt in ("png", "npy", "both"):
            outputs[fmt] = self.folder()
            self.fitted(format=fmt).transform(self.test, str(outputs[fmt]))
        self.assertEqual(
            tree_bytes(outputs["png"] / "images"), tree_bytes(outputs["both"] / "png" / "images")
        )
        self.assertEqual(
            tree_bytes(outputs["npy"] / "images"), tree_bytes(outputs["both"] / "npy" / "images")
        )

    def test_save_and_load_into_fresh_and_prefitted_receivers(self):
        donor = self.fitted()
        expected = self.images(donor, self.test)
        path = str(self.root / "fw.pkl")
        donor.saveHyperparameters(path)
        prefitted = self.model()
        prefitted.fit(self.train * 10 + 3)
        for receiver in (self.model(), prefitted):
            receiver.loadHyperparameters(path)
            self.assert_images_equal(self.images(receiver, self.test), expected)

    def test_state_saved_by_base_requires_refit_and_is_never_refitted_silently(self):
        path = self.root / "legacy.pkl"
        run_in_tree(base_dir(), LEGACY_CODE, [path], self.root)
        # The base tree already stores the column limits; a 1.4.2 state has none.
        state = pickle.loads(path.read_bytes())
        state.pop("_fw_fit_state", None)
        path.write_bytes(pickle.dumps(state))
        prefitted = FeatureWrap(problem="unsupervised", size=(4, 4), bins=4)
        prefitted.fit(synthetic_frame(8, 4, 33))
        for receiver in (FeatureWrap(problem="unsupervised"), prefitted):
            receiver.loadHyperparameters(str(path))
            out = self.folder()
            with self.assertRaisesRegex(RuntimeError, "Refit it on the TRAIN data"):
                receiver.transform(synthetic_frame(3, 4, 34), str(out))
            self.assertFalse(out.exists())
        receiver.fit(synthetic_frame(8, 4, 29))
        receiver.transform(synthetic_frame(3, 4, 34), str(self.folder()))

    def test_refit_replaces_the_state(self):
        model = self.fitted()
        shifted = self.train * 4 + 1
        model.fit(shifted)
        fresh = self.model()
        fresh.fit(shifted)
        self.assert_images_equal(self.images(model, shifted), self.images(fresh, shifted))

    def test_capacity_is_checked_by_fit(self):
        model = self.model(size=(1, 3), bins=5)  # 25 bits, 24 available
        with self.assertRaisesRegex(ValueError, "too small"):
            model.fit(self.train)
        self.assertFalse(model._fitted)
        self.assertIsNone(model._fw_fit_state)
        self.model(size=(1, 4), bins=6).fit(self.train)  # 30 bits, 32 available

    def test_column_constant_in_train_is_defined(self):
        train = self.train.copy()
        train["f1"] = 0.25
        model = self.model(transformer=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train)
        probe = self.test.copy()
        reference = probe.copy()
        reference["f1"] = 0.25
        for value in (-9.0, 0.25, 9.0):
            probe["f1"] = value
            self.assert_images_equal(self.images(model, probe), self.images(model, reference))

    def test_columns_must_match_train(self):
        model = self.fitted(transformer=None)
        for label, frame in (
            ("order", self.test[self.test.columns[::-1]]),
            ("count", self.test.iloc[:, :4]),
        ):
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "TRAIN feature columns"):
                    model.transform(frame, str(self.folder()))

    def test_categories_are_fixed_by_train(self):
        train = self.train.copy()
        train["f0"] = np.where(np.arange(len(train)) % 2, 0.1, 1.0)
        model = self.model(transformer=Letters(), size=(8, 8))
        model.fit(train)
        low, mid = train.iloc[[1]], train.iloc[[0]]
        both = self.images(model, pd.concat([low, mid]))
        self.assert_images_equal(both[:1], self.images(model, low))
        self.assert_images_equal(both[1:], self.images(model, mid))
        unknown = low.copy()
        unknown["f0"] = 9.0
        with self.assertRaisesRegex(ValueError, "not present in TRAIN"):
            model.transform(unknown, str(self.folder()))

    def test_public_snapshot_exposes_no_state(self):
        snapshot = self.fitted().fitted_state_
        self.assertEqual(len(snapshot), 9)
        self.assertIsNone(snapshot["feature_names"])
        self.assertEqual(snapshot["layout_unavailable_reason"], "bit_packed_layout_not_exposed")


if __name__ == "__main__":
    unittest.main()
