"""transform must receive the TRAIN feature columns, in the same order (1.4.3)."""

from __future__ import annotations

import os
import pickle
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_support import (  # noqa: E402
    ALL_TWELVE, Base, make, refined_without_mpi, require_arial, samples, synthetic_frame,
)
from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.fotomics import Fotomics  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

FRAME = synthetic_frame(10, 6, 131)
NAMED_STATES = (TINTO, IGTD, REFINED, DeepInsight, Fotomics)  # the old state already holds names


def wrong_columns():
    reordered = [FRAME.columns[1], FRAME.columns[0]] + list(FRAME.columns[2:])
    return {
        "missing": FRAME.iloc[:, :-1],
        "extra": FRAME.assign(extra=0.5),
        "renamed": FRAME.rename(columns={"f0": "z0"}),
        "reordered": FRAME[reordered],
    }


class CountingScaler:
    """Transformer that passes the values through and counts its ``transform`` calls."""

    calls = 0

    def fit_transform(self, x, y=None):
        return np.asarray(x, dtype=float)

    def transform(self, x):
        self.calls += 1
        return np.asarray(x, dtype=float)


class ColumnTests(Base):
    def fitted(self, cls, **kwargs):
        require_arial(self, cls)
        with refined_without_mpi():
            model = make(cls, **kwargs)
            model.fit(FRAME)
        return model

    def assert_rejected(self, model):
        for label, frame in wrong_columns().items():
            with self.subTest(columns=label):
                out = self.folder(label)
                with self.assertRaises(ValueError):
                    model.transform(frame, str(out))
                self.assertFalse(os.path.lexists(out))

    def test_default_transformer(self):
        for cls in ALL_TWELVE:
            for fmt in ("png", "both"):
                with self.subTest(cls=cls.__name__, format=fmt):
                    self.assert_rejected(self.fitted(cls, format=fmt))

    def test_without_transformer(self):
        for cls in ALL_TWELVE:
            if cls is Clusters:  # it has no transformer argument
                continue
            with self.subTest(cls=cls.__name__):
                self.assert_rejected(self.fitted(cls, transformer=None, format="npy"))

    def test_message_names_the_difference(self):
        model = self.fitted(BarGraph)
        frames = wrong_columns()
        for label, words in (("missing", "missing 'f5'"), ("extra", "unexpected 'extra'"),
                             ("reordered", "different order")):
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, words) as caught:
                    model.transform(frames[label], str(self.folder()))
                self.assertIn("TRAIN feature columns", str(caught.exception))

    def test_correlated_bie_without_transformer_still_accepts_any_order(self):
        labelled = synthetic_frame(10, 6, 132, target=True)
        model = make(BIE, problem="classification", transformer=None, format="npy")
        model.fit(labelled)
        shuffled = labelled[["f3", "f0", "f5", "f1", "f4", "f2", "label"]]
        a, b = self.export(model, labelled), self.export(model, shuffled)
        self.assertEqual(samples(a), samples(b))
        with self.assertRaises(ValueError):
            model.transform(labelled.rename(columns={"f0": "z0"}), str(self.folder()))

    def test_states_without_saved_names(self):
        other = FRAME.rename(columns=lambda name: "g" + name[1:])
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                model = self.fitted(cls, format="npy")
                reference = self.export(model, FRAME)
                path = self.root / f"{cls.__name__}.pkl"
                model.saveHyperparameters(str(path))
                state = pickle.loads(path.read_bytes())
                state.pop("_fit_feature_labels", None)
                path.write_bytes(pickle.dumps(state))
                with refined_without_mpi():
                    receiver = make(cls, format="npy")
                    receiver.fit(other)  # its own names must not survive the load
                receiver.loadHyperparameters(str(path))
                self.assertEqual(samples(self.export(receiver, FRAME)), samples(reference))
                if cls in NAMED_STATES:
                    with self.assertRaises(ValueError):
                        receiver.transform(wrong_columns()["reordered"], str(self.folder()))

    def test_feature_wrap_rejects_columns_before_the_transformer(self):
        for fmt in ("png", "both"):
            model = make(FeatureWrap, transformer=CountingScaler(), format=fmt)
            model.fit(FRAME)
            path = self.root / f"wrap-{fmt}.pkl"
            model.saveHyperparameters(str(path))
            loaded = make(FeatureWrap, format=fmt)
            loaded.loadHyperparameters(str(path))
            for state, encoder in (("fitted", model), ("loaded", loaded)):
                for columns in ("renamed", "reordered"):
                    with self.subTest(format=fmt, state=state, columns=columns):
                        calls = encoder.transformer.calls
                        out = self.folder()
                        with self.assertRaisesRegex(ValueError, "TRAIN feature columns"):
                            encoder.transform(wrong_columns()[columns], str(out))
                        self.assertEqual(encoder.transformer.calls, calls)
                        self.assertFalse(os.path.lexists(out))
                calls = encoder.transformer.calls
                encoder.transform(FRAME, str(self.folder()))
                self.assertEqual(encoder.transformer.calls, calls + 1)  # the counter does count

    def test_subclass_without_the_attribute(self):
        model = self.fitted(BarGraph)
        del model._fit_feature_labels
        model.transform(FRAME, str(self.folder()))


if __name__ == "__main__":
    unittest.main()
