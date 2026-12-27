"""``analyze_morphology`` and the report it returns."""

from __future__ import annotations

import functools
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from TINTOlib import __version__
from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.utils import constants
from TINTOlib.utils.image_io import _int, _real

from . import _document, _figures, _measures, _pixels, _text
from ._batch import run_batch
from ._contract import MAPPING_METHODS, Contract
from ._export import to_dict as _to_dict
from ._numeric import (
    RowStatistics, describe_export, native_polarity, run_export_probe, variogram_fits, variogram_rows,
)
from ._plot import plot as _plot
from ._practices import good_practices as _good_practices
from ._probe import run_probe, run_rows
from ._supports import build_masks, domain_table, published

_STATES = (
    "constant_in_train", "represented", "confirmed_lost", "not_evaluable",
    "no_observed_influence",
)
_TIME_SKIP = "estimated_time_above_max_seconds"
_TOO_MANY_SKIP = "too_many_features_to_probe"
_SPATIAL_COLUMNS = (
    "domain", "channel", "nodes", "edges", "moran_mean", "moran_std", "geary_mean", "geary_std",
    "images", "undefined_images", "quality", "reason",
)
_VALUE_COLUMNS = (
    "domain", "channel", "min", "max", "limit_low", "limit_high", "below_low", "at_low",
    "at_high", "above_high", "quality", "reason",
)
_VARIOGRAM_COLUMNS = ("channel", "lag", "pairs", "gamma", "gamma_normalized")
_PLACED = MAPPING_METHODS + ("Clusters",)  # one pixel per feature or group: semivariogram

# The summary that fit prints (``_analyze(..., brief=True)``).
_BRIEF_ROWS, _BRIEF_SEED = 200, 0
_BRIEF_STAGE_SECONDS = 10  # max_seconds: the estimate of each stage
_BRIEF_TOTAL_SECONDS = 30  # of real time: after them no stage starts
_BRIEF_BYTES = 1024 ** 3  # features of TRAIN above it are not copied nor analyzed
_clock = time.perf_counter


class MorphologyReport:
    """What a fitted encoder does with each feature and each pixel of its synthetic images.

    It is built by :func:`analyze_morphology`. :meth:`save` writes it as HTML, Markdown or
    PDF; :meth:`to_text`, :meth:`pixel_map`, :meth:`plot` and the other methods use only what
    it keeps. It keeps no TRAIN rows, no synthetic images and no probe records. It does keep
    averages over the rows and the smallest and largest native values, which can be values of
    the data when the encoder has no ``transformer``.

    A transformer treats each column on its own if it is None or exactly one of
    ``MinMaxScaler``, ``StandardScaler``, ``MaxAbsScaler`` and ``RobustScaler`` of scikit-learn
    or ``LogScaler`` of TINTOlib (not a subclass). With any other, a feature can also reach the
    synthetic image through other columns: in the five mapping methods, a quality that would be
    ``exact`` is ``lower_bound``, and a feature that the fitted state gives as overwritten or
    as a single interval, without observed influence, is ``no_observed_influence`` instead of
    ``confirmed_lost``.

    Attributes:
    - contract (dict): method, variant, parameters, grid and channels, read from the encoder.
    - features (DataFrame): one row per feature, in the order of ``fit``, with its state. The
      columns ``exported_footprint_size`` (pixels of the PNG that the feature changes) and
      ``coupling_ratio`` (that size over ``footprint_size``) are NA when not evaluated.
    - assignment (dict): pixels shared by features, from the coordinates and from the probe.
    - supports (dict): ``masks``, ``multiplicity`` and ``summary`` of the grid.
    - probe (dict): how the probe of the features went.
    - rows (dict): how the drawing of the TRAIN rows went.
    - spatial (DataFrame): Moran's I and Geary's C of the TRAIN rows, per domain (G, J, S) and
      channel. A higher value does not mean that a model learns better.
    - numeric (dict): ``native`` (dtype, channels, polarity), ``export`` (what the PNG does,
      from the configuration), ``values`` (DataFrame: range of the native values of the rows
      per domain G and J, and the proportions against the limits of the export) and
      ``coupling`` (the probe repeated on the exported PNG files). In ``values``, ``below_low``
      and ``above_high`` are strictly outside the limits, so the PNG clips them; ``at_low``
      and ``at_high`` are exactly at a limit, which does not show that they were clipped.
    - batch (dict): whether the native synthetic image of a row changed with the rows drawn with it.
      ``result`` is what was observed on a few rows; ``contract_dependent`` is what the
      configuration says, and it prevails.
    - average (dict): ``mean`` and ``std`` (``ddof=0``) of each pixel over the TRAIN rows, on
      the grid without ``zoom``, with ``images``, ``quality`` and ``reason``.
    - similarity (dict): in the five mapping methods, the distance between the pixels of two
      features against their difference in the data: ``table`` (pairs grouped by distance),
      ``pairs`` (every pair, up to 64 features), ``spearman``, ``distance`` (in the data),
      ``own_distance`` (whether the method uses it), ``rows`` and ``reason``.
    - variogram (dict): in the mapping methods and CLUSTERS, the semivariogram on J for lags
      1 to 6: ``table``, ``images``, ``quality`` and ``reason``.
    """

    def __init__(self, contract, features, assignment, supports, probe, rows, spatial, numeric,
                 batch):
        self.contract = contract
        self.features = features
        self.assignment = assignment
        self.supports = supports
        self.probe = probe
        self.rows = rows
        self.spatial = spatial
        self.numeric = numeric
        self.batch = batch
        self.average = self.similarity = self.variogram = None  # set by analyze_morphology
        self._method = None  # one of the twelve methods, set by analyze_morphology
        self._layout = None  # what each pixel holds, set by analyze_morphology

    def plot(self, *, channel=None, images=None):
        """Draw the report with Matplotlib. ``plt.show()`` is not called.

        Panels: ``domains`` (each pixel in one class: changed by a feature and varying in the
        rows, changed by a feature and constant in them, background, or undetermined),
        ``multiplicity`` (features that change each pixel) and ``states`` (features in each
        state). What was not evaluated says so, with its reason.

        Parameters:
        - channel: name or position of the measured channel to show; None, the first one.
        - images: up to 8 native synthetic images to show next to the report, on one gray
          scale, as returned by ``encoder.transform_to_arrays``. The report keeps none, so
          choose the rows: ``images=encoder.transform_to_arrays(X_train.iloc[100:104])``.

        Returns:
        - dict name -> Axes (``images``, a list of Axes). With ``images``, the panels and the
          synthetic images are in two subfigures; the figure to save is
          ``axes["domains"].figure.figure``.
        """
        return _plot(
            self, _STATES, channel=channel, images=images, new_figure=_figures.pyplot_figure
        )

    def plot_average(self, *, channel=None):
        """Draw the average synthetic image of TRAIN and the standard deviation of each pixel.

        Pixels that no feature changes are gray. ``plt.show()`` is not called.

        Parameters:
        - channel: name or position of the measured channel; None, the first one.

        Returns:
        - list of two Axes. ValueError if it cannot be evaluated, with the reason.
        """
        return _figures.average(self, _figures.pyplot_figure, channel=channel)

    def plot_similarity(self):
        """Draw whether similar features sit together, in the five mapping methods.

        For every pair of features: their distance in the synthetic image against their
        difference in the data. ``plt.show()`` is not called.

        Returns:
        - Axes. ValueError if it cannot be evaluated, with the reason.
        """
        return _figures.similarity(self, _figures.pyplot_figure)

    def plot_semivariogram(self, *, channel=None):
        """Draw how different two pixels are by the distance between them.

        1 is what the same values placed at random would give, on average.
        ``plt.show()`` is not called.

        Parameters:
        - channel: name or position of the measured channel; None, the first one.

        Returns:
        - Axes. ValueError if it cannot be evaluated, with the reason.
        """
        return _figures.semivariogram(self, _figures.pyplot_figure, channel=channel)

    def plot_clusters(self, *, channel=None):
        """Draw how many TRAIN samples each cluster of CLUSTERS has, from most to fewest.

        ``plt.show()`` is not called.

        Parameters:
        - channel: name or position of the channel; None, the first one.

        Returns:
        - Axes. ValueError if there are no counts, with the reason.
        """
        return _figures.clusters(self, _figures.pyplot_figure, channel=channel)

    def canvas_sizes(self):
        """Image sizes that would be worth comparing, from counting pixels only.

        Nothing is fitted or drawn, and no default changes. Only for the five mapping methods
        and CLUSTERS; in the others, an empty DataFrame.

        Columns: ``canvas`` (``current``, ``square``: the smallest one; ``compact``: the most
        compact rectangle; ``room``: the smallest square with twice the pixels needed, only in
        TINTO, DeepInsight and Fotomics), ``image_size`` as (height, width), ``pixels``,
        ``items`` (features or clusters), ``spare_pixels`` (negative if they do not fit) and
        ``is_square``.
        """
        return _measures.canvas_sizes(self)

    def save(self, path, *, images=None, detail="full"):
        """Write the report, with its figures, as HTML, Markdown or PDF.

        The format follows the extension: ``.html`` or ``.htm`` (one file, with the figures
        inside), ``.md`` (the figures go to ``<name>_files/`` next to it) or ``.pdf`` (A4
        pages). The folder of ``path`` must exist. An existing file is replaced, as with
        ``savefig``; in Markdown only the figures of this report are written, and nothing is
        deleted. Nothing is shown on screen and no setting of Matplotlib changes.

        Parameters:
        - path: str or path of the file.
        - images: up to 8 native synthetic images to include, as in :meth:`plot`.
        - detail: ``"full"``, the whole report, or ``"basic"``, the essentials in two or
          three pages: what each pixel holds, Moran's I and Geary's C, the image sizes, each
          problem with what to do and its code, one line for each other note, what was not
          checked and the links. Any other value raises ValueError.

        Returns:
        - the Path of the file written.
        """
        return _document.save(self, path, images=images, detail=detail)

    def to_dict(self, *, include_masks=False):
        """The report with the types of JSON only: ``json.dumps(..., allow_nan=False)`` works.

        NaN, NA and infinities become None. Feature labels that are str, int, float or bool
        keep their type; any other one becomes its ``str()``. No rows, synthetic images, probe
        records or values per feature are included. The smallest and largest native values of
        the rows are, as in the report: without a ``transformer`` they can be values of your
        data. The average synthetic image and its deviation are averages, not rows, and are
        only included with ``include_masks=True``.

        Parameters:
        - include_masks: add ``supports["masks"]`` and ``supports["multiplicity"]`` as nested
          lists of integers, and ``average["mean"]`` and ``average["std"]`` (None if not
          evaluated).

        Returns:
        - a new dict; changing it does not change the report.
        """
        return _to_dict(self, include_masks=include_masks)

    def good_practices(self):
        """Notes on what to check, each one only if its condition holds in this report.

        The notes describe and suggest; they do not predict performance. Columns: ``id``,
        ``section`` (``problem``, ``worth_knowing`` or ``always``: it only orders the text),
        ``title``, ``problem``, ``how_it_happens``, ``why_it_matters``, ``what_to_do``,
        ``why_it_helps``, ``code``, ``how_to_check``, ``check_code``, ``published`` (published
        work, or None), ``references`` (its full references), ``evidence`` (how the method
        works, TINTOlib code, development experiments, general practice or published work) and
        ``limits``. ``BP10`` always applies.

        ``code`` and ``check_code`` are code to copy, or None. They use the names ``encoder``,
        ``train`` and ``validation`` (with the target, if the problem has one), ``X_train``,
        ``report`` and ``analyze_morphology``.
        """
        return _good_practices(self, self._method)

    def not_checked(self):
        """What was left out: a list of ``{"what", "why", "how"}``; ``how`` is code or None."""
        return _text.not_checked(self)

    def to_text(self, *, width=88, detail="full"):
        """The report in plain English, to ``print()``.

        The same content as :meth:`save` with the same ``detail``, without the figures. The
        text is ASCII; code is neither wrapped nor cut.

        Parameters:
        - width: columns of the paragraphs, at least 40.
        - detail: ``"full"``, the whole report, or ``"basic"``, the essentials, as in
          :meth:`save`. Any other value raises ValueError.
        """
        return _text.to_text(self, width=width, detail=detail)

    def pixel_map(self, *, channel=None):
        """What each occupied place of the grid holds, as a DataFrame to draw with any library.

        Positions are those of the grid without ``zoom``. ``row`` and ``column`` are the upper
        left corner; ``height`` and ``width`` are 1 where each pixel holds its own content and
        the size of the region in the methods of regions. Empty places are not listed.

        Columns: ``channel``, ``row``, ``column``, ``height``, ``width``, ``holds``
        (``feature``, ``pair of features``, ``cluster`` or ``latent factor``), ``features`` and
        ``feature_index`` (tuples, in the order of ``fit``), ``n_features``, ``entity_id``
        (number of the cluster or factor), ``n_samples``, ``label`` (short text) and
        ``visible``.

        - Mapping methods and CLUSTERS kde: the pixel of each feature; with TINTO blur, the
          pixel where the feature is centered, although blur also changes those around it. In
          TINTO without blur or relocation, the features that share a pixel are all listed and
          ``visible`` is the index of the one that stays; NA elsewhere.
        - ``n_samples`` (CLUSTERS with kmeans, kmedoids, gaussianMix or aggloKNN): how many
          TRAIN rows, all of them, the fitted model assigns to the cluster of the cell. It does
          not come from the intensity of a synthetic image: each cell has its own scale, so the
          lightest or darkest pixel is not necessarily the cluster of a row. NA with factor and
          kde, and when counting would take longer than ``max_seconds``. With aggloKNN,
          ``n_samples`` are the rows that the k-NN assigns, and it can be 0 in a cluster with
          samples.
        - DistanceMatrix and channel R of Combination: one row per cell, the feature of the row
          minus that of the column, so ``d * d`` rows.
        - SuperTML-VF and other classes: empty, the positions change with each row or are not
          known.

        Parameters:
        - channel: name or position of the channel; None, all of them.

        Returns:
        - DataFrame.
        """
        names = self.features["feature"].tolist()
        return _pixels.pixel_map(self._layout, names, channel=channel)

    def plot_pixels(self, *, channel=None):
        """Draw what each pixel of one channel holds. ``plt.show()`` is not called.

        The cells show the feature names, or their numbers with a key at the side when the
        names do not fit; in CLUSTERS, the cluster and its number of TRAIN samples. Pairs of
        features are named on the axes. With more than 400 places only colors are drawn.

        Parameters:
        - channel: name or position of the channel; None, the first one.

        Returns:
        - Axes; its figure is ``axes.figure``.
        """
        return _pixels.plot_pixels(
            self, self._layout, channel=channel, new_figure=_figures.pyplot_figure
        )

    def __repr__(self):
        contract = self.contract
        return (
            f"MorphologyReport(method={contract['method']!r}, variant={contract['variant']!r}, "
            f"n_features={contract['n_features']}, image_size={contract['canvas']}, "
            f"probe={self.probe['status']!r}, rows={self.rows['status']!r})"
        )

    def summary(self):
        """One row per measure, each with its domain and quality.

        A value that cannot be evaluated is NaN, never zero.
        """
        rows = []

        def add(measure, value, domain, quality, channel=None, note=None):
            if value is None or value is pd.NA:
                value, quality = np.nan, "not_evaluable"
            rows.append((measure, float(value), domain, channel, quality, note))

        domains = self.supports["summary"]
        of_j = domains[domains["domain"] == "J"]["quality"].iloc[0]
        skipped = self.probe["status"] == "skipped"
        counts = self.features["state"].value_counts()
        qualities = {
            "constant_in_train": "exact",
            "represented": "lower_bound",
            "confirmed_lost": "lower_bound",
            "not_evaluable": "exact",
            "no_observed_influence": of_j,
        }
        for state in _STATES:
            value = int(counts.get(state, 0))
            note = None
            if skipped and state in ("represented", "no_observed_influence"):
                value, note = None, self.probe["reason"]
            elif skipped and state == "confirmed_lost":
                note = "from the contract only: the probe was skipped"
            add("features_" + state, value, "features", qualities[state], note=note)

        assignment = self.assignment
        for measure in (
            "n_units", "collision_rate", "max_coordinate_multiplicity",
            "n_features_in_collisions", "occupancy",
        ):
            add(measure, assignment[measure], "coordinates", "exact", note=assignment["reason"])
        for measure in ("max_footprint_multiplicity", "n_shared_cells"):
            add(measure, assignment[measure], "J", of_j, note=self.probe["reason"])

        for entry in domains[domains["domain"].isin(("J", "V", "S", "B"))].itertuples(index=False):
            for measure in ("cells", "share", "edges", "components", "largest_component"):
                value = getattr(entry, measure)
                if entry.quality == "not_evaluable":
                    value = None
                add(measure, value, entry.domain, entry.quality, channel=entry.channel,
                    note=entry.reason)

        for entry in self.spatial.itertuples(index=False):
            evaluated = entry.quality != "not_evaluable"
            for measure in ("moran_mean", "geary_mean"):
                add(measure, getattr(entry, measure) if evaluated else None, entry.domain,
                    entry.quality, channel=entry.channel, note=entry.reason)
            quality = entry.quality
            if not evaluated:  # the count of undefined images can be known all the same
                of_domain = domains[domains["domain"] == entry.domain]["quality"].iloc[0]
                quality = _row_quality(of_domain, self.rows)
            add("undefined_images", entry.undefined_images, entry.domain, quality,
                channel=entry.channel, note=entry.reason)

        values = self.numeric["values"]
        for entry in values[values["domain"] == "G"].itertuples(index=False):
            known = entry.quality != "not_evaluable"
            add("native_min", entry.min if known else None, "G", entry.quality,
                channel=entry.channel, note=None if known else entry.reason)
            add("native_max", entry.max if known else None, "G", entry.quality,
                channel=entry.channel, note=None if known else entry.reason)

        coupling = self.numeric["coupling"]
        for measure in (
            "median_coupling_ratio", "n_features_outside_footprint", "n_features_hidden",
        ):
            note = coupling["reason"]
            if coupling[measure] is None and note is None:
                note = "no_feature_with_native_footprint"
            add(measure, coupling[measure], "features", "estimated", note=note)

        batch = self.batch
        note = batch["result"] if batch["status"] == "complete" else batch["reason"]
        add("batch_identical_rows", batch["n_identical"], "rows", "sample", note=note)
        add("batch_max_abs_difference", batch["max_abs_difference"], "rows", "sample", note=note)

        return pd.DataFrame(
            rows, columns=["measure", "value", "domain", "channel", "quality", "note"]
        )


def analyze_morphology(encoder, X_train, *, max_rows=1000, random_state=0, max_seconds=120):
    """Describe what a fitted encoder does with each feature and each pixel of its synthetic
    images.

    Four stages, in this order: a probe of the features, the same probe on the exported (PNG)
    synthetic images, the TRAIN rows (variable support, Moran, Geary, native values, average
    and semivariogram) and a check of whether a synthetic image depends on the rows drawn
    with it.

    The synthetic images are drawn with ``encoder.transform_to_arrays``: nothing is written to disk and
    the encoder does not change, apart from a transformer that changes itself. The result is a diagnostic description of what was observed;
    it does not score or rank methods and says nothing about the performance of a model.

    Parameters:
    - encoder: a fitted TINTOlib encoder.
    - X_train: pandas DataFrame with the TRAIN feature columns only, without the target. It
      cannot be checked that these are the rows of ``fit``: if they are not, the constant
      features, the extremes used by the probe and the variable support ``V`` are not those of
      the fit.
    - max_rows: rows drawn to find the variable support (``None``, all of them). With more
      rows, they are sampled without replacement.
    - random_state: seed of that sample.
    - max_seconds: limit of the ESTIMATED time of EACH of the four stages. A stage above it is
      skipped as a whole, with a warning, except the batch check, which only says so in
      ``report.batch``. It also limits the count of the samples of each cluster.
      ``None`` disables the limit.

    Some steps are also skipped when they would reserve too much memory, whatever
    ``max_seconds``, and the rest of the analysis goes on; :meth:`MorphologyReport.not_checked`
    lists them. They are estimates that keep the module from asking for too much at once, not a
    limit on the memory of the process: the probe of the features, when its records and masks
    would need more than 1 GiB (with more than 8191 features, or fewer with large image sizes),
    with a warning; the batch check, when two synthetic images do not fit in 256 MiB; and the
    semivariogram, when its indices would need more than 1 GiB.

    Returns:
    - MorphologyReport.
    """
    return _analyze(
        encoder, X_train, max_rows=max_rows, random_state=random_state, max_seconds=max_seconds,
    )


def _analyze(encoder, X_train, *, max_rows=1000, random_state=0, max_seconds=120, brief=False):
    """:func:`analyze_morphology`, or with ``brief`` what the summary of ``fit`` needs.

    ``brief`` has its own limits, does not copy ``X_train``, which is already a private copy,
    computes nothing that only the figures use and starts no stage once its time is over.
    ``report.average``, ``report.variogram`` and ``report.similarity`` are then None.
    """
    start = _clock()
    if brief:
        max_rows, random_state = _BRIEF_ROWS, _BRIEF_SEED
        max_seconds = _BRIEF_STAGE_SECONDS

    def late():
        return brief and _clock() - start >= _BRIEF_TOTAL_SECONDS

    if not isinstance(encoder, AbstractImageMethod):
        raise TypeError(f"encoder must be a TINTOlib encoder (got {type(encoder).__name__})")
    if not encoder._fitted:
        raise RuntimeError(constants.untrained_model_message)
    if not encoder._supports_dual_export():
        raise NotImplementedError(
            f"{type(encoder).__name__} does not support analyze_morphology(): the class must "
            "declare _supports_dual_export() and implement _img_to_files()."
        )
    if max_rows is not None:
        max_rows = _int(max_rows, "max_rows", 2)
    random_state = _int(random_state, "random_state", 0)
    if max_seconds is not None:
        max_seconds = _real(max_seconds, "max_seconds")
        if max_seconds <= 0:
            raise ValueError(f"max_seconds must be > 0 (got {max_seconds})")
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be a pandas DataFrame with the feature columns "
            f"(got {type(X_train).__name__})"
        )
    if len(X_train) < 2:
        raise ValueError(f"X_train must have at least two rows (got {len(X_train)})")
    encoder._check_only_features(X_train)
    if X_train.select_dtypes(exclude=["number"]).shape[1] != 0:
        raise TypeError("There are non-numeric features in data")
    if X_train.isna().any().any():
        raise TypeError("There are missing values in data")
    encoder._check_no_infinite_values(X_train)

    # Columns in the order of fit (correlated BIE accepts another one), on a private copy.
    names = encoder._train_feature_labels()
    if names is not None and not pd.Index(list(names)).equals(pd.Index(list(X_train.columns))):
        frame = X_train[list(names)].copy()
    else:
        frame = X_train if brief else X_train.copy()

    contract = Contract(encoder, frame)
    probe = run_probe(
        encoder, frame, method=contract.method, batch_dependent=contract.batch_dependent,
        max_seconds=max_seconds, out_of_time=late(),
    )
    if not brief and probe.reason == _TOO_MANY_SKIP:
        warnings.warn(
            "analyze_morphology: the probe of the features was skipped: with this many "
            "features and pixels, the probe would need more than 1 GiB of memory.",
            UserWarning,
            stacklevel=3,
        )
    if not brief and probe.reason == _TIME_SKIP:
        warnings.warn(
            "analyze_morphology: the probe of the features was skipped, its drawing time is "
            f"estimated at {probe.estimated_seconds:.3g} s and max_seconds={max_seconds:g}. "
            "Use max_seconds=None or a larger value.",
            UserWarning,
            stacklevel=3,
        )

    exported = run_export_probe(
        encoder, probe, batch_dependent=contract.batch_dependent, max_seconds=max_seconds,
        out_of_time=late(),
    )
    if not brief and exported.reason == _TIME_SKIP:
        warnings.warn(
            "analyze_morphology: the probe of the exported images was skipped, its time is "
            f"estimated at {exported.estimated_seconds:.3g} s and max_seconds={max_seconds:g}. "
            "Use max_seconds=None or a larger value.",
            UserWarning,
            stacklevel=3,
        )
    export = _export_of(encoder, contract.method, exported)

    positions = np.arange(len(frame))
    if max_rows is not None and max_rows < len(frame):
        generator = np.random.default_rng(random_state)
        positions = np.sort(generator.choice(len(frame), size=max_rows, replace=False))
    joined = _joined(probe)
    placed = not brief and contract.method in _PLACED and (
        joined is None or variogram_fits(joined)
    )
    chosen = None
    if placed and joined is not None:
        chosen = variogram_rows(joined, len(positions))
    drawn = run_rows(
        encoder, frame, positions, method=contract.method, geometry=probe.geometry,
        statistics=functools.partial(
            RowStatistics, joined, export["limits"], variogram=placed, chosen=chosen,
            average=not brief,
        ),
        rate=probe.rate,
        batch_dependent=contract.batch_dependent or probe.independent is False,
        max_seconds=max_seconds, out_of_time=late(),
    )
    if not brief and drawn.reason == _TIME_SKIP:
        warnings.warn(
            "analyze_morphology: the TRAIN rows were not drawn, their drawing time is "
            f"estimated at {drawn.estimated_seconds:.3g} s and max_seconds={max_seconds:g}. "
            "Use max_seconds=None, a larger value or a smaller max_rows.",
            UserWarning,
            stacklevel=3,
        )

    batch = run_batch(
        encoder, frame, positions, contract_dependent=contract.batch_dependent,
        geometry=probe.geometry if probe.geometry is not None else drawn.geometry,
        rate=drawn.rate if drawn.rate is not None else probe.rate,
        max_seconds=max_seconds, out_of_time=late(),
    )

    # before _build: it may add to unavailable
    layout = _pixels.build(encoder, contract, frame, max_seconds, late())

    report = _build(
        encoder, frame, contract, probe, drawn, random_state, exported, export, batch, brief
    )
    report._layout = layout
    report.similarity = None if brief else _measures.similarity(
        encoder, contract, frame.iloc[positions]
    )
    lost_but_seen = [
        item for item in report.probe["inconsistencies"] if item["kind"] == "loss_with_influence"
        # With a transformer that mixes columns it is what can be expected.
        and (contract.separable or item["reason"] == "zero_bar_height")
    ]
    if not brief and lost_but_seen:
        warnings.warn(
            f"analyze_morphology: {len(lost_but_seen)} feature(s) that the fitted state gives as "
            "lost change the synthetic images in the probe; they are reported as represented. See "
            "report.probe['inconsistencies'].",
            UserWarning,
            stacklevel=3,
        )
    return report


def _export_of(encoder, method, exported):
    """``numeric["export"]``: the configuration, and what the exported PNG files showed."""
    try:
        export = describe_export(encoder, method)
    except ValueError:  # png_clip="auto" with a transformer that gives no bounds
        export = dict.fromkeys((
            "status", "reason", "scaling", "limits", "lut", "polarity", "dtype", "channels",
            "replicated_channels",
        ))
        export.update(status="unknown", reason="png_bounds_unavailable")
    if export["status"] != "not_applicable":
        export.update(
            dtype=exported.dtype, channels=exported.channels,
            replicated_channels=exported.replicated,
        )
    return export


def _joined(probe):
    """The structural support ``(height, width, channels)``, or None without a probe."""
    if probe.status != "complete":
        return None
    joined = np.zeros((*probe.geometry.shape, probe.geometry.channels), dtype=bool)
    for j in np.unique(probe.features[probe.valid]):
        joined |= probe.footprint(j)
    return joined


def _row_quality(quality, rows):
    """Quality of a measure taken on the TRAIN rows of a domain of quality ``quality``."""
    every = rows["n_drawn"] == rows["n_available"] and rows["n_invalid"] == 0
    return "sample" if quality == "exact" and not every else quality


def _spatial_table(supports, rows, drawn, names):
    summary = supports["summary"]
    records = []
    for domain in ("G", "J", "S"):
        of_domain = summary[summary["domain"] == domain]
        for channel, entry in enumerate(of_domain.itertuples(index=False)):
            name = None if names is None else names[channel]
            record = dict.fromkeys(_SPATIAL_COLUMNS, np.nan)
            record.update(
                domain=domain, channel=name, nodes=entry.cells, edges=entry.edges,
                images=pd.NA, undefined_images=pd.NA, quality="not_evaluable", reason=None,
            )
            records.append(record)
            moments = None
            if supports["masks"][domain] is None:
                record["reason"] = entry.reason
            elif drawn.statistics is None:
                record["reason"] = drawn.reason or "no_valid_rows"
            elif entry.edges == 0:
                record["reason"] = "no_edges"
            elif domain != "S":
                moments = drawn.statistics.moments[domain]
            elif drawn.equal_to_joined[channel]:
                moments = drawn.statistics.moments["J"]
            elif drawn.effective is not None:
                moments = drawn.effective
            else:
                record["reason"] = drawn.effective_reason
            if moments is None:
                continue
            found = moments.result(channel)
            record.update(
                images=found["images"], undefined_images=found["undefined_images"]
            )
            if found["moran_mean"] is None:
                record["reason"] = (
                    "all_images_constant" if found["constant_images"] == found["images"]
                    else "values_out_of_range"
                )
                continue
            record.update(
                {key: found[key] for key in
                 ("moran_mean", "moran_std", "geary_mean", "geary_std")},
                quality=_row_quality(entry.quality, rows),
            )
    table = pd.DataFrame(records, columns=list(_SPATIAL_COLUMNS))
    for column in ("nodes", "edges", "images", "undefined_images"):
        table[column] = table[column].astype("Int64")
    return table


def _value_table(supports, rows, drawn, names, export):
    summary = supports["summary"]
    limits = export["limits"]
    without_limits = None
    if limits is None:
        without_limits = (
            "limits_per_image" if export["scaling"] == "per_image_min_max" else export["reason"]
        )
    records = []
    for domain in ("G", "J"):
        of_domain = summary[summary["domain"] == domain]
        for channel, entry in enumerate(of_domain.itertuples(index=False)):
            name = None if names is None else names[channel]
            record = dict.fromkeys(_VALUE_COLUMNS, np.nan)
            record.update(domain=domain, channel=name, quality="not_evaluable", reason=None)
            records.append(record)
            if supports["masks"][domain] is None:
                record["reason"] = entry.reason
                continue
            if drawn.statistics is None:
                record["reason"] = drawn.reason or "no_valid_rows"
                continue
            values = drawn.statistics.values[domain]
            total = values.total[channel]
            if not total:
                record["reason"] = "no_cells"
                continue
            record.update(
                min=values.minimum[channel], max=values.maximum[channel],
                quality=_row_quality(entry.quality, rows), reason=without_limits,
            )
            if limits is not None:
                below, at_low, at_high, above = values.counts[channel] / total
                record.update(
                    limit_low=limits[0], limit_high=limits[1], below_low=below,
                    at_low=at_low, at_high=at_high, above_high=above,
                )
    return pd.DataFrame(records, columns=list(_VALUE_COLUMNS))


def _coupling(probe, exported, n_features):
    """The two columns of ``features`` and ``numeric["coupling"]``."""
    sizes = [pd.NA] * n_features
    ratios = [pd.NA] * n_features
    found = dict.fromkeys((
        "status", "reason", "n_records", "n_invalid_records", "estimated_seconds",
        "median_coupling_ratio", "max_coupling_ratio", "n_features_outside_footprint",
        "n_features_hidden",
    ))
    found.update(
        status=exported.status, reason=exported.reason,
        estimated_seconds=exported.estimated_seconds,
    )
    if exported.status != "complete":
        return sizes, ratios, found
    outside = hidden = 0
    for j in exported.footprints:
        mask = exported.footprint(j)
        native = probe.footprint(j).any(axis=2)
        sizes[j] = int(np.count_nonzero(mask))
        size = int(np.count_nonzero(native))
        if size:
            ratios[j] = sizes[j] / size
        outside += bool(np.any(mask & ~native))
        hidden += bool(size and not sizes[j])
    known = [ratio for ratio in ratios if ratio is not pd.NA]
    found.update(
        n_records=exported.n_records,
        n_invalid_records=exported.n_invalid,
        median_coupling_ratio=float(np.median(known)) if known else None,
        max_coupling_ratio=float(np.max(known)) if known else None,
        n_features_outside_footprint=outside,
        n_features_hidden=hidden,
    )
    return sizes, ratios, found


def _build(encoder, frame, contract, probe, drawn, random_state, exported, export, batch,
           brief=False):
    n_features = contract.n_features
    geometry = probe.geometry if probe.geometry is not None else drawn.geometry
    shape = None if geometry is None else (*geometry.shape, geometry.channels)
    complete = probe.status == "complete"

    constant = (frame.max() == frame.min()).to_numpy()
    valid = np.zeros(n_features, dtype=bool)
    influence = np.zeros(n_features, dtype=bool)
    sizes = [pd.NA] * n_features
    shared = [pd.NA] * n_features
    multiplicity = None
    if complete:
        valid[probe.features[probe.valid]] = True
        multiplicity = np.zeros(shape, dtype=np.int64)
        for j in np.flatnonzero(valid):
            footprint = probe.footprint(j)
            multiplicity += footprint
            influence[j] = footprint.any()
            sizes[j] = int(np.count_nonzero(footprint.any(axis=2)))
        for j in np.flatnonzero(influence):
            shared[j] = int(multiplicity[probe.footprint(j)].max())

    inconsistencies = []
    states, reasons, evidences = [], [], []
    for j in range(n_features):
        loss = contract.losses.get(j)
        if constant[j]:
            state, evidence = "constant_in_train", "data"
            reason = "max_equals_min"
            if loss == "overwritten":
                reason = "max_equals_min_and_overwritten"
        elif influence[j]:
            state, evidence, reason = "represented", "probe", "influence_observed"
            if loss is not None:
                inconsistencies.append(
                    {"kind": "loss_with_influence", "feature_index": j, "reason": loss}
                )
        elif loss is not None and (contract.separable or loss == "zero_bar_height"):
            state, evidence, reason = "confirmed_lost", "contract", loss
        elif loss is not None and valid[j]:
            # The transformer mixes columns: the value may reach the image through another one.
            state, evidence, reason = "no_observed_influence", "probe", loss
        elif not valid[j]:
            state, evidence = "not_evaluable", pd.NA
            reason = "invalid_records" if complete else "probe_skipped"
        else:
            state, evidence = "no_observed_influence", "probe"
            reason = contract.influence_reason
            if encoder.transformer is not None and _transformer_unchanged(probe, j):
                reason = "transformer_output_unchanged"
        states.append(state)
        reasons.append(reason)
        evidences.append(evidence)

    rows_of = columns_of = coordinate_multiplicity = [pd.NA] * n_features
    assignment = dict.fromkeys((
        "status", "reason", "n_features", "n_units", "collision_rate",
        "max_coordinate_multiplicity", "n_features_in_collisions", "occupancy",
        "max_footprint_multiplicity", "n_shared_cells",
    ))
    assignment["n_features"] = n_features
    if contract.position_kind == "pixel" and contract.coordinates is not None:
        rows_of = contract.coordinates[0].tolist()
        columns_of = contract.coordinates[1].tolist()
        cells = list(zip(rows_of, columns_of))
        count = Counter(cells)
        coordinate_multiplicity = [count[cell] for cell in cells]
        height, width = contract.logical_shape
        assignment.update(
            status="evaluated",
            n_units=len(count),
            collision_rate=(n_features - len(count)) / n_features,
            max_coordinate_multiplicity=max(count.values()),
            n_features_in_collisions=sum(c for c in count.values() if c > 1),
            occupancy=len(count) / (height * width),
        )
    else:
        assignment["status"] = "not_evaluable"
        assignment["reason"] = (
            "layout_unavailable" if contract.position_kind == "pixel"
            else "no_one_pixel_per_feature"
        )
    if multiplicity is not None:
        assignment["max_footprint_multiplicity"] = int(multiplicity.max())
        assignment["n_shared_cells"] = int(np.count_nonzero(multiplicity >= 2))

    overwritten = [contract.overwritten_by.get(j, pd.NA) for j in range(n_features)]
    exported_sizes, ratios, coupling = _coupling(probe, exported, n_features)
    features = pd.DataFrame({
        "feature_index": np.arange(n_features),
        "feature": pd.Series(contract.labels, dtype=object),
        "state": pd.Series(states, dtype=object),
        "reason": pd.Series(reasons, dtype=object),
        "evidence": pd.Series(evidences, dtype=object),
        "row": pd.array(rows_of, dtype="Int64"),
        "column": pd.array(columns_of, dtype="Int64"),
        "coordinate_multiplicity": pd.array(coordinate_multiplicity, dtype="Int64"),
        "overwritten_by": pd.array(overwritten, dtype="Int64"),
        "footprint_size": pd.array(sizes, dtype="Int64"),
        "max_footprint_multiplicity": pd.array(shared, dtype="Int64"),
        "exported_footprint_size": pd.array(exported_sizes, dtype="Int64"),
        "coupling_ratio": pd.array(ratios, dtype="Float64"),
    })

    background = None
    if shape is not None:
        background = contract.background(*shape)
    masks, contradicted = build_masks(shape, multiplicity, drawn.variable, background)
    if contradicted is not None and len(contradicted):
        inconsistencies.append({
            "kind": "background_in_support",
            "cells": [tuple(int(v) for v in cell) for cell in contradicted],
        })

    quality = contract.footprint_quality
    if quality == "exact" and any(
        state in ("no_observed_influence", "not_evaluable") for state in states
    ):
        quality = "lower_bound"
    if quality == "exact" and complete:
        outside = 0  # cells that vary between the rows and that the probe did not see change
        if drawn.variable is not None:
            outside = int(np.count_nonzero(drawn.variable & (multiplicity == 0)))
        if outside:
            inconsistencies.append({"kind": "variable_outside_support", "n_cells": outside})
        if outside or not probe.valid.all():
            quality = "lower_bound"
    all_rows = drawn.n_drawn == drawn.n_available and drawn.n_invalid == 0
    of_v = "exact" if all_rows else "sample"
    qualities = {
        "G": "exact",
        "J": quality,
        "V": of_v,
        "S": "sample" if quality == "exact" and of_v == "sample" else quality,
        "B": "exact",
        # The complement of a lower bound is an upper bound.
        "undetermined": "upper_bound" if quality == "lower_bound" else quality,
    }
    no_image = "no_drawable_image"
    of_probe = probe.reason if probe.reason is not None else no_image
    of_rows = drawn.reason if drawn.reason is not None else "no_valid_rows"
    why = {
        "G": no_image,
        "J": of_probe,
        "V": of_rows,
        "S": of_probe if masks["J"] is None else of_rows,
        "B": contract.background_reason if shape is not None else no_image,
        "undetermined": of_probe,
    }
    names = None if geometry is None else geometry.channel_names
    supports = {
        "masks": {domain: published(mask) for domain, mask in masks.items()},
        "multiplicity": published(multiplicity),
        "summary": domain_table(masks, names, qualities, why),
    }

    probe_info = {
        "status": probe.status,
        "reason": probe.reason,
        "n_records": int(len(probe.features)) if probe.table is not None else None,
        "n_invalid_records": int(np.count_nonzero(~probe.valid)) if complete else None,
        "base": probe.base,
        "base_row": probe.base_row,
        "tolerance": probe.tolerance,
        "n_blocks": probe.n_blocks if complete else None,
        "estimated_seconds": probe.estimated_seconds,
        "transformer_batch_independent": probe.independent,
        "inconsistencies": inconsistencies,
    }
    rows_info = {
        "n_available": drawn.n_available,
        "n_drawn": drawn.n_drawn,
        "n_invalid": drawn.n_invalid if drawn.status == "complete" else None,
        "random_state": random_state,
        "status": drawn.status,
        "reason": drawn.reason,
        "estimated_seconds": drawn.estimated_seconds,
    }

    transformer = encoder.transformer
    contract_info = {
        "tintolib_version": __version__,
        "method": contract.name,
        "variant": contract.variant,
        "parameters": contract.parameters,
        "feature_names": contract.feature_names,
        "n_features": n_features,
        "transformer": None if transformer is None else type(transformer).__name__,
        "random_seed": contract.parameters.get("random_seed"),
        "canvas": contract.logical_shape if geometry is None else geometry.shape,
        "zoom": None if geometry is None else geometry.zoom,
        "native_dtype": None if geometry is None else str(geometry.native_dtype),
        "native_channels": None if geometry is None else geometry.native_channels,
        "measured_channels": None if geometry is None else geometry.channels,
        "format": encoder.format,
        "npy_dtype": contract.parameters.get("npy_dtype"),
        "relocation": contract.relocation,
        "blur": contract.blur,
        "collision_rule": contract.collision_rule,
        "position_kind": contract.position_kind,
        "footprint_quality": contract.footprint_quality,
        "batch_dependent": contract.batch_dependent,
        "unavailable": list(contract.unavailable),
    }
    spatial = _spatial_table(supports, rows_info, drawn, names)
    numeric = {
        "native": {
            "dtype": contract_info["native_dtype"],
            "channels": contract_info["native_channels"],
            "measured_channels": contract_info["measured_channels"],
            "polarity": native_polarity(contract.method),
        },
        "export": export,
        "values": _value_table(supports, rows_info, drawn, names, export),
        "coupling": coupling,
    }
    report = MorphologyReport(
        contract_info, features, assignment, supports, probe_info, rows_info, spatial, numeric,
        batch,
    )
    report._method = contract.method
    report.average = report.variogram = None
    if not brief:  # only the figures use them
        report.average = _average(drawn, rows_info)
        report.variogram = _variogram(
            contract.method, supports, probe_info, rows_info, drawn, names
        )
    return report


def _average(drawn, rows):
    """``report.average``: nothing of one row is kept, only the mean and deviation of each
    pixel."""
    statistics = drawn.statistics
    if statistics is None:
        return {
            "mean": None, "std": None, "images": 0, "quality": "not_evaluable",
            "reason": drawn.reason or "no_valid_rows",
        }
    mean, std = statistics.average.mean.copy(), statistics.average.std()
    constant = statistics.high == statistics.low  # exactly, not up to rounding
    mean[constant] = statistics.low[constant]
    std[constant] = 0.0
    return {
        "mean": published(mean), "std": published(std), "images": statistics.average.count,
        "quality": _row_quality("exact", rows), "reason": None,
    }


def _variogram(method, supports, probe, rows, drawn, names):
    """``report.variogram``: the semivariogram of the TRAIN rows on J, per channel."""
    statistics = drawn.statistics
    reason = None
    if method is None:
        reason = "unknown_encoder_class"
    elif method not in _PLACED:
        reason = "several_pixels_per_feature"
    elif supports["masks"]["J"] is None:
        reason = probe["reason"] or "no_drawable_image"
    elif not variogram_fits(supports["masks"]["J"]):
        reason = "semivariogram_too_large"
    elif statistics is None:
        reason = drawn.reason or "no_valid_rows"
    elif statistics.variograms is None or not statistics.variograms[0].images:
        reason = "no_valid_rows"
    if reason is not None:
        return {
            "table": pd.DataFrame(columns=list(_VARIOGRAM_COLUMNS)), "images": 0,
            "quality": "not_evaluable", "reason": reason,
        }
    tables = []
    for channel, found in enumerate(statistics.variograms):
        table = found.result()
        table.insert(0, "channel", None if names is None else names[channel])
        tables.append(table)
    images = statistics.variograms[0].images
    summary = supports["summary"]
    quality = _row_quality(summary[summary["domain"] == "J"]["quality"].iloc[0], rows)
    if images < rows["n_available"]:
        quality = "sample"
    return {
        "table": pd.concat(tables, ignore_index=True), "images": images, "quality": quality,
        "reason": None,
    }


def _transformer_unchanged(probe, feature):
    """Whether the transformer gives the base and every record of ``feature`` the same values."""
    base = probe.transformed[0]
    records = probe.transformed[1:][probe.features == feature]
    scale = max(float(np.max(np.abs(base))), float(np.max(np.abs(records))))
    limit = 64 * np.finfo(np.float64).eps * scale
    return bool(np.all(np.abs(records - base) <= limit))
