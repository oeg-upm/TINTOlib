"""Every internal reason code of the module, as a sentence and, if possible, what to do.

It is the only place where a code is put into words: the text report and the figures use it.
"""

from __future__ import annotations

_TIME = "estimated_time_above_max_seconds"
_NO_LIMIT = "report = analyze_morphology(encoder, X_train, max_seconds=None)"

# code: (sentence that completes "not evaluated because ...", code to fix it or None)
REASONS = {
    _TIME: ("its estimated time{seconds} is above max_seconds", _NO_LIMIT),
    "too_many_features_to_probe": (
        "with this many features and pixels, the probe would need more than 1 GiB of memory",
        None,
    ),
    "batch_too_large": (
        "the synthetic images of this configuration have to be drawn together and they are too large", None
    ),
    "no_drawable_base": ("no record could be drawn to compare with", None),
    "probe_skipped": ("the features were not probed", None),
    "format_npy_writes_no_png": ("the encoder writes no PNG files (format='npy')", None),
    "exported_image_not_drawable": ("the PNG files could not be drawn", None),
    "png_bounds_unavailable": (
        "the limits of the PNG cannot be obtained from the transformer", None
    ),
    "unknown_encoder_class": ("the class of the encoder is not one of TINTOlib", None),
    "not_enough_valid_rows": ("fewer than two rows could be drawn", None),
    "batch_not_drawable": ("the rows could not be drawn together", None),
    "two_images_do_not_fit": (
        "two synthetic images do not fit in the memory set aside for this check", None
    ),
    "semivariogram_too_large": (
        "with this many pixels, the semivariogram would need more than 1 GiB of memory", None
    ),
    "no_valid_rows": ("no TRAIN row could be drawn", None),
    "no_drawable_image": ("no synthetic image could be drawn", None),
    "layout_unavailable": (
        "the positions learned by the encoder are not available; fit it again with this version",
        "encoder.fit(train)",
    ),
    "no_confirmed_background_for_method": (
        "no pixel can be shown to be background with this method", None
    ),
    "blur_without_confirmed_background": (
        "with this blur no pixel can be shown to be background", None
    ),
    "clip_bars_false": ("without clip_bars=True a bar can leave its column", None),
    "no_edges": ("no two of these pixels are neighbors", None),
    "all_images_constant": ("every synthetic image is constant on these pixels", None),
    "values_out_of_range": ("its values are too large or too small to compute it", None),
    "no_cells": ("there is no pixel to measure", None),
    "limits_per_image": ("each PNG file has its own limits", None),
    "no_feature_with_native_footprint": ("no feature changes any pixel", None),
    "no_one_pixel_per_feature": ("this method does not place each feature in one pixel", None),
    "max_equals_min": ("it is constant in the rows", None),
    "max_equals_min_and_overwritten": (
        "it is constant in the rows and another feature takes its pixel", None
    ),
    "influence_observed": ("the synthetic image changes with it", None),
    "invalid_records": ("its test records could not be drawn", None),
    "overwritten": ("another feature takes its pixel", None),
    "zero_bar_height": ("the image size leaves no height for the bars", None),
    "single_interval_at_fit": ("it was constant when the encoder was fitted", None),
    "unknown": ("no change was observed", None),
    "possible_maximum_masking": ("a larger neighbor may hide it", None),
    "possible_quantization": ("its changes may be lost when the values become gray levels", None),
    "possible_same_bar_height": ("its test values may give a bar of the same height", None),
    "possible_same_text_or_unplaced": (
        "its test values may give the same text, or it may not be drawn", None
    ),
    "possible_same_interval": ("its test values may fall in the same interval", None),
    "transformer_output_unchanged": ("the transformer gives the same value for it", None),
    "applied": ("relocation was applied", None),
    "not_requested": ("relocation was not requested", None),
    "more_features_than_pixels": ("there are more features than pixels", None),
    "configuration_or_data_not_admitted": (
        "relocation does not admit this configuration or data", None
    ),
    "fit_needs_target": ("the layout is learned from the target", None),
    "encoder_has_no_random_seed": ("the encoder has no random seed", None),
    "layout_changes_with_row": ("the position of each feature changes with each row", None),
    "layout_unknown": ("the layout of this class is not known", None),
    "not_placed_by_similarity": (
        "this method does not place the features by their similarity", None
    ),
    "too_many_features": ("there are too many features to compare every pair", None),
    "several_pixels_per_feature": ("each feature takes several pixels in this method", None),
    "transformer_failed": ("the transformer could not be applied to these rows", None),
    "too_few_pixels": ("there are not two pixels close enough to compare", None),
    "incomplete_model": ("the fitted model of the clusters is incomplete", None),
    "factor_has_no_samples": ("latent factors have no samples of their own", None),
    "no_clusters": ("this encoder has no clusters", None),
}
_UNLISTED = "it could not be evaluated"


def sentence(code, seconds=None):
    """``code`` in words; ``seconds`` is the estimated time, for the reason that has one."""
    if code not in REASONS:
        return _UNLISTED
    found = REASONS[code][0]
    if code == _TIME:
        found = found.format(seconds="" if seconds is None else f" ({seconds:.3g} s)")
    return found


def solution(code):
    """Code that can solve ``code``, or None."""
    return REASONS[code][1] if code in REASONS else None
