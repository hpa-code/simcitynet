"""Regression cases for scientific correctness and lossless research workflows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simcitynet import Config, Embeddings, SimCityNet
from simcitynet.backends import find_label_ids
from simcitynet.blocks import dominant_colors, normalize_depth
from simcitynet.io import iter_inputs, sample_video_frames
from simcitynet.preprocess import to_rgb_array
from simcitynet.similarity import (
    color_emd,
    color_emd_matrix,
    cosine_similarity_matrix,
    euclidean_distance_matrix,
)


@pytest.mark.parametrize(
    "settings",
    [
        {"detection_conf": float("nan")},
        {"detection_conf": 1.1},
        {"max_side": 0},
        {"preview_side": -1},
        {"color_sample_pixels": 0},
        {"panorama_size": (10, 0)},
        {"count_caps": {"person": 0}},
        {"count_caps": {"person": float("inf")}},
        {"device": "gpu"},
        {"vegetation_hsv": {"tree": ((180, 0, 0), (255, 255, 255))}},
    ],
)
def test_invalid_configuration_fails_at_construction(settings):
    with pytest.raises(ValueError):
        Config(**settings)


def test_new_revision_options_preserve_config_positional_arguments():
    config = Config("cpu", "vegetation", "depth", "surfaces", "detector.pt")
    assert config.surface_model == "surfaces"
    assert config.detector_weights == "detector.pt"
    assert config.surface_revision is None


def test_generated_names_do_not_collide_with_existing_suffixes(scene):
    pairs = list(iter_inputs([scene] * 4, names=["a", "a", "a_1", "a"]))
    names = [name for name, _ in pairs]
    assert len(set(names)) == 4


def test_input_generator_is_consumed_lazily(scene):
    def images():
        yield scene
        raise AssertionError("Consumed beyond the requested image")

    assert next(iter_inputs(images()))[0] == "image_0"


def test_roundtrip_preserves_literal_image_names(fake_net, scene, tmp_path):
    names = ["001", "NA", "null", "002"]
    emb = fake_net.embed([scene] * len(names), names=names)
    back = Embeddings.load(emb.save(tmp_path / "run.v1.csv"))
    assert back.names == names
    assert (tmp_path / "run.v1.csv").is_file()
    pd.testing.assert_frame_equal(back.raw, emb.raw)


def test_roundtrip_preserves_explicit_count_caps(fake_net, scene, tmp_path):
    original = fake_net.embed(scene)
    emb = Embeddings(original.raw, count_caps={"person": 4})
    back = Embeddings.load(emb.save(tmp_path / "caps.csv"))
    pd.testing.assert_frame_equal(back.normalized("fixed"), emb.normalized("fixed"))


def test_metadata_cannot_silently_add_or_misalign_rows(fake_net, scene):
    raw = fake_net.embed(scene).raw
    with pytest.raises(ValueError, match=r"meta|index"):
        Embeddings(raw, meta=pd.DataFrame({"city": ["test"]}, index=["different"]))


def test_metadata_cannot_overwrite_feature_names(fake_net, scene):
    raw = fake_net.embed(scene).raw
    with pytest.raises(ValueError, match=r"meta|feature|column"):
        Embeddings(raw, meta=pd.DataFrame({"person": [99]}, index=raw.index))


def test_custom_models_are_identified_in_provenance(fake_net, scene):
    provenance = fake_net.embed(scene).provenance
    assert provenance["backends"]["detector"]["implementation"].endswith("FakeDetector")
    assert provenance["backends"]["detector"]["custom"] is True


def test_named_label_map_never_falls_back_to_a_different_known_class():
    assert find_label_ids({0: "sky", 1: "road"}, ["building"], {"building": 0}) == {}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_invalid_depth_is_not_silently_replaced(value):
    with pytest.raises(ValueError, match="finite"):
        normalize_depth(np.array([[0.0, value]]))


@pytest.mark.parametrize("function", [cosine_similarity_matrix, euclidean_distance_matrix])
def test_pairwise_metrics_reject_nonfinite_values(function):
    with pytest.raises(ValueError, match="finite"):
        function([[1.0, float("nan")]])


def test_euclidean_preserves_small_distances_at_large_offsets():
    values = [[1e10, 1e10], [1e10 + 3, 1e10 + 4]]
    assert euclidean_distance_matrix(values)[0, 1] == pytest.approx(5.0)


def test_sampled_color_centroids_report_full_image_shares():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:7] = 255
    result = dominant_colors(image, sample_pixels=10)
    np.testing.assert_allclose(result.shares[:2], [0.7, 0.3])


@pytest.mark.parametrize("image", [np.empty((0, 1, 3)), np.full((1, 1, 3), np.nan)])
def test_invalid_image_arrays_fail_clearly(image):
    with pytest.raises(ValueError):
        to_rgb_array(image)


@pytest.mark.parametrize("options", [{"every": np.nan}, {"max_frames": 0}, {"max_frames": -1}])
def test_invalid_video_parameters_rejected_before_opening(tmp_path, options):
    with pytest.raises(ValueError):
        list(sample_video_frames(tmp_path / "missing.mp4", **options))


def test_video_frame_names_are_unique_at_high_sampling_rates(monkeypatch, scene):
    monkeypatch.setattr(
        "simcitynet.embedder.sample_video_frames",
        lambda *_: iter([(0.0, scene), (1 / 30, scene), (2 / 30, scene)]),
    )
    emb = SimCityNet(blocks=["color"]).embed_video("clip.mp4", every=1 / 30)
    assert len(emb) == len(set(emb.names)) == 3


def test_keep_scenes_false_releases_previews_during_iteration(monkeypatch, scene):
    import gc
    import weakref

    net = SimCityNet(blocks=["color"])
    analyze = net.analyze
    references = []

    def checked_analyze(image, name):
        gc.collect()
        assert sum(ref() is not None for ref in references) <= 1
        result = analyze(image, name)
        references.append(weakref.ref(result))
        return result

    monkeypatch.setattr(net, "analyze", checked_analyze)
    emb = net.embed([scene] * 5, keep_scenes=False)
    assert emb.scenes is None


def test_emd_is_invariant_to_palette_permutation_and_weight_scaling():
    colors = np.array([[255, 0, 0], [0, 100, 0], [0, 0, 80]])
    weights = np.array([0.2, 0.5, 0.3])
    permutation = [2, 0, 1]
    assert color_emd(
        colors, weights, colors[permutation], weights[permutation] * 100
    ) == pytest.approx(0)


@pytest.mark.parametrize(
    "palette",
    [
        ([[np.nan, 0, 0]], [1]),
        ([[256, 0, 0]], [1]),
        ([[0, 0, 0]], [np.inf]),
        ([[0, 0, 0]], [0]),
        ([[0, 0, 0]], [-1]),
    ],
)
def test_emd_validates_even_a_single_palette(palette):
    with pytest.raises(ValueError):
        color_emd_matrix([palette])


def test_nearest_does_not_allocate_pairwise_matrix(fake_net, scenes, monkeypatch):
    emb = fake_net.embed(scenes)
    expected = emb.similarity().iloc[:, 0].iloc[1:].sort_values(ascending=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Nearest must not allocate the quadratic pairwise matrix")

    monkeypatch.setattr(emb, "similarity", forbidden)
    pd.testing.assert_series_equal(emb.nearest(0, k=2), expected)


def test_video_sampling_does_not_accumulate_fractional_stride_error(video):
    times = [time for time, _ in sample_video_frames(video, every=0.25)]
    np.testing.assert_allclose(times, [0, 0.3, 0.5, 0.8, 1, 1.3, 1.5, 1.8, 2, 2.3])


def test_cli_repeated_video_inputs_get_unique_ids(video, fake_net, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from simcitynet.cli import app

    monkeypatch.setattr("simcitynet.cli.SimCityNet", lambda *args, **kwargs: fake_net)
    target = tmp_path / "videos.csv"
    result = CliRunner().invoke(app, ["embed", str(video), str(video), "-o", str(target)])
    assert result.exit_code == 0, result.output
    emb = Embeddings.load(target)
    assert len(emb) == len(set(emb.names)) == 6
    assert emb.provenance["inputs"] == [str(video), str(video)]


def test_singleton_depth_adapter_preserves_both_spatial_axes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("ultralytics")
    from simcitynet.backends.huggingface import DPTDepthEstimator
    from tests.test_adapters import _tiny_dpt

    adapter = DPTDepthEstimator(str(_tiny_dpt(tmp_path / "depth")))
    assert adapter.estimate(np.zeros((1, 8, 3), dtype=np.uint8)).shape == (1, 8)
