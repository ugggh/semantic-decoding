import numpy as np
import torch

import config
from run_decoder import gpt_checkpoint_for, word_rate_voxels_for
from Decoder import Decoder, Hypothesis


def test_movie_experiment_uses_speech_word_rate_model():
    assert word_rate_voxels_for("perceived_movie") == "speech"
    assert word_rate_voxels_for("imagined_speech") == "speech"
    assert word_rate_voxels_for("perceived_speech") == "auditory"
    assert word_rate_voxels_for("perceived_multispeaker") == "auditory"
    # The old plural spelling is not an experiment name in this dataset.
    assert word_rate_voxels_for("perceived_movies") == "auditory"


def test_imagined_speech_uses_imagined_checkpoint():
    assert gpt_checkpoint_for("imagined_speech") == "imagined"
    assert gpt_checkpoint_for("perceived_movie") == "perceived"


def test_device_defaults_to_cuda_request_and_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert config.resolve_device("cuda") == "cpu"
    assert config.resolve_device("auto") == "cpu"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert config.resolve_device("cuda") == "mps"
    assert config.resolve_device("mps") == "mps"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert config.resolve_device("cuda") == "cuda"
    assert config.resolve_device(None) == "cuda"


def test_explicit_cpu_stays_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert config.resolve_device("cpu") == "cpu"


def test_decoder_first_difference_with_shared_prefix():
    decoder = Decoder(np.array([0.0, 1.0, 2.0]), beam_width = 2)
    left = Hypothesis()
    left.words = ["i", "saw", "a"]
    right = Hypothesis()
    right.words = ["i", "saw", "the"]
    decoder.beam = [left, right]
    assert decoder.first_difference() == 2


def test_encoding_model_word_stats_roundtrip(tmp_path):
    path = tmp_path / "encoding_model_perceived.npz"
    word_stats = np.array((np.zeros(3), np.ones(3)))
    np.savez(path, word_stats = word_stats, stories = np.array(["story"]))
    loaded = np.load(path, allow_pickle = True)
    assert loaded["word_stats"][0].shape == (3,)
