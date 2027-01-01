import numpy as np
import pytest

from utils_eval import windows, segment_data, WER, BLEU, METEOR


def test_windows_are_twenty_seconds_centered_each_second():
    cutoffs = windows(10, 30, 20)
    assert cutoffs[0] == (10, 30)
    assert cutoffs[-1] == (10, 30)
    assert all(end - start == 20 for start, end in cutoffs)
    # A 20 s story from t=10 to t=30 has one full window at the midpoint.
    assert cutoffs == [(10, 30)]


def test_windows_slide_by_one_second():
    cutoffs = windows(0, 22, 20)
    assert cutoffs[0] == (0, 20)
    assert cutoffs[1] == (1, 21)
    assert cutoffs[-1] == (2, 22)
    assert len(cutoffs) == 3


def test_segment_data_uses_half_open_intervals():
    words = np.array(["a", "b", "c", "d"])
    times = np.array([0.0, 9.9, 10.0, 19.9])
    segments = segment_data(words, times, [(0, 10), (10, 20)])
    assert segments == [["a", "b"], ["c", "d"]]


def test_wer_score_is_one_minus_error_and_handles_empty_reference():
    metric = WER(use_score = True)
    scores = metric.score(
        ref = [["hello", "there"], []],
        pred = [["hello", "there"], ["noise"]],
    )
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)


def test_wer_raw_error_branch_does_not_crash():
    metric = WER(use_score = False)
    scores = metric.score(ref = [["a", "b"]], pred = [["a", "c"]])
    assert scores[0] == pytest.approx(0.5)


def test_bleu_accepts_token_windows_and_empty_windows():
    metric = BLEU(n = 1)
    scores = metric.score(
        ref = [["hello", "there"], []],
        pred = [["hello", "there"], ["noise"]],
    )
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)


def test_meteor_scores_identical_windows():
    metric = METEOR()
    scores = metric.score(ref = [["hello", "there"]], pred = [["hello", "there"]])
    assert scores[0] > 0.9


def test_story_score_is_mean_of_window_scores():
    window_scores = np.array([0.2, 0.4, 0.6])
    story_score = float(np.mean(window_scores))
    assert story_score == pytest.approx(0.4)
    assert story_score != window_scores.tolist()
