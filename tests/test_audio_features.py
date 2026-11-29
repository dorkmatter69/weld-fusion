"""audio-stats-v1 feature set, on synthetic signals only."""

import numpy as np
import pytest

from weldfusion import audio_features as af

SR = 16000


def _tone(hz, seconds=4.0, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * hz * t)


def test_shapes_match_names():
    frames, centres = af.frame_features(_tone(440), SR)
    assert frames.shape[1] == af.N_MELS + len(af.SCALARS) and frames.shape[0] == centres.size
    assert af.window_features(frames, centres, 0, SR).shape == (len(af.window_feature_names()),)
    assert af.weld_features(frames, centres, [(0, 2 * SR)], SR).shape == (len(af.weld_feature_names()),)
    assert len(set(af.weld_feature_names())) == len(af.weld_feature_names())


def test_mel_filters_cover_the_spectrum_and_sum_to_one():
    bank = af.mel_filterbank(SR)
    assert bank.shape == (af.N_MELS, af.FRAME // 2 + 1)
    assert np.allclose(bank.sum(1), 1.0)


def test_centroid_and_band_follow_the_tone():
    lo, _ = af.frame_features(_tone(300), SR)
    hi, _ = af.frame_features(_tone(3000), SR)
    names = af.window_feature_names()
    c = af.N_MELS  # column of log_rms; centroid follows it
    assert np.median(hi[:, c + 1]) > 5 * np.median(lo[:, c + 1])
    assert np.argmax(hi[:, :af.N_MELS].mean(0)) > np.argmax(lo[:, :af.N_MELS].mean(0))
    assert "centroid_hz__mean" in names


def test_louder_signal_has_higher_log_rms():
    quiet, _ = af.frame_features(_tone(440, amp=0.01), SR)
    loud, _ = af.frame_features(_tone(440, amp=0.5), SR)
    assert loud[:, af.N_MELS].mean() - quiet[:, af.N_MELS].mean() == pytest.approx(np.log10(50), abs=0.05)


def test_noise_is_flatter_than_a_tone():
    noise, _ = af.frame_features(np.random.default_rng(0).normal(0, 0.1, 4 * SR), SR)
    tone, _ = af.frame_features(_tone(440), SR)
    assert np.median(noise[:, af.N_MELS + 2]) > 10 * np.median(tone[:, af.N_MELS + 2])


def test_windows_use_only_frames_centred_inside_them():
    x = np.concatenate([_tone(440, 2, amp=0.01), _tone(440, 2, amp=0.5)])
    frames, centres = af.frame_features(x, SR)
    quiet = af.window_features(frames, centres, 0, SR)
    loud = af.window_features(frames, centres, 3 * SR, 4 * SR)
    i = af.window_feature_names().index("log_rms__mean")
    assert loud[i] > quiet[i] + 1.0
    assert np.isnan(af.window_features(frames, centres, 10 * SR, 11 * SR)).all()


def test_modulation_band_finds_a_6hz_loudness_flicker():
    t = np.arange(8 * SR) / SR
    x = (1 + 0.8 * np.sin(2 * np.pi * 6 * t)) * np.random.default_rng(1).normal(0, 0.1, t.size)
    frames, centres = af.frame_features(x, SR)
    v = af.weld_features(frames, centres, [(0, x.size)], SR)
    names = af.weld_feature_names()
    bands = [v[names.index(f"rms_mod_{lo:g}_{hi:g}hz_rel")] for lo, hi in af.MOD_BANDS_HZ]
    assert int(np.argmax(bands)) == 2  # 5-10 Hz


def test_short_or_empty_arcs_give_nan_not_errors():
    frames, centres = af.frame_features(_tone(440, 1), SR)
    v = af.weld_features(frames, centres, [], SR)
    assert np.isnan(v[:-1]).all() and v[-1] == 0
    assert af.frame_features(np.zeros(100), SR)[0].shape[0] == 0
