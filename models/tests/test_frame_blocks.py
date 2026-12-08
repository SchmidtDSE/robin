"""The shared reader: each window's frames at the file's rate, and one block of windows
decoded and mixed down."""

import numpy as np
import pytest
import soundfile

from robin_models._adapter_support.frame_blocks import (
    get_window_span,
    is_silent_window,
    read_frame_block,
)

SECONDS = 10


def write_frames(tmp_path, frames: np.ndarray, rate: int):
    """Write float32 frames, one column for each channel, so that they read back exactly."""
    path = tmp_path / f"audio-{rate}-{frames.shape[1]}.wav"
    soundfile.write(path, frames, rate, subtype="FLOAT")
    return path


def get_noise(rate: int, channels: int) -> np.ndarray:
    noise = np.random.default_rng(channels).uniform(-1, 1, (SECONDS * rate, channels))
    return noise.astype(np.float32)


def test_a_window_inside_the_file_gets_its_frames():
    span = get_window_span(1.0, 2.0, 100, 500)
    assert (span.first, span.count, span.cut_short) == (100, 100, False)


def test_a_last_window_cut_short_by_the_file_counts_the_frames_that_remain():
    span = get_window_span(4.5, 5.5, 100, 500)
    assert (span.first, span.count, span.cut_short) == (450, 50, True)


def test_a_start_that_is_not_exact_in_binary_gets_the_nearest_frame():
    # 0.7 * 44100 is 30869.999... in floating point.
    span = get_window_span(0.7, 5.7, 44100, 10 * 44100)
    assert (span.first, span.count) == (30870, 220500)


@pytest.mark.parametrize("rate", [100, 44100])
@pytest.mark.parametrize(
    ("bounds", "first_second", "last_second"),
    [
        ([(3.0, 4.0), (4.0, 5.0)], 2, 6),
        # At the file's start, the margin stops at frame 0.
        ([(0.0, 1.0), (1.0, 2.0)], 0, 3),
        # At the file's end, the frames stop at the last frame.
        ([(8.0, 9.0), (9.0, 10.0)], 7, 10),
    ],
)
def test_a_block_reads_a_margin_each_side_cut_at_the_files_ends(
    tmp_path, rate, bounds, first_second, last_second
):
    frames = get_noise(rate, 1)
    with soundfile.SoundFile(write_frames(tmp_path, frames, rate)) as audio:
        block = read_frame_block(audio, bounds, "mean", margin_seconds=1)
    assert block.first == first_second * rate
    assert block.rate == rate
    np.testing.assert_array_equal(
        block.frames, frames[first_second * rate : last_second * rate, 0]
    )


def test_mean_mixes_several_channels_down_to_their_float32_mean(tmp_path):
    # Three channels: for two, a float64 mean rounds to the same float32 values.
    frames = get_noise(100, 3)
    with soundfile.SoundFile(write_frames(tmp_path, frames, 100)) as audio:
        block = read_frame_block(audio, [(0.0, 10.0)], "mean", margin_seconds=0)
    assert block.frames.dtype == np.float32
    np.testing.assert_array_equal(block.frames, np.mean(frames, axis=1, dtype=np.float32))


def test_mean_keeps_one_channel_bit_for_bit(tmp_path):
    frames = get_noise(100, 1)
    with soundfile.SoundFile(write_frames(tmp_path, frames, 100)) as audio:
        block = read_frame_block(audio, [(0.0, 10.0)], "mean", margin_seconds=0)
    assert block.frames.dtype == np.float32
    assert block.frames.tobytes() == frames[:, 0].tobytes()


def test_first_keeps_the_first_channel_decoded_as_contiguous_float64(tmp_path):
    # 32-bit integer samples: decoded as float32, they would lose their low bits.
    path = tmp_path / "audio.wav"
    noise = np.random.default_rng(0).uniform(-1, 1, (SECONDS * 100, 2))
    soundfile.write(path, noise, 100, subtype="PCM_32")
    expected, _ = soundfile.read(path, dtype="float64", always_2d=True)
    with soundfile.SoundFile(path) as audio:
        block = read_frame_block(audio, [(0.0, 10.0)], "first", margin_seconds=0)
    assert block.frames.flags.c_contiguous
    np.testing.assert_array_equal(block.frames, expected[:, 0])


def test_overlapping_windows_each_get_their_own_frames(tmp_path):
    frames = get_noise(100, 1)
    bounds = [(1.0, 3.0), (2.0, 4.0), (3.0, 5.0)]
    with soundfile.SoundFile(write_frames(tmp_path, frames, 100)) as audio:
        block = read_frame_block(audio, bounds, "mean", margin_seconds=1)
    for span, (start, end) in zip(block.windows, bounds, strict=True):
        np.testing.assert_array_equal(
            block.get_window_frames(span), frames[round(start * 100) : round(end * 100), 0]
        )


ZEROS = np.zeros(100, dtype=np.float32)
LEVEL = np.full(100, 0.1, dtype=np.float32)
CHANGED = LEVEL.copy()
CHANGED[50] = np.float32(0.1 + 1 / 32768)


@pytest.mark.parametrize(
    ("frames", "cut_short", "silent"),
    [
        (ZEROS, False, True),
        (LEVEL, False, True),
        (CHANGED, False, False),
        # A window cut short is padded with zeros, so it is silent only if it is all 0.
        (ZEROS[:30], True, True),
        (LEVEL[:30], True, False),
        # A window with no frames is all padding.
        (ZEROS[:0], True, True),
    ],
    ids=["zeros", "level", "one_changed", "cut_short_zeros", "cut_short_level", "no_frames"],
)
def test_a_window_is_silent_when_its_frames_are_all_equal(frames, cut_short, silent):
    assert is_silent_window(frames, cut_short) is silent
