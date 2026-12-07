"""The shared reader of the window loop: it decodes a block of windows at the file's rate
and mixes it down. It also gives each window its first frame and frame count.

Importing this module loads NumPy and soundfile, but no ML runtime.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class WindowSpan:
    """A window's bounds in seconds, and its frames at the file's rate.

    `first` is the window's first frame in the file, and `count` is its number of frames.
    The count is smaller than the window when the file ends first.
    """

    start: float
    end: float
    first: int
    count: int


@dataclass(frozen=True)
class FrameBlock:
    """The mixed-down frames of a block of windows, with a margin each side.

    `frames[0]` is frame `first` of the file, after the margin is cut at the file's start.
    `rate` is the file's sample rate. `windows` holds the block's windows in order.
    """

    frames: np.ndarray
    first: int
    rate: int
    windows: tuple[WindowSpan, ...]

    def get_window_frames(self, span: WindowSpan) -> np.ndarray:
        """Return the window's own frames from the block."""
        at = span.first - self.first
        return self.frames[at : at + span.count]


def get_window_span(start: float, end: float, rate: int, file_frames: int) -> WindowSpan:
    """Return the window's first frame and frame count at `rate`.

    The count comes from the window's length, not from its end, because rounding both
    ends can give one frame too many or too few.
    """
    first = round(start * rate)
    count = min(round((end - start) * rate), file_frames - first)
    return WindowSpan(start=start, end=end, first=first, count=count)


def read_frame_block(
    audio: sf.SoundFile,
    bounds: Sequence[tuple[float, float]],
    downmix: Literal["mean", "first"],
    margin_seconds: int,
) -> FrameBlock:
    """Decode the frames of every window in `bounds` at once, and mix them down.

    The block also holds `margin_seconds` of frames each side of its windows, cut at the
    file's start and end. `downmix` is the card's value: "mean" decodes float32 and takes
    the mean of the channels in float32; "first" decodes float64 and keeps the first
    channel.
    """
    rate, file_frames = audio.samplerate, audio.frames
    windows = tuple(get_window_span(start, end, rate, file_frames) for start, end in bounds)
    margin = margin_seconds * rate
    first = max(windows[0].first - margin, 0)
    last = min(max(span.first + span.count for span in windows) + margin, file_frames)
    audio.seek(first)
    dtype = "float32" if downmix == "mean" else "float64"
    decoded = audio.read(last - first, dtype=dtype, always_2d=True)
    return FrameBlock(
        frames=_mix_down(decoded, downmix), first=first, rate=rate, windows=windows
    )


def _mix_down(frames: np.ndarray, downmix: Literal["mean", "first"]) -> np.ndarray:
    """Return the frames as one channel, by the card's `downmix`."""
    if downmix == "first":
        return np.ascontiguousarray(frames[:, 0])
    if frames.shape[1] == 1:
        return frames[:, 0]
    return np.mean(frames, axis=1, dtype=np.float32)
