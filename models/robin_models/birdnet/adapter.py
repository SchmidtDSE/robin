"""The BirdNET v2.4 adapter. Importing this module loads TensorFlow."""

from collections.abc import Iterator, Mapping

from pydantic import PositiveInt
from robin_contracts.cards import AudioGeometry, ModelCard, RunnerResampled
from robin_contracts.inputs import AudioClip, Input
from robin_contracts.protocols import JsonScalar, Log, ModelContext
from robin_contracts.records import WindowOutput
from robin_contracts.specs import recipe
from robin_models._adapter_support.adapter_setup import (
    explain_a_missing_runtime,
    get_resources,
    get_tf_device,
    refuse_a_card_the_model_does_not_follow,
    require_roles,
)

OWNER = "model birdnet/v2p4"
_RUNTIME_MODULES = ("numpy", "scipy", "soundfile", "tensorflow")

with explain_a_missing_runtime(OWNER, "birdnet", _RUNTIME_MODULES):
    import numpy as np
    import soundfile  # noqa: F401  The shared reader needs it; imported here to name the extra.
    from scipy.signal import resample
    import tensorflow as tf

from robin_models._adapter_support.audio_windows import (
    drop_padded_rows,
    get_window_outputs,
    refuse_unusable_logits,
    run_windows,
)
from robin_models._adapter_support.batch_pipeline import Bounds, WindowResources
from robin_models._adapter_support.frame_blocks import FrameBlock
from robin_models._adapter_support.saved_model import (
    create_saved_model_folder,
    get_signature,
    require_input,
    require_output,
)
from robin_models.registration import SAVED_MODEL_LAYOUT

SIGNATURE = "embeddings"

# The SavedModel's last layer, which turns an embedding into logits.
CLASSIFIER_KERNEL = "CLASS_DENSE_LAYER/kernel:0"
CLASSIFIER_BIAS = "CLASS_DENSE_LAYER/bias:0"

# What BirdNET does whatever its card says. The SavedModel takes 3 seconds of mono audio
# at 48 kHz, mixed down by channel mean, resampled per window with SciPy's FFT resampler
# and zero-padded at the end; it scores every class, and emits 1,024 float32 embeddings.
BEHAVIOUR = {
    "window_duration": 3.0,
    "sample_rate": 48000,
    "audio": AudioGeometry(
        downmix="mean",
        resampler=RunnerResampled(algorithm="scipy_fft_per_window"),
        pad="centre_crop_end_pad",
    ),
    "score_domain": "sigmoid",
    "min_detection_threshold": 0.0,
    "spectrogram_shape": None,
    "can_emit_embeddings": True,
    "embedding_dim": 1024,
    "embedding_dtype": "float32",
    "backend": "pb-fp32",
}


class _Resources(WindowResources):
    batch_size: PositiveInt = 32


def build(context: ModelContext) -> "BirdnetModel":
    """Check the card, resources and files, load the SavedModel, and return the model."""
    card = context.card
    refuse_a_card_the_model_does_not_follow(card, BEHAVIOUR, OWNER)
    resources = get_resources(_Resources, context.resources, OWNER)
    device = get_tf_device(resources.device, tf, OWNER)
    require_roles(context.files, SAVED_MODEL_LAYOUT, OWNER)
    folder = create_saved_model_folder(context.files, context.scratch_dir, "birdnet-savedmodel-")
    with tf.device(device):
        loaded = tf.saved_model.load(str(folder))
    embeddings = get_signature(loaded, SIGNATURE, OWNER)
    require_input(embeddings, SIGNATURE, round(card.window_duration * card.sample_rate), OWNER)
    require_output(embeddings, SIGNATURE, "embeddings", card.embedding_dim, OWNER)
    labels = kernel = bias = None
    if context.registry is not None and context.emit_scores:
        kernel, bias = _get_classifier_layer(
            loaded, card.embedding_dim, len(context.registry.entries)
        )
        labels = tuple(entry.label for entry in context.registry.entries)
    return BirdnetModel(
        card=card,
        settings=context.settings,
        resources=resources,
        labels=labels,
        loaded=loaded,
        device=device,
        embeddings=embeddings,
        kernel=kernel,
        bias=bias,
        emit_embeddings=context.emit_embeddings,
        log=context.log,
    )


def _get_classifier_layer(loaded, embedding_dim: int, labels: int) -> tuple[object, object]:
    """The kernel and bias of the layer that turns an embedding into one logit per label."""
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError(
            f"{OWNER} needs the loaded SavedModel to have the attribute 'model', "
            "which holds its classifier layer"
        )
    variables = {variable.name: variable for variable in model.variables}
    kernel = _require_variable(variables, CLASSIFIER_KERNEL, [embedding_dim, labels])
    bias = _require_variable(variables, CLASSIFIER_BIAS, [labels])
    return kernel, bias


def _require_variable(variables: Mapping[str, object], name: str, shape: list[int]) -> object:
    if name not in variables:
        raise ValueError(
            f"{OWNER} needs the SavedModel variable {name!r}, and found none"
        )
    found = variables[name].shape.as_list()
    if found != shape:
        raise ValueError(
            f"{OWNER} needs the SavedModel variable {name!r} to have shape {shape}, "
            f"and it is {found}"
        )
    return variables[name]


class BirdnetModel:
    """BirdNET and its loaded SavedModel, run over one recording at a time."""

    def __init__(
        self,
        *,
        card: ModelCard,
        settings: Mapping[str, JsonScalar],
        resources: WindowResources,
        labels: tuple[str, ...] | None,
        loaded: object,
        device: str,
        embeddings: object,
        kernel: object | None,
        bias: object | None,
        emit_embeddings: bool,
        log: Log,
    ) -> None:
        audio = recipe(card, settings).audio
        self._geometry = audio.geometry
        self._downmix = audio.downmix
        self._rate = card.sample_rate
        self._width = round(card.window_duration * card.sample_rate)
        self._resources = resources
        self._labels = labels
        # Kept so the signature's variables stay loaded.
        self._loaded = loaded
        self._device = device
        self._embeddings = embeddings
        self._kernel = kernel
        self._bias = bias
        self._emit_embeddings = emit_embeddings
        self._log = log

    def run(self, input: Input) -> Iterator[WindowOutput]:
        """Read and score the recording a batch at a time, yielding each window in order."""
        if not isinstance(input, AudioClip):
            raise TypeError(f"{OWNER} runs on audio, got a {type(input).__name__}")
        return run_windows(
            input.path,
            geometry=self._geometry,
            width=self._width,
            resources=self._resources,
            downmix=self._downmix,
            make_rows=self._make_rows,
            run_batch=self._run_batch,
            log=self._log,
            owner=OWNER,
        )

    def _make_rows(self, block: FrameBlock) -> list["np.ndarray"]:
        """Return each window cut from its block and resampled, and refuse a window longer
        than the network takes.

        Each window is resampled on its own, as birdnet 0.2.12 does, so the block changes
        only how the audio is decoded. The block is mixed down by channel mean, as birdnet
        0.2.12's convert_to_mono does, frame by frame, so each window gets the same samples
        as it would mixed down alone.
        """
        rows = []
        for span in block.windows:
            window = block.get_window_frames(span)
            window = _resample_window(window, block.rate, self._rate, span.start)
            if len(window) > self._width:
                raise ValueError(
                    f"{OWNER} read {len(window)} samples for the window at {span.start} s, "
                    f"more than the {self._width} it takes"
                )
            rows.append(window)
        return rows

    def _infer(self, batch: "np.ndarray") -> tuple["np.ndarray | None", "np.ndarray | None"]:
        """The batch's logits when there are labels, and its embeddings when asked for."""
        logits = None
        with tf.device(self._device):
            tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
            embeddings = self._embeddings(inputs=tensor)["embeddings"]
            if self._labels is not None:
                # The scores are the model's classifier layer on the embedding, so one pass
                # gives both.
                logits = (tf.matmul(embeddings, self._kernel) + self._bias).numpy()
        embeddings = embeddings.numpy() if self._emit_embeddings else None
        return logits, embeddings

    def _run_batch(self, bounds: Bounds, batch: "np.ndarray") -> Iterator[WindowOutput]:
        """Score one batch of padded rows, and make one output for each window."""
        logits, embeddings = self._infer(batch)
        logits = drop_padded_rows(logits, batch, bounds, "logits", OWNER)
        embeddings = drop_padded_rows(embeddings, batch, bounds, "embeddings", OWNER)
        scores = None
        if logits is not None:
            # Checked before the sigmoid's clip, which would turn +inf into a confident score.
            refuse_unusable_logits(logits, bounds, self._labels, OWNER)
            scores = get_sigmoid(logits)
        return get_window_outputs(bounds, scores, embeddings)

    def after_recording(self) -> None:
        """Nothing to do: a recording leaves no files behind, and the model stays loaded."""

    def clean_up(self) -> None:
        """Release the loaded SavedModel, its signature and its classifier layer."""
        self._loaded = self._embeddings = self._kernel = self._bias = None


def _resample_window(
    window: "np.ndarray", rate: int, target_rate: int, start: float
) -> "np.ndarray":
    """The window at the model's rate, as birdnet 0.2.12's resample_array_by_sr."""
    if rate == target_rate:
        return window
    target = round(len(window) / rate * target_rate)
    if target == 0:
        raise ValueError(
            f"{OWNER} cannot resample the window at {start} s: its {len(window)} "
            f"frames at {rate} Hz resample to {target} samples at {target_rate} Hz"
        )
    return resample(window, target)


def get_sigmoid(logits: "np.ndarray") -> "np.ndarray":
    """Scores from logits, computed in float32 as birdnet 0.2.12's flat_sigmoid_logaddexp_fast
    is with its default sensitivity: logits are clipped to -15..15 first."""
    y = -np.clip(np.asarray(logits, dtype=np.float32), -15.0, 15.0)
    e = np.exp(-np.abs(y), dtype=np.float32)
    return np.where(y >= 0, e / (1 + e), 1 / (1 + e))
