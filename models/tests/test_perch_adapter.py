"""Perch v1p8: its bundled card and registry, and the adapter against a fake TensorFlow."""

import contextlib
import csv
import gc
import hashlib
import importlib
import math
import os
import sys
import types
import warnings
import weakref
from collections import Counter
from importlib.resources import as_file, files

import numpy as np
import pyarrow as pa
import pytest
import scipy.signal
import soundfile

import robin_models.perch
from robin_models._adapter_support import audio_windows
from robin_adapters.storage.local.adapter import LocalArtifactWriter
from robin_adapters.storage.local.adapter import LocalFileProvider
from robin_contracts.cards import ModelCard, model_ref, read_card
from robin_contracts.inputs import AudioClip, Embeddings
from robin_contracts.layout import artifact_path
from robin_contracts.output_contracts import EmbeddingsRequest, ScoresRequest
from robin_contracts.protocols import Model, ModelContext
from robin_contracts.results import InferenceCompleted
from robin_contracts.work import AudioInput, InferenceWork, PinnedFile, PinnedModel, RecordingRef
from robin_inference_engine.artifacts.embeddings import read_embeddings
from robin_inference_engine.artifacts.scores import read_scores
from robin_inference_engine.engine import run_work
from robin_inference_engine.load_registry import load_registry

RESOURCES = files("robin_models.perch") / "resources"

with as_file(RESOURCES / "card.yaml") as _path:
    CARD = read_card(_path)
with as_file(RESOURCES / "taxa_registry.csv") as _path:
    REGISTRY = load_registry(_path)
    with _path.open(newline="", encoding="utf-8") as _file:
        REGISTRY_ROWS = list(csv.DictReader(_file))

REGISTRY_SHA256 = "ca28f370cb5924af9966fee9fcd0a12d57632bba85a01a3f5908f9011ef99fd9"


def test_the_card_states_every_field():
    assert CARD.model_dump() == {
        "model_name": "perch",
        "model_version": "v1p8",
        "runtime": "tensorflow",
        "window_duration": 5.0,
        "sample_rate": 32000,
        "min_detection_threshold": 0.0,
        "score_domain": "sigmoid",
        "taxa_registry_digest": "sha256:" + REGISTRY_SHA256,
        "spectrogram_shape": None,
        "audio": {
            "downmix": "mean",
            "resampler": {"by": "runner", "algorithm": "scipy_polyphase_with_context"},
            "pad": "centre_crop_end_pad",
        },
        "backend": "pb-fp32",
        "dtype": "float32",
        "inference_params": ({"name": "window_overlap", "type": "float"},),
        "can_emit_embeddings": True,
        "embedding_dim": 1280,
        "embedding_dtype": "float32",
    }


def test_the_card_reads_as_perch_v1p8():
    assert model_ref(CARD).id == "perch/v1p8"


def test_the_card_names_the_bundled_registry_by_its_digest():
    digest = hashlib.sha256((RESOURCES / "taxa_registry.csv").read_bytes()).hexdigest()

    assert digest == REGISTRY_SHA256
    assert CARD.taxa_registry_digest == "sha256:" + digest


def test_the_registry_loads_with_10932_entries_taxa_and_unresolved():
    kinds = Counter(entry.label_kind for entry in REGISTRY.entries)

    assert len(REGISTRY.entries) == 10932
    assert kinds == {"taxon": 10917, "unresolved": 15}


def test_every_rows_label_kind_follows_from_its_kind():
    for row in REGISTRY_ROWS:
        expected = "unresolved" if row["kind"] == "unresolved" else "taxon"
        assert row["label_kind"] == expected, row


def test_the_unresolved_classes_are_the_fifteen_with_no_key():
    unresolved = [entry for entry in REGISTRY.entries if entry.label_kind == "unresolved"]

    assert [(e.class_index, e.label, e.scientific_name) for e in unresolved] == [
        (1590, "braeme2", "Riccordia bracei bracei"),
        (1591, "braeme3", "Riccordia bracei elegans"),
        (3468, "fotdro4", "Dicrurus divaricatus"),
        (3641, "gnfhum2", "Leucolia viridifrons wagneri"),
        (3700, "goftyr4", "Zimmerius viridiflavus flavidifrons"),
        (3721, "gollor1", "Glossoptila goldiei"),
        (5545, "masyel3", "Geothlypis semiflava chiriquensis"),
        (7108, "rebwoo4", "Hylexetastes uniformis brigidai"),
        (7178, "reepar3", "Calamornis heudei"),
        (8941, "stisha2", "Leucocarbo chalconotus stewarti"),
        (9377, "thbvir2", "Vireo pallens approximans"),
        (9683, "vemdro1", "Dicrurus atactus"),
        (9684, "vemdro5", "Dicrurus atactus"),
        (9702, "verfly8", "Pyrocephalus nanus dubius"),
        (9934, "wetsab3", "Pampa curvipennis pampa"),
    ]
    for entry in unresolved:
        assert entry.gbif_taxon_key is None


def test_every_taxon_has_a_scientific_name_and_a_gbif_key():
    for entry in REGISTRY.entries:
        if entry.label_kind == "taxon":
            assert entry.scientific_name, entry
            assert entry.gbif_taxon_key is not None, entry


# The adapter, against a fake TensorFlow.

ADAPTER = "robin_models.perch.adapter"
LABELS = tuple(entry.label for entry in REGISTRY.entries)
AUDIO = CARD.audio.model_dump()
WINDOW = 160_000
CPU = "/CPU:0"

# The real signature's outputs and their shapes. The real model lists them in an order that
# differs between TensorFlow versions.
OUTPUT_SHAPES = {
    "embedding": [None, 1280],
    "label": [None, 10932],
    "genus": [None, 2333],
    "family": [None, 249],
    "order": [None, 41],
    "frontend": [None, 500, 160],
}
# The order the fake returns them in, which is not the order the adapter reads them.
RETURNED_ORDER = ("order", "frontend", "label", "genus", "embedding", "family")


class FakeSpec:
    """A tensor spec: only its shape, as a list."""

    def __init__(self, shape: list) -> None:
        self.shape = types.SimpleNamespace(as_list=lambda: list(shape))


class FakeTensor:
    """A returned output. Reading its values is recorded by name."""

    def __init__(self, runtime: "FakeTensorFlow", name: str, values: np.ndarray) -> None:
        self._runtime = runtime
        self._name = name
        self._values = values

    def numpy(self) -> np.ndarray:
        self._runtime.read.append(self._name)
        return np.array(self._values, dtype=np.float32, copy=True)


class FakeSignature:
    """One SavedModel signature. It refers to the runtime, never to the loaded object."""

    def __init__(self, runtime: "FakeTensorFlow", name: str) -> None:
        self._runtime = runtime
        self._name = name
        self.structured_input_signature = (
            (),
            {name: FakeSpec(shape) for name, shape in runtime.inputs.items()},
        )
        self.structured_outputs = {
            name: FakeSpec(shape) for name, shape in runtime.output_shapes.items()
        }

    def __call__(self, *, inputs):
        runtime = self._runtime
        call = types.SimpleNamespace(
            signature=self._name,
            given=inputs,
            values=np.array(inputs, copy=True),
            device=runtime.device,
            returned=None,
        )
        runtime.calls.append(call)
        if runtime.call_error is not None:
            raise runtime.call_error
        batch = np.asarray(inputs)
        values = {
            "embedding": runtime.embedding(batch),
            "label": runtime.logits(batch),
        }
        returned = {}
        for name in RETURNED_ORDER:
            if name not in runtime.output_shapes:
                continue
            if name not in values:
                # Never read as scores or embeddings: NaN would fail a test that did.
                shape = [len(batch), *runtime.output_shapes[name][1:]]
                values[name] = np.full(shape, np.nan, dtype=np.float32)
            returned[name] = FakeTensor(runtime, name, np.asarray(values[name], np.float32))
        call.returned = returned
        return returned


class FakeLoaded:
    """What `tf.saved_model.load` returns: its signatures."""

    def __init__(self, signatures: dict) -> None:
        self.signatures = signatures


class FakeTensorFlow:
    """Records what the adapter asked of TensorFlow, and fails where told to."""

    def __init__(self) -> None:
        self.device = None
        self.gpus: list[str] = []
        self.converted: list = []
        self.loads: list = []
        self.load_error: Exception | None = None
        self.loaded: list[weakref.ref] = []
        self.call_error: Exception | None = None
        self.calls: list = []
        self.read: list[str] = []
        self.signature_names = ["serving_default", "infer_tf"]
        self.inputs = {"inputs": [None, WINDOW]}
        self.output_shapes = {name: list(shape) for name, shape in OUTPUT_SHAPES.items()}
        self.embedding = fake_embeddings
        self.logits = fake_logits

    def module(self) -> types.ModuleType:
        tf = types.ModuleType("tensorflow")
        tf.float32 = "float32"
        tf.device = self.on_device
        tf.config = types.SimpleNamespace(list_physical_devices=self.list_physical_devices)
        tf.convert_to_tensor = self.convert_to_tensor
        tf.saved_model = types.SimpleNamespace(load=self.load)
        return tf

    def list_physical_devices(self, kind: str) -> list[str]:
        return list(self.gpus) if kind == "GPU" else ["CPU:0"]

    @contextlib.contextmanager
    def on_device(self, name: str):
        previous, self.device = self.device, name
        try:
            yield
        finally:
            self.device = previous

    def convert_to_tensor(self, value, dtype):
        self.converted.append(types.SimpleNamespace(value=value, dtype=dtype, device=self.device))
        return value

    def load(self, path):
        folder = os.fspath(path)
        self.loads.append(
            types.SimpleNamespace(path=folder, device=self.device, contents=folder_contents(folder))
        )
        if self.load_error is not None:
            raise self.load_error
        loaded = FakeLoaded({name: FakeSignature(self, name) for name in self.signature_names})
        self.loaded.append(weakref.ref(loaded))
        return loaded

    def serving_calls(self) -> list:
        return [call for call in self.calls if call.signature == "serving_default"]


def folder_contents(folder: str) -> dict[str, tuple[bool, str | None]]:
    """Each file under `folder`: whether it is a symbolic link, and where it points."""
    contents = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            link = os.path.islink(path)
            contents[os.path.relpath(path, folder)] = (link, os.readlink(path) if link else None)
    return contents


# Each label's default logit is a fixed bias, from -40 to 10 in an order unrelated to the
# registry's, plus the window's mean: distinct per label and per window.
LOGIT_BIAS = np.linspace(-40.0, 10.0, 10932)[np.random.default_rng(0).permutation(10932)]


def fake_logits(batch: np.ndarray) -> np.ndarray:
    return (np.float64(batch).mean(axis=1, keepdims=True) + LOGIT_BIAS).astype(np.float32)


def fake_embeddings(batch: np.ndarray) -> np.ndarray:
    """Finite embeddings, distinct per window. Element 0 is the window's mean."""
    offset = np.float64(batch).mean(axis=1, keepdims=True)
    return (np.arange(1280) / 1280 + offset).astype(np.float32)


@pytest.fixture
def runtime(monkeypatch):
    """Import the adapter against a fake TensorFlow, and remove it afterwards."""
    fake = FakeTensorFlow()
    monkeypatch.setitem(sys.modules, "tensorflow", fake.module())
    sys.modules.pop(ADAPTER, None)
    fake.adapter = importlib.import_module(ADAPTER)
    yield fake
    sys.modules.pop(ADAPTER, None)
    if hasattr(robin_models.perch, "adapter"):
        delattr(robin_models.perch, "adapter")


def perch_files(tmp_path) -> dict:
    """Small stand-ins for the pinned files. The fake TensorFlow reads none of them."""
    paths = {
        "saved_model": tmp_path / "saved_model.pb",
        "variables_data": tmp_path / "variables.data-00000-of-00001",
        "variables_index": tmp_path / "variables.index",
    }
    for role, path in paths.items():
        path.write_bytes(role.encode())
    registry = tmp_path / "taxa_registry.csv"
    registry.write_bytes((RESOURCES / "taxa_registry.csv").read_bytes())
    return paths | {"taxa_registry": registry}


def perch_context(tmp_path, **changes) -> ModelContext:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    fields = dict(
        card=CARD,
        registry=REGISTRY,
        settings={},
        resources={},
        scratch_dir=scratch,
        emit_embeddings=False,
    )
    fields.update(changes)
    if "files" not in fields:
        fields["files"] = perch_files(tmp_path)
    return ModelContext(**fields)


def without(files: dict, *roles: str) -> dict:
    return {role: path for role, path in files.items() if role not in roles}


def embeddings_only(tmp_path, **changes) -> ModelContext:
    files = without(perch_files(tmp_path), "taxa_registry")
    return perch_context(tmp_path, files=files, registry=None, **changes)


def changed_card(**changes) -> ModelCard:
    return ModelCard.model_validate(CARD.model_dump() | changes)


def test_a_built_model_satisfies_the_protocol(runtime, tmp_path):
    model = runtime.adapter.build(perch_context(tmp_path))
    assert isinstance(model, Model)


# What Perch does, whatever its card says.


@pytest.mark.parametrize(
    ("field", "changes"),
    [
        pytest.param("window_duration", {"window_duration": 3.0}, id="window_duration"),
        pytest.param("sample_rate", {"sample_rate": 48000}, id="sample_rate"),
        pytest.param("audio", {"audio": {**AUDIO, "downmix": "first"}}, id="downmix"),
        pytest.param(
            "audio",
            {
                "audio": {
                    **AUDIO,
                    "resampler": {"by": "runner", "algorithm": "scipy_fft_per_window"},
                }
            },
            id="resampler",
        ),
        pytest.param("audio", {"audio": {**AUDIO, "pad": "drop"}}, id="pad"),
        pytest.param(
            "score_domain",
            {"score_domain": None, "taxa_registry_digest": None},
            id="score_domain",
        ),
        pytest.param(
            "min_detection_threshold",
            {"min_detection_threshold": -0.1},
            id="min_detection_threshold",
        ),
        pytest.param("spectrogram_shape", {"spectrogram_shape": [500, 160]}, id="spectrogram"),
        pytest.param(
            "can_emit_embeddings",
            {"can_emit_embeddings": False, "embedding_dim": None, "embedding_dtype": None},
            id="can_emit_embeddings",
        ),
        pytest.param("embedding_dim", {"embedding_dim": 1024}, id="embedding_dim"),
        pytest.param("embedding_dtype", {"embedding_dtype": "float16"}, id="embedding_dtype"),
        pytest.param("backend", {"backend": "onnx-fp32"}, id="backend"),
    ],
)
def test_a_card_stating_what_perch_does_not_do_is_refused_before_the_model_loads(
    runtime, tmp_path, field, changes
):
    card = changed_card(**changes)
    with pytest.raises(ValueError, match=f"card field {field} is") as caught:
        runtime.adapter.build(perch_context(tmp_path, card=card))
    message = str(caught.value)
    assert repr(getattr(card, field)) in message
    assert f"model perch/v1p8 does {runtime.adapter.BEHAVIOUR[field]!r}" in message
    assert runtime.loads == []


def test_overlapping_windows_build(runtime, tmp_path):
    runtime.adapter.build(perch_context(tmp_path, settings={"window_overlap": 2.5}))


# Resources. The checks of each value are tested once, in test_adapter_setup.


GIVEN_RESOURCES = {
    "batch_size": 8,
    "read_ahead_batches": 2,
    "read_block_seconds": 10.0,
    "read_threads": 2,
}


@pytest.mark.parametrize(
    ("resources", "expected"),
    [
        pytest.param({}, {"batch_size": 32}, id="default_batch_size"),
        pytest.param(GIVEN_RESOURCES, GIVEN_RESOURCES, id="given"),
    ],
)
def test_a_run_reads_with_the_resources_it_was_built_with(
    runtime, tmp_path, monkeypatch, resources, expected
):
    given = []

    def run_windows(*args, **kwargs):
        given.append(kwargs["resources"])
        return audio_windows.run_windows(*args, **kwargs)

    monkeypatch.setattr(runtime.adapter, "run_windows", run_windows)
    model, _, path = model_and_noise(runtime, tmp_path, 2 * WINDOW, resources=resources)
    run(model, path)
    [used] = given
    assert {key: getattr(used, key) for key in expected} == expected


BAD_RESOURCES = [
    ("batch_size", 0),
    ("device", "tpu"),
    ("read_ahead_batches", 0),
    ("read_block_seconds", 0),
    ("read_threads", 0),
]


@pytest.mark.parametrize(("name", "value"), BAD_RESOURCES)
def test_a_bad_resource_is_refused_before_the_model_loads(runtime, tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        runtime.adapter.build(perch_context(tmp_path, resources={name: value}))
    assert runtime.loads == []


def test_device_gpu_is_refused_before_the_model_loads_when_tensorflow_sees_no_gpu(
    runtime, tmp_path
):
    with pytest.raises(ValueError, match="no GPU"):
        runtime.adapter.build(perch_context(tmp_path, resources={"device": "gpu"}))
    assert runtime.loads == []


# The pinned files.


@pytest.mark.parametrize("role", ["saved_model", "variables_data", "variables_index"])
def test_a_missing_savedmodel_file_is_refused_naming_the_role(runtime, tmp_path, role):
    files = without(perch_files(tmp_path), role)
    with pytest.raises(ValueError, match=f"'{role}'") as caught:
        runtime.adapter.build(perch_context(tmp_path, files=files))
    assert str(sorted(files)) in str(caught.value)
    assert runtime.loads == []


def test_without_a_registry_no_registry_file_is_needed(runtime, tmp_path):
    runtime.adapter.build(embeddings_only(tmp_path))


def test_the_savedmodel_folder_is_rebuilt_from_links_to_the_pinned_files(runtime, tmp_path):
    context = perch_context(tmp_path)
    runtime.adapter.build(context)
    [load] = runtime.loads
    folder = os.path.realpath(load.path)
    scratch = os.path.realpath(context.scratch_dir)
    assert os.path.commonpath([folder, scratch]) == scratch
    assert folder != scratch
    assert load.contents == {
        "saved_model.pb": (True, str(context.files["saved_model"])),
        os.path.join("variables", "variables.data-00000-of-00001"): (
            True,
            str(context.files["variables_data"]),
        ),
        os.path.join("variables", "variables.index"): (
            True,
            str(context.files["variables_index"]),
        ),
    }
    assert not os.path.exists(os.path.join(load.path, "assets"))
    assert load.device == CPU


def test_two_models_sharing_a_scratch_dir_get_separate_folders(runtime, tmp_path):
    context = perch_context(tmp_path)
    runtime.adapter.build(context)
    runtime.adapter.build(context)
    first, second = runtime.loads
    assert first.path != second.path


# The serving signature.


@pytest.mark.parametrize("found", [[], ["infer_tf"]], ids=["none", "another"])
def test_a_missing_serving_signature_is_refused_naming_those_found(runtime, tmp_path, found):
    runtime.signature_names = found
    with pytest.raises(ValueError, match="serving_default") as caught:
        runtime.adapter.build(perch_context(tmp_path))
    assert str(found) in str(caught.value)


@pytest.mark.parametrize(
    ("inputs", "named"),
    [
        pytest.param({"audio": [None, WINDOW]}, "['audio']", id="input_name"),
        pytest.param(
            {"inputs": [None, WINDOW], "other": [None, WINDOW]},
            "['inputs', 'other']",
            id="two_inputs",
        ),
        pytest.param({"inputs": [None, 144000]}, "[None, 144000]", id="input_width"),
        pytest.param({"inputs": [32, WINDOW]}, "[32, 160000]", id="fixed_batch"),
    ],
)
def test_an_input_the_card_does_not_describe_is_refused(runtime, tmp_path, inputs, named):
    runtime.inputs = inputs
    with pytest.raises(ValueError, match="serving_default") as caught:
        runtime.adapter.build(perch_context(tmp_path))
    assert named in str(caught.value)


@pytest.mark.parametrize(
    ("shape", "found"), [(None, "None"), ([None, 1024], "[None, 1024]")], ids=["absent", "width"]
)
def test_an_embedding_output_other_than_the_cards_is_refused(runtime, tmp_path, shape, found):
    if shape is None:
        del runtime.output_shapes["embedding"]
    else:
        runtime.output_shapes["embedding"] = shape
    with pytest.raises(ValueError, match="'embedding'") as caught:
        runtime.adapter.build(perch_context(tmp_path))
    assert "[None, 1280]" in str(caught.value)
    assert f"found {found}" in str(caught.value)


@pytest.mark.parametrize(
    ("shape", "found"), [(None, "None"), ([None, 6522], "[None, 6522]")], ids=["absent", "width"]
)
def test_with_a_registry_a_label_output_that_does_not_fit_is_refused(
    runtime, tmp_path, shape, found
):
    if shape is None:
        del runtime.output_shapes["label"]
    else:
        runtime.output_shapes["label"] = shape
    with pytest.raises(ValueError, match="'label'") as caught:
        runtime.adapter.build(perch_context(tmp_path))
    assert "[None, 10932]" in str(caught.value)
    assert f"found {found}" in str(caught.value)


@pytest.mark.parametrize("shape", [None, [None, 6522]], ids=["absent", "width"])
def test_without_a_registry_the_label_output_is_not_checked(runtime, tmp_path, shape):
    if shape is None:
        del runtime.output_shapes["label"]
    else:
        runtime.output_shapes["label"] = shape
    runtime.adapter.build(embeddings_only(tmp_path))


def test_a_model_that_fails_to_load_fails_the_build(runtime, tmp_path):
    runtime.load_error = OSError("not a SavedModel")
    with pytest.raises(OSError, match="not a SavedModel"):
        runtime.adapter.build(perch_context(tmp_path))


# Running a recording.


def write_audio(path, samples: np.ndarray, rate: int):
    """Write 32-bit float WAV, so the samples read back are exactly those written."""
    soundfile.write(str(path), samples, rate, subtype="FLOAT")
    return path


def noise(frames: int, channels: int | None = None, seed: int = 0) -> np.ndarray:
    shape = (frames,) if channels is None else (frames, channels)
    return np.random.default_rng(seed).uniform(-0.5, 0.5, shape).astype(np.float32)


def run(model, path) -> list:
    return list(model.run(AudioClip(path=path)))


def get_rows_given_to(runtime) -> np.ndarray:
    """Every row given to the model, one for each window.

    Every batch has the full size, so the last batch ends in all-zero rows that are no
    window. They are dropped. The test audio is noise, so no window's row is all zero.
    """
    rows = np.concatenate([call.values for call in runtime.serving_calls()])
    used = np.flatnonzero(rows.any(axis=1))
    return rows[: used[-1] + 1] if len(used) else rows[:0]


def model_and_noise(runtime, tmp_path, frames: int, rate: int = 32000, **changes):
    model = runtime.adapter.build(perch_context(tmp_path, **changes))
    samples = noise(frames)
    return model, samples, write_audio(tmp_path / "a.wav", samples, rate)


def up_and_down(rate: int) -> tuple[int, int]:
    g = math.gcd(rate, 32000)
    return 32000 // g, rate // g


def whole_recording_resampled(samples: np.ndarray, rate: int) -> np.ndarray:
    """The whole recording, mixed down by its float32 channel mean and resampled at once."""
    mono = samples if samples.ndim == 1 else np.mean(samples, axis=1, dtype=np.float32)
    return scipy.signal.resample_poly(mono, *up_and_down(rate)).astype(np.float32)


def padded_slice(whole: np.ndarray, first: int) -> np.ndarray:
    row = np.zeros(WINDOW, dtype=np.float32)
    piece = whole[first : first + WINDOW]
    row[: len(piece)] = piece
    return row


def normalised(row: np.ndarray) -> np.ndarray:
    """Return the row as perch-hoplite gives it to Perch, in float32: the mean subtracted,
    then scaled to a peak of 0.25. A constant row is all zeros."""
    row = np.asarray(row, dtype=np.float32)
    if row.max() == row.min():
        return np.zeros_like(row)
    centred = row - np.mean(row, dtype=np.float32)
    return centred / np.max(np.abs(centred)) * np.float32(0.25)


def assert_rows_close(found: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-6)


# Windowing.


@pytest.mark.parametrize(
    ("frames", "count"),
    [(2 * WINDOW - 1, 2), (2 * WINDOW, 2), (2 * WINDOW + 1, 3)],
    ids=["one_frame_short", "exact", "one_frame_over"],
)
def test_a_32khz_file_yields_one_window_per_started_5_seconds(runtime, tmp_path, frames, count):
    model, _, path = model_and_noise(runtime, tmp_path, frames)
    windows = run(model, path)
    assert [(w.start, w.end) for w in windows] == [(5.0 * i, 5.0 * i + 5.0) for i in range(count)]


def test_the_last_window_is_padded_at_its_end_then_normalised(runtime, tmp_path):
    model, samples, path = model_and_noise(runtime, tmp_path, WINDOW + 1000)
    run(model, path)
    last = get_rows_given_to(runtime)[1]
    assert_rows_close(last, normalised(padded_slice(samples, WINDOW)))


def test_a_mono_window_reaches_the_model_normalised(runtime, tmp_path):
    model, samples, path = model_and_noise(runtime, tmp_path, WINDOW)
    run(model, path)
    assert_rows_close(get_rows_given_to(runtime)[0], normalised(samples))


def test_a_stereo_window_reaches_the_model_as_its_channel_mean(runtime, tmp_path):
    model = runtime.adapter.build(perch_context(tmp_path))
    samples = noise(WINDOW, channels=2)
    run(model, write_audio(tmp_path / "a.wav", samples, 32000))
    expected = np.mean(samples, axis=1, dtype=np.float32)
    assert_rows_close(get_rows_given_to(runtime)[0], normalised(expected))


@pytest.mark.parametrize("channels", [None, 2], ids=["mono", "stereo"])
@pytest.mark.parametrize("rate", [48000, 44100])
def test_each_window_at_another_rate_equals_the_whole_recording_resampled(
    runtime, tmp_path, rate, channels
):
    model = runtime.adapter.build(perch_context(tmp_path, resources={"batch_size": 2}))
    samples = noise(17 * rate + 123, channels=channels)
    windows = run(model, write_audio(tmp_path / "a.wav", samples, rate))
    whole = whole_recording_resampled(samples, rate)
    rows = get_rows_given_to(runtime)
    assert len(windows) == len(rows) == 4
    assert len(runtime.serving_calls()) == 2
    for i, row in enumerate(rows):
        assert_rows_close(row, normalised(padded_slice(whole, WINDOW * i)))


@pytest.mark.parametrize("rate", [48000, 44100])
def test_a_window_resampled_without_context_differs_from_the_whole_recording(rate):
    samples = noise(17 * rate + 123)
    own_frames = samples[5 * rate : 10 * rate]
    alone = scipy.signal.resample_poly(own_frames, *up_and_down(rate)).astype(np.float32)
    reference = padded_slice(whole_recording_resampled(samples, rate), WINDOW)
    assert not np.array_equal(alone[:3200], reference[:3200])


def test_overlapping_windows_at_another_rate_each_equal_the_whole_recording_resampled(
    runtime, tmp_path
):
    settings = {"window_overlap": 2.5}
    model = runtime.adapter.build(perch_context(tmp_path, settings=settings))
    samples = noise(12 * 48000)
    windows = run(model, write_audio(tmp_path / "a.wav", samples, 48000))
    assert [w.start for w in windows] == [0.0, 2.5, 5.0, 7.5]
    whole = whole_recording_resampled(samples, 48000)
    for i, row in enumerate(get_rows_given_to(runtime)):
        assert_rows_close(row, normalised(padded_slice(whole, 80000 * i)))


@pytest.mark.parametrize("channels", [None, 2], ids=["mono", "stereo"])
@pytest.mark.parametrize("overlap", [0.0, 2.5], ids=["apart", "overlapping"])
@pytest.mark.parametrize("rate", [48000, 44100])
def test_block_reads_equal_the_whole_recording_resampled_across_block_edges(
    runtime, tmp_path, rate, overlap, channels
):
    # 10 s blocks of 5 s windows: each block edge has a window on each side of it.
    context = perch_context(
        tmp_path, settings={"window_overlap": overlap}, resources={"read_block_seconds": 10.0}
    )
    model = runtime.adapter.build(context)
    samples = noise(31 * rate + 123, channels=channels)
    windows = run(model, write_audio(tmp_path / "a.wav", samples, rate))
    whole = whole_recording_resampled(samples, rate)
    rows = get_rows_given_to(runtime)
    assert len(windows) == len(rows) > 4
    for window, row in zip(windows, rows, strict=True):
        assert_rows_close(row, normalised(padded_slice(whole, round(window.start * 32000))))


# Normalisation: each row reaches the model as perch-hoplite gives it to Perch.


def test_each_row_reaches_the_model_with_mean_0_and_peak_0_25(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 2 * WINDOW + 1000)
    run(model, path)
    rows = get_rows_given_to(runtime)
    assert len(rows) == 3
    for row in rows:
        assert row.dtype == np.float32
        assert abs(float(np.mean(row, dtype=np.float64))) < 1e-6
        assert np.isclose(np.max(np.abs(row)), 0.25, rtol=0, atol=1e-7)


def test_a_quiet_window_and_the_same_window_louder_reach_the_model_as_one_row(
    runtime, tmp_path
):
    model = runtime.adapter.build(perch_context(tmp_path, resources={"batch_size": 1}))
    samples = noise(WINDOW) * 2
    for name, amplitude in (("quiet.wav", 0.0005), ("loud.wav", 0.5)):
        run(model, write_audio(tmp_path / name, samples * np.float32(amplitude), 32000))
    quiet, loud = (call.values[0] for call in runtime.serving_calls())
    assert_rows_close(quiet, loud)


def test_a_window_of_one_16_bit_step_is_scaled_to_a_peak_of_0_25(runtime, tmp_path):
    model = runtime.adapter.build(perch_context(tmp_path))
    samples = np.zeros(WINDOW, dtype=np.float32)
    samples[1000::7919] = np.float32(1 / 32768)
    samples[5000::7919] = np.float32(-1 / 32768)
    run(model, write_audio(tmp_path / "a.wav", samples, 32000))
    row = get_rows_given_to(runtime)[0]
    assert np.isclose(np.max(np.abs(row)), 0.25, rtol=0, atol=1e-7)
    assert_rows_close(row, normalised(samples))


@pytest.mark.parametrize("value", [0.0, 0.1], ids=["zeros", "constant_0_1"])
def test_a_constant_window_reaches_the_model_as_zeros_and_is_yielded_silent(
    runtime, tmp_path, value
):
    model = runtime.adapter.build(perch_context(tmp_path, emit_embeddings=True))
    samples = np.full(WINDOW, value, dtype=np.float32)
    [window] = run(model, write_audio(tmp_path / "a.wav", samples, 32000))
    [call] = runtime.serving_calls()
    assert np.array_equal(call.values[0], np.zeros(WINDOW, dtype=np.float32))
    assert window.silent
    assert (window.scores, window.embedding) == (None, None)
    assert (window.start, window.end) == (0.0, 5.0)


def test_the_other_windows_of_a_batch_with_a_silent_one_keep_their_outputs_in_order(
    runtime, tmp_path
):
    samples = noise(3 * WINDOW)
    samples[WINDOW : 2 * WINDOW] = 0.0
    path = write_audio(tmp_path / "a.wav", samples, 32000)

    def run_in_batches_of(size):
        resources = {"batch_size": size}
        context = perch_context(tmp_path, emit_embeddings=True, resources=resources)
        return run(runtime.adapter.build(context), path)

    together = run_in_batches_of(4)
    apart = run_in_batches_of(1)
    assert [window.silent for window in together] == [False, True, False]
    for one, alone in zip(together, apart, strict=True):
        assert (one.start, one.end, one.silent) == (alone.start, alone.end, alone.silent)
        if not one.silent:
            assert np.array_equal(one.scores, alone.scores)
            assert np.array_equal(one.embedding, alone.embedding)
    # Element 0 of a fake embedding is the window's mean, so it tells the windows apart.
    assert together[0].embedding[0] != together[2].embedding[0]


@pytest.mark.parametrize(
    ("tail", "silent"), [(0.0, True), (0.1, False)], ids=["zeros", "constant_0_1"]
)
def test_a_padded_last_window_is_silent_only_if_its_frames_are_constant(
    runtime, tmp_path, tail, silent
):
    samples = np.concatenate([noise(WINDOW), np.full(1000, tail, dtype=np.float32)])
    model = runtime.adapter.build(perch_context(tmp_path))

    first, last = run(model, write_audio(tmp_path / "a.wav", samples, 32000))

    assert not first.silent
    assert last.silent is silent
    assert (last.scores is None) is silent


def get_file_rate_case(case: str, rate: int) -> tuple[np.ndarray, list[bool]]:
    """Return the samples of one case at `rate`, and which of its windows are silent."""
    window = 5 * rate
    sound = noise(window)
    if case == "level_after_sound":
        return np.concatenate([sound, np.full(window, 0.1, np.float32)]), [False, True]
    if case == "zeros_after_sound":
        return np.concatenate([sound, np.zeros(window, np.float32)]), [False, True]
    if case == "zeros_before_sound":
        return np.concatenate([np.zeros(window, np.float32), sound]), [True, False]
    if case == "channels_that_cancel":
        return np.stack([sound, -sound], axis=1), [True]
    if case == "short_last_level":
        # A short last window of 0.1 ends in zero padding, so it is not silent.
        return np.concatenate([sound, np.full(rate, 0.1, np.float32)]), [False, False]
    raise ValueError(case)


@pytest.mark.parametrize("rate", [48000, 44100])
@pytest.mark.parametrize(
    "case",
    [
        "level_after_sound",
        "zeros_after_sound",
        "zeros_before_sound",
        "channels_that_cancel",
        "short_last_level",
    ],
)
def test_silence_is_found_on_the_files_frames_before_resampling(runtime, tmp_path, rate, case):
    # Resampling leaves a ripple on a constant, and carries a ripple from sound into the
    # zeros next to it. The check reads the frames at the file's rate, before that.
    samples, silent = get_file_rate_case(case, rate)
    model = runtime.adapter.build(perch_context(tmp_path))

    windows = run(model, write_audio(tmp_path / "a.wav", samples, rate))

    assert [window.silent for window in windows] == silent
    assert [window.scores is None for window in windows] == silent


def test_a_quiet_window_that_is_not_constant_is_not_silent(runtime, tmp_path):
    samples = np.zeros(WINDOW, dtype=np.float32)
    samples[WINDOW // 2] = np.float32(1 / 32768)
    model = runtime.adapter.build(perch_context(tmp_path))

    [window] = run(model, write_audio(tmp_path / "a.wav", samples, 32000))

    assert not window.silent
    assert window.scores is not None


@pytest.mark.parametrize("value", [None, 0.0], ids=["noise", "silent"])
def test_a_batch_with_fewer_windows_than_rows_marks_only_its_windows(
    runtime, tmp_path, value
):
    samples = noise(2 * WINDOW) if value is None else np.zeros(2 * WINDOW, dtype=np.float32)
    context = perch_context(tmp_path, resources={"batch_size": 4})

    windows = run(runtime.adapter.build(context), write_audio(tmp_path / "a.wav", samples, 32000))

    assert [window.silent for window in windows] == [value is not None] * 2


def test_a_constant_window_with_one_sample_changed_is_scaled(runtime, tmp_path):
    model = runtime.adapter.build(perch_context(tmp_path))
    samples = np.full(WINDOW, 0.1, dtype=np.float32)
    samples[WINDOW // 2] = np.float32(0.1 + 1 / 32768)
    run(model, write_audio(tmp_path / "a.wav", samples, 32000))
    [call] = runtime.serving_calls()
    row = call.values[0]
    # The float32 mean of this row is off by more than the one sample moves it, so the
    # row's mean is not 0. perch-hoplite's formula gives the same row.
    assert_rows_close(row, normalised(samples))
    assert np.isclose(np.max(np.abs(row)), 0.25, rtol=0, atol=1e-7)


def test_the_extra_rows_of_a_full_batch_give_no_outputs(runtime, tmp_path):
    path = write_audio(tmp_path / "a.wav", noise(5 * WINDOW), 32000)

    def run_in_batches_of(size):
        resources = {"batch_size": size}
        context = perch_context(tmp_path, emit_embeddings=True, resources=resources)
        return run(runtime.adapter.build(context), path)

    by_four = run_in_batches_of(4)
    by_one = run_in_batches_of(1)
    assert len(by_four) == len(by_one) == 5
    for four, one in zip(by_four, by_one, strict=True):
        assert (four.start, four.end) == (one.start, one.end)
        assert np.array_equal(four.scores, one.scores)
        assert np.array_equal(four.embedding, one.embedding)


def get_rows(values: np.ndarray, count: int) -> np.ndarray:
    """`count` rows made from `values`, so a fake network gives too many or too few."""
    return np.resize(values, (count, *values.shape[1:]))


# Two windows in a full batch of 2 (no zero rows), and two in a batch of 4 (two zero rows).
WRONG_ROWS = [
    pytest.param(2, 3, id="extra_row_in_a_full_batch"),
    pytest.param(4, 2, id="only_the_windows_rows_of_a_padded_batch"),
]


@pytest.mark.parametrize(("batch_size", "rows"), WRONG_ROWS)
@pytest.mark.parametrize("output", ["label", "embedding"])
def test_an_output_without_one_row_for_each_row_given_fails_the_recording(
    runtime, tmp_path, output, batch_size, rows
):
    if output == "label":
        runtime.logits = lambda batch: get_rows(fake_logits(batch), rows)
    else:
        runtime.embedding = lambda batch: get_rows(fake_embeddings(batch), rows)
    model, _, path = model_and_noise(
        runtime,
        tmp_path,
        2 * WINDOW,
        emit_embeddings=True,
        resources={"batch_size": batch_size},
    )
    with pytest.raises(ValueError):
        run(model, path)


def test_a_start_between_32khz_samples_is_refused_when_its_window_is_read(runtime, tmp_path):
    settings = {"window_overlap": 2.4999847412109375}
    model = runtime.adapter.build(perch_context(tmp_path, settings=settings))
    windows = model.run(AudioClip(path=write_audio(tmp_path / "a.wav", noise(8 * 32000), 32000)))
    with pytest.raises(ValueError, match=r"2\.5000152587890625") as caught:
        list(windows)
    assert "32000" in str(caught.value)


@pytest.mark.parametrize(("rate", "runs"), [(48000, True), (44100, False)])
def test_a_start_on_the_grid_the_rates_share_runs_and_one_off_it_is_refused(
    runtime, tmp_path, rate, runs
):
    settings = {"window_overlap": 4.9375}
    model = runtime.adapter.build(perch_context(tmp_path, settings=settings))
    samples = noise(6 * rate)
    path = write_audio(tmp_path / "a.wav", samples, rate)
    if runs:
        windows = run(model, path)
        assert [w.start for w in windows] == [0.0625 * i for i in range(17)]
        whole = whole_recording_resampled(samples, rate)
        for i, row in enumerate(get_rows_given_to(runtime)):
            assert_rows_close(row, normalised(padded_slice(whole, 2000 * i)))
    else:
        with pytest.raises(ValueError, match=r"0\.0625") as caught:
            run(model, path)
        assert str(rate) in str(caught.value)


def test_a_file_with_no_frames_is_refused_before_the_model_runs(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 0)
    with pytest.raises(ValueError, match="a.wav"):
        run(model, path)
    assert runtime.calls == []


# Scores and the sigmoid.

SEVEN_LOGITS = np.array([-120, -35.8, -1, 0, 1, 35.8, 120], dtype=np.float32)


def float64_sigmoid(x: np.ndarray) -> np.ndarray:
    e = np.exp(-np.abs(np.float64(x)))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def test_the_sigmoid_is_within_one_float32_step_and_raises_no_warning(runtime):
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        got = runtime.adapter.get_sigmoid(SEVEN_LOGITS)
    want = float64_sigmoid(SEVEN_LOGITS)
    assert got.dtype == np.float32
    assert not np.isnan(got).any()
    assert got[3] == 0.5
    for g, w in zip(got, want, strict=True):
        assert abs(np.float64(g) - w) <= np.spacing(np.float32(w))


def test_every_score_is_between_0_and_1_on_a_fine_grid(runtime):
    grid = np.linspace(-200, 200, 400_001, dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        scores = runtime.adapter.get_sigmoid(grid)
    assert scores.dtype == np.float32
    assert ((scores >= 0) & (scores <= 1)).all()


def test_run_gives_the_sigmoid_of_the_logits_exactly(runtime, tmp_path):
    runtime.logits = lambda batch: np.resize(SEVEN_LOGITS, (len(batch), 10932))
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    [window] = run(model, path)
    expected = runtime.adapter.get_sigmoid(np.resize(SEVEN_LOGITS, 10932)).tolist()
    assert window.scores.tolist() == expected


def test_outputs_are_read_by_name_whatever_their_order(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 2 * WINDOW, emit_embeddings=True)
    windows = run(model, path)
    [call] = runtime.serving_calls()
    assert list(call.returned) == list(RETURNED_ORDER)
    for name in ("genus", "family", "order", "frontend"):
        assert np.isnan(call.returned[name]._values).all()
    assert sorted(runtime.read) == ["embedding", "label"]
    # The batch has its full size: only its first rows are windows.
    logits = call.returned["label"]._values[: len(windows)]
    embeddings = call.returned["embedding"]._values[: len(windows)]
    for window, row, embedding in zip(windows, logits, embeddings, strict=True):
        assert window.scores.tolist() == runtime.adapter.get_sigmoid(row).tolist()
        assert np.array_equal(window.embedding, embedding)


def test_every_window_scores_every_label_once_in_registry_order(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 2 * WINDOW)
    windows = run(model, path)
    expected = runtime.adapter.get_sigmoid(fake_logits(get_rows_given_to(runtime)))
    for window, scores in zip(windows, expected, strict=True):
        assert window.scores.shape == (len(LABELS),)
        assert window.scores.dtype in (np.float32, np.float64)
        assert window.scores.tolist() == scores.tolist()
    assert not np.array_equal(windows[0].scores, windows[1].scores)


def test_a_model_returning_fewer_logits_than_it_declares_fails_the_recording(runtime, tmp_path):
    runtime.logits = lambda batch: fake_logits(batch)[:, :10931]
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    with pytest.raises(ValueError, match="10931"):
        run(model, path)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan], ids=["inf", "minus_inf", "nan"])
def test_a_logit_that_is_not_finite_fails_the_recording_at_its_window(runtime, tmp_path, value):
    def logits(batch):
        out = fake_logits(batch)
        if len(runtime.serving_calls()) == 2:
            out[1, 100] = value
        return out

    runtime.logits = logits
    model, _, path = model_and_noise(runtime, tmp_path, 4 * WINDOW, resources={"batch_size": 2})
    yielded = []
    with pytest.raises(ValueError) as caught:
        for window in model.run(AudioClip(path=path)):
            yielded.append(window)
    message = str(caught.value)
    assert "15.0" in message
    assert repr(LABELS[100]) in message
    assert repr(float(value)) in message
    assert [window.start for window in yielded] == [0.0, 5.0]


# Embeddings, and both outputs at once.


def test_each_window_gets_its_own_copy_of_its_raw_embedding(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 3 * WINDOW, emit_embeddings=True)
    windows = run(model, path)
    [call] = runtime.serving_calls()
    returned = call.returned["embedding"]._values
    # The batch has its full size: only its first rows are windows.
    expected = returned[: len(windows)]
    for window, row in zip(windows, expected, strict=True):
        embedding = window.embedding
        assert embedding.shape == (1280,)
        assert embedding.dtype == np.float32
        assert embedding.flags["C_CONTIGUOUS"]
        assert np.array_equal(embedding, row)
        assert not np.shares_memory(embedding, returned)
    for first, second in [(0, 1), (0, 2), (1, 2)]:
        assert not np.shares_memory(windows[first].embedding, windows[second].embedding)


def test_without_emit_embeddings_no_embedding_is_read(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    [window] = run(model, path)
    assert window.embedding is None
    assert runtime.read == ["label"]


@pytest.mark.parametrize("asked", ["scores", "embeddings", "both"])
def test_each_batch_takes_one_call(runtime, tmp_path, asked):
    resources = {"batch_size": 2}
    if asked == "embeddings":
        context = embeddings_only(tmp_path, emit_embeddings=True, resources=resources)
    else:
        context = perch_context(tmp_path, emit_embeddings=asked == "both", resources=resources)
    model = runtime.adapter.build(context)
    windows = run(model, write_audio(tmp_path / "a.wav", noise(4 * WINDOW), 32000))
    assert len(windows) == 4
    assert len(runtime.calls) == len(runtime.serving_calls()) == 2


def test_asking_for_embeddings_does_not_change_a_score(runtime, tmp_path):
    path = write_audio(tmp_path / "a.wav", noise(3 * WINDOW), 32000)
    alone = run(runtime.adapter.build(perch_context(tmp_path)), path)
    both = run(runtime.adapter.build(perch_context(tmp_path, emit_embeddings=True)), path)
    assert all(
        np.array_equal(b.scores, a.scores) for b, a in zip(both, alone, strict=True)
    )


def test_with_a_registry_scores_come_beside_embeddings(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW, emit_embeddings=True)
    [window] = run(model, path)
    assert len(window.scores) == 10932
    assert window.embedding is not None


def test_not_asked_for_scores_the_label_output_is_not_read_even_with_a_registry(
    runtime, tmp_path
):
    runtime.logits = lambda batch: np.full((len(batch), 10932), np.nan, dtype=np.float32)
    context = perch_context(tmp_path, emit_embeddings=True, emit_scores=False)
    model = runtime.adapter.build(context)
    windows = run(model, write_audio(tmp_path / "a.wav", noise(2 * WINDOW), 32000))
    assert [window.scores for window in windows] == [None, None]
    assert all(window.embedding is not None for window in windows)
    assert "label" not in runtime.read


def test_without_a_registry_no_scores_come_and_the_label_output_is_not_read(runtime, tmp_path):
    runtime.logits = lambda batch: np.full((len(batch), 10932), np.nan, dtype=np.float32)
    model = runtime.adapter.build(embeddings_only(tmp_path, emit_embeddings=True))
    windows = run(model, write_audio(tmp_path / "a.wav", noise(2 * WINDOW), 32000))
    assert [window.scores for window in windows] == [None, None]
    assert all(window.embedding is not None for window in windows)
    assert "label" not in runtime.read


# Batching and the device.


def test_windows_are_batched_within_one_recording_only(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, 7 * WINDOW, resources={"batch_size": 3})
    run(model, path)
    run(model, write_audio(tmp_path / "b.wav", noise(2 * WINDOW, seed=1), 32000))
    batches = [call.given for call in runtime.serving_calls()]
    # Every batch has the full size.
    assert [len(batch) for batch in batches] == [3, 3, 3, 3]
    for batch in batches:
        assert batch.dtype == np.float32
        assert batch.shape[1] == WINDOW
        assert batch.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize(
    ("resources", "gpus", "device"),
    [({}, [], CPU), ({"device": "gpu"}, ["GPU:0"], "/GPU:0")],
    ids=["cpu", "gpu"],
)
def test_every_call_runs_on_the_built_device(runtime, tmp_path, resources, gpus, device):
    runtime.gpus = gpus
    model, _, path = model_and_noise(
        runtime, tmp_path, 3 * WINDOW, emit_embeddings=True, resources=resources
    )
    run(model, path)
    assert [load.device for load in runtime.loads] == [device]
    assert len(runtime.calls) == len(runtime.converted) == 1
    assert {call.device for call in runtime.calls} == {device}
    assert {converted.device for converted in runtime.converted} == {device}
    assert {converted.dtype for converted in runtime.converted} == {"float32"}


# The model's lifecycle.


class RecordingSoundfile:
    """The real soundfile module, recording which of its functions were called."""

    def __init__(self) -> None:
        self.called: list[str] = []

    def __getattr__(self, name):
        real = getattr(soundfile, name)

        def recorded(*args, **kwargs):
            self.called.append(name)
            return real(*args, **kwargs)

        return recorded


def test_run_reads_nothing_until_it_is_iterated(runtime, tmp_path, monkeypatch):
    recorder = RecordingSoundfile()
    monkeypatch.setattr(audio_windows, "sf", recorder)
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    windows = model.run(AudioClip(path=path))
    assert recorder.called == []
    next(windows)
    assert recorder.called != []


def test_run_refuses_an_input_that_is_not_audio_before_reading_anything(
    runtime, tmp_path, monkeypatch
):
    recorder = RecordingSoundfile()
    monkeypatch.setattr(audio_windows, "sf", recorder)
    model = runtime.adapter.build(perch_context(tmp_path))
    embeddings = Embeddings(
        starts=np.array([0.0]),
        ends=np.array([5.0]),
        values=np.zeros((1, 1), dtype=np.float32),
    )
    with pytest.raises(TypeError, match="Embeddings"):
        model.run(embeddings)
    assert recorder.called == []


def test_a_file_that_cannot_be_read_fails_the_recording(runtime, tmp_path):
    model = runtime.adapter.build(perch_context(tmp_path))
    with pytest.raises(soundfile.LibsndfileError):
        run(model, tmp_path / "missing.wav")
    assert runtime.calls == []


def test_a_model_failure_fails_the_recording(runtime, tmp_path):
    runtime.call_error = RuntimeError("the model failed")
    model, _, path = model_and_noise(runtime, tmp_path, 2 * WINDOW)
    yielded = []
    with pytest.raises(RuntimeError, match="the model failed"):
        for window in model.run(AudioClip(path=path)):
            yielded.append(window)
    assert yielded == []


def test_the_model_loads_once_and_stays_loaded_after_each_recording(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    run(model, path)
    model.after_recording()
    assert len(run(model, path)) == 1
    model.after_recording()
    assert len(runtime.loads) == 1
    assert len(runtime.serving_calls()) == 2


def test_clean_up_releases_the_loaded_model_and_its_signature(runtime, tmp_path):
    model, _, path = model_and_noise(runtime, tmp_path, WINDOW)
    run(model, path)
    [loaded] = runtime.loaded
    watched = [loaded, weakref.ref(loaded().signatures["serving_default"])]
    gc.collect()
    assert all(ref() is not None for ref in watched)
    model.clean_up()
    gc.collect()
    assert all(ref() is None for ref in watched)


# Through the engine.


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path) -> PinnedFile:
    return PinnedFile(
        uri=str(path), digest=f"sha256:{sha256(path)}", size_bytes=path.stat().st_size
    )


def test_a_work_runs_through_the_engine_to_scores_and_embeddings(runtime, tmp_path):
    audio = write_audio(tmp_path / "a.wav", noise(7 * 48000), 48000)
    model_files = perch_files(tmp_path)
    work = InferenceWork(
        schema_version="robin.inference-work/1",
        recordings=(
            RecordingRef(
                namespace="test", value="seven-seconds", audio_uri=str(audio), duration_seconds=7.0
            ),
        ),
        model=PinnedModel(
            card=CARD, files={role: pinned(path) for role, path in model_files.items()}
        ),
        input=AudioInput(),
        settings={},
        resources={"batch_size": 2},
        outputs=(
            ScoresRequest(contract_id="robin.scores.parquet/1", retention="full"),
            EmbeddingsRequest(contract_id="robin.embeddings.parquet/1"),
        ),
    )
    root = tmp_path / "published"
    result = run_work(
        work,
        model_files=LocalFileProvider(),
        inputs=LocalFileProvider(),
        artifacts=LocalArtifactWriter(root),
    )
    assert isinstance(result, InferenceCompleted), result
    assert result.failed == (), result.failed
    records = {record.kind: record for record in result.artifacts}
    path = root / artifact_path("scores", "test", "seven-seconds")
    with read_scores(path, expected_checksum=records["scores"].checksum) as stream:
        scores = pa.Table.from_batches(list(stream.batches))
    assert scores.num_rows == 2 * 10932
    assert Counter(scores.column("window_start_s").to_pylist()) == {0.0: 10932, 5.0: 10932}
    path = root / artifact_path("embeddings", "test", "seven-seconds")
    with read_embeddings(path, expected_checksum=records["embeddings"].checksum) as stream:
        embeddings = pa.Table.from_batches(list(stream.batches))
    assert embeddings.num_rows == 2
    assert {len(row) for row in embeddings.column("embedding").to_pylist()} == {1280}
