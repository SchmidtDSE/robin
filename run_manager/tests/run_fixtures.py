"""Helpers that write runs, outcomes, tasks, output files, and result files directly.

Robin has no operations yet that cancel or withdraw, so the tests write those rows here.
Tests also write outcome rows here to set up a state without running a whole task.
"""

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from psycopg.types.json import Json, Jsonb
from robin_adapters.storage.local.adapter import LocalTaskStorage
from robin_adapters.storage.location import split_location
from robin_contracts.cards import HeadCard, ModelCard
from robin_contracts.local_files import get_local_path
from robin_contracts.ports.catalog import RequestedRecording
from robin_contracts.ports.compute import ComputeStatus
from robin_contracts.results import (
    ArtifactRecord,
    FailureReport,
    InferenceCompleted,
    RecordingCoverage,
    RecordingFailed,
    SilentWindows,
)
from robin_contracts.specs import recipe
from robin_contracts.tasks import InferenceTaskResult, ModelOutputVersion
from robin_contracts.work import work_digest
from robin_run_manager.configuration import UnresolvedConfiguration, read_configuration
from robin_run_manager.database import Database, transaction
from robin_run_manager.launch import get_setup_query_parameters, reserve_tasks, submit_reserved_task
from robin_run_manager.models import register_model
from robin_run_manager.outcomes import update_task_from_compute
from robin_run_manager import preparation
from robin_run_manager.preparation import prepare_run
from robin_run_manager.compute_setups import SETUP_CLASSES
from robin_run_manager.profile import Profile, ResolvedSettings
from robin_run_manager.recording_inputs import RecordingManifest
from robin_run_manager.submit import submit_run
from robin_run_manager.task_files import WorkFile, build_work_file
from robin_run_manager.versions import RELEASE_OUTPUT_VERSIONS

from compute_doubles import ScriptedCompute
from model_fixtures import read_pinned_model

FIXTURES = Path(__file__).parent / "fixtures"
OWL_CONFIGURATION = read_configuration(FIXTURES / "configuration-owl-v4.yaml")
PERCH_CONFIGURATION = read_configuration(FIXTURES / "configuration-perch-v1p8.yaml")
HEAD_CONFIGURATION = read_configuration(FIXTURES / "configuration-songbird-head-v1.yaml")
NAMESPACE = "survey"


def get_release_version(model: str) -> int:
    """Return the output version of `model` in this release."""
    return next(entry.version for entry in RELEASE_OUTPUT_VERSIONS if entry.model == model)


OWL_VERSION = get_release_version("model:owl/v4")
PERCH_VERSION = get_release_version("model:perch/v1p8")


def get_release(versions: dict[str, int]) -> tuple[ModelOutputVersion, ...]:
    """Return the release's versions, with each one that `versions` names changed."""
    return tuple(
        ModelOutputVersion(model=entry.model, version=versions.get(entry.model, entry.version))
        for entry in RELEASE_OUTPUT_VERSIONS
    )

# A request that gives nothing, as a run stores it.
NO_REQUEST = {"requests": {}, "limits": {}, "active_deadline_seconds": None}
LOCAL_SETTINGS = {
    "setup": "local",
    "compute": {"kind": "local"},
    "storage": {"kind": "local", "root": "/data/robin"},
    "request": NO_REQUEST,
    "resources": {},
}
KUBERNETES_SETTINGS = {
    "setup": "cluster",
    "compute": {"kind": "kubernetes", "namespace": "robin", "s3_secret_name": "robin-s3"},
    "storage": {"kind": "s3", "root": "s3://robin/", "endpoint": "https://s3.example"},
    "request": NO_REQUEST,
    "resources": {},
}


def get_fixed_settings(settings) -> Callable[[ModelCard | HeadCard], ResolvedSettings]:
    """A `resolve_run_settings` for `submit_run` that gives `settings` for every model."""
    compute = settings["compute"]
    resolved = ResolvedSettings(
        setup=settings["setup"],
        target_compute={
            name: compute[name] for name in SETUP_CLASSES[compute["kind"]].TARGET_FIELDS
        },
        storage=settings["storage"],
        execution_settings=settings,
    )
    return lambda card: resolved


def get_task_setup(database, task_id):
    """The setup of a pass that handles the task's run, with local task storage: what
    `get_setup_query_parameters` gives for a profile that matches the run."""
    with transaction(database, read_only=True) as connection:
        settings = connection.execute(
            "SELECT r.execution_settings FROM tasks t JOIN runs r USING (run_id) "
            "WHERE t.task_id = %s",
            (task_id,),
        ).fetchone()["execution_settings"]
    resolved = get_fixed_settings(settings)(None)
    return {
        "setup": resolved.setup,
        "target_compute": Jsonb(resolved.target_compute),
        "storage": Jsonb(resolved.storage),
        "storage_kinds": ["local"],
    }
# The models of the fixture configurations.
# The fixture head has no entry of its own; its runtime entry covers it.
FIXTURE_MODELS = {"owl/v4": {}, "perch/v1p8": {}, "head_runtime:onnx": {}}


def make_compute_section(models=None, **setup):
    """A profile's compute section with one setup, `local`, and the fixture models."""
    return {
        "setups": {"local": {"kind": "local", **setup}},
        "models": FIXTURE_MODELS if models is None else models,
    }


def get_local_profile(root):
    """A profile with one local setup and local storage at `root`. Its database is
    never opened."""
    return Profile.model_validate({
        "database": {"host": "localhost", "dbname": "robin", "user": "robin", "password": "x"},
        "compute": make_compute_section(),
        "storage": {"kind": "local", "root": root},
    })


def get_local_setup(root):
    """The setup of a pass with the local profile at `root` and local task storage. It
    matches the runs of `add_queued_tasks` with the same root."""
    return get_setup_query_parameters(get_local_profile(root), "local", {"local"})


def register_fixture_models(database: Database) -> None:
    for name in ("owl-v4", "perch-v1p8", "songbird-head-v1"):
        register_model(database, read_pinned_model(name), actor="ana")


def make_recording_manifest(values) -> RecordingManifest:
    recordings = tuple(
        RequestedRecording(namespace=NAMESPACE, value=value, audio_uri=f"s3://audio/{value}.wav")
        for value in values
    )
    provenance = {"input": "recordings", "file_sha256": "sha256:" + "0" * 64, "file_size_bytes": 1}
    return RecordingManifest(recordings=recordings, provenance=provenance)


def submit(
    database: Database,
    values,
    configuration: UnresolvedConfiguration = OWL_CONFIGURATION,
    *,
    actor: str = "ana",
    release_versions=RELEASE_OUTPUT_VERSIONS,
    execution_settings=LOCAL_SETTINGS,
) -> UUID:
    return submit_run(
        database,
        preset=None,
        configuration=configuration,
        recordings=make_recording_manifest(values),
        resolve_run_settings=get_fixed_settings(execution_settings),
        actor=actor,
        release_versions=release_versions,
    ).run_id


RESERVED_STATES = ("submitting", "submitted", "running", "finalizing", "succeeded")
TASK_FAILURE = {"reason": "no_result", "message": "The task ended with no result.", "detail": None}
RECORDING_FAILURE = {
    "scope": "recording", "code": "audio_unreadable", "stage": "decode",
    "message": "The audio cannot be read.",
}
CONTRACT_IDS = {
    "embeddings": "robin.embeddings.parquet/1",
    "scores": "robin.scores.parquet/1",
    "detections": "robin.detections.parquet/1",
}


def add_task(database: Database, run_id: UUID, state: str = "succeeded", **columns) -> UUID:
    """A task of the run in `state`, with the columns that the state needs.

    A task past `queued` has a reservation, and a failed task has a failure. `columns`
    gives other columns, or replaces these values. A mapping is written as JSON.
    """
    values = {}
    if state in RESERVED_STATES:
        values["reserved_at"] = datetime.now(UTC)
        values["work_file_digest"] = "sha256:" + "2" * 64
    if state == "failed":
        values["failure"] = TASK_FAILURE
    values.update(columns)
    values = {
        name: Json(value) if isinstance(value, dict) else value for name, value in values.items()
    }
    names = ["run_id", "state", "created_by", *values]
    with transaction(database) as connection:
        return connection.execute(
            f"INSERT INTO tasks ({', '.join(names)}) VALUES ({', '.join(['%s'] * len(names))}) "
            "RETURNING task_id",
            (run_id, state, "ana", *values.values()),
        ).fetchone()["task_id"]


def set_outcome(
    database: Database, run_id: UUID, value: str, state: str, *, task_id: UUID | None = None
) -> None:
    """Write the outcome of one recording of the run, with the run's configuration and versions.

    A skipped recording is `in_progress`, and a failed one has a failure of its own.
    """
    skip_reason = "in_progress" if state == "skipped" else None
    failure = Json(RECORDING_FAILURE) if state == "failed" else None
    with transaction(database) as connection:
        connection.execute(
            "INSERT INTO recording_outcomes (run_id, namespace, value, configuration_digest, "
            "output_versions, state, skip_reason, task_id, failure) "
            "SELECT run_id, %s, %s, configuration_digest, output_versions, %s, %s, %s, %s "
            "FROM inference_runs WHERE run_id = %s "
            "ON CONFLICT (run_id, namespace, value) "
            "DO UPDATE SET state = EXCLUDED.state, failure = EXCLUDED.failure",
            (NAMESPACE, value, state, skip_reason, task_id, failure, run_id),
        )


def add_finished_run(
    database: Database,
    values,
    configuration: UnresolvedConfiguration = OWL_CONFIGURATION,
    state: str = "covered",
    **submit_options,
) -> UUID:
    """A ready run whose one task has the outcome `state` for each of `values`."""
    run_id = submit(database, values, configuration, **submit_options)
    task_id = add_task(database, run_id)
    with transaction(database) as connection:
        connection.execute("UPDATE runs SET state = 'ready' WHERE run_id = %s", (run_id,))
    for value in values:
        set_outcome(database, run_id, value, state, task_id=task_id)
    return run_id


def add_output_file(
    database: Database, run_id: UUID, value: str, kind: str = "embeddings", uri: str | None = None
) -> int:
    with transaction(database) as connection:
        task_id = connection.execute(
            "SELECT task_id FROM tasks WHERE run_id = %s LIMIT 1", (run_id,)
        ).fetchone()["task_id"]
        return connection.execute(
            "INSERT INTO output_files (run_id, task_id, namespace, value, kind, contract_id, "
            "uri, checksum) VALUES (%s, %s, %s, %s, %s, 'robin.embeddings.parquet/1', %s, %s) "
            "RETURNING file_id",
            (
                run_id, task_id, NAMESPACE, value, kind,
                uri or f"s3://out/{run_id}/{value}.parquet", "sha256:" + "1" * 64,
            ),
        ).fetchone()["file_id"]


def add_covered_result(
    database: Database, run_id: UUID, value: str, files=("scores",)
) -> UUID:
    """Make the run ready and give `value` a covered outcome, from a new succeeded task
    that wrote one output file of each kind in `files`. Returns the task's ID."""
    task_id = add_task(database, run_id)
    with transaction(database) as connection:
        connection.execute("UPDATE runs SET state = 'ready' WHERE run_id = %s", (run_id,))
        for kind in files:
            connection.execute(
                "INSERT INTO output_files (run_id, task_id, namespace, value, kind, "
                "contract_id, uri, checksum) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    run_id, task_id, NAMESPACE, value, kind, CONTRACT_IDS[kind],
                    f"s3://out/{run_id}/{value}.{kind}.parquet", "sha256:" + "1" * 64,
                ),
            )
    set_outcome(database, run_id, value, "covered", task_id=task_id)
    return task_id


def get_current_files(database: Database) -> list[dict]:
    """Every row of `current_files`, sorted by recording, configuration, and kind."""
    with transaction(database, read_only=True) as connection:
        return connection.execute(
            "SELECT * FROM current_files ORDER BY namespace, value, configuration_digest, kind"
        ).fetchall()


def cancel(database: Database, run_id: UUID) -> None:
    with transaction(database) as connection:
        connection.execute(
            "UPDATE runs SET cancelled_at = now(), cancelled_by = 'ana' WHERE run_id = %s",
            (run_id,),
        )


def withdraw(database: Database, run_id: UUID) -> None:
    with transaction(database) as connection:
        connection.execute(
            "UPDATE runs SET withdrawn_at = now(), withdrawn_by = 'ana' WHERE run_id = %s",
            (run_id,),
        )
        connection.execute(
            "UPDATE recording_outcomes SET state = 'withdrawn' "
            "WHERE run_id = %s AND state IN ('pending', 'covered')",
            (run_id,),
        )


def wait_for_lock_wait(database: Database, timeout_s: float = 10) -> None:
    """Return when a session of this database waits for a lock. Fail after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with transaction(database, read_only=True) as connection:
            waiting = connection.execute(
                "SELECT count(*) AS n FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            ).fetchone()["n"]
        if waiting:
            return
        time.sleep(0.01)
    raise AssertionError(f"no session waited for a lock within {timeout_s} s")


@contextmanager
def hold_preparation(database: Database, run_id: UUID) -> Iterator[None]:
    """Prepare the run in a transaction that commits when the block ends.

    Until then, the transaction holds every lock that preparing the run takes.
    """
    with transaction(database) as connection:
        prepared = preparation._prepare_once(connection, run_id, 100, RELEASE_OUTPUT_VERSIONS)
        assert prepared is not None and prepared.state == "ready"
        yield


def get_outcomes(database: Database, run_id: UUID) -> dict[str, dict]:
    """The run's outcome rows, by value."""
    with transaction(database, read_only=True) as connection:
        rows = connection.execute(
            "SELECT value, state, skip_reason, task_id, input_file_id FROM recording_outcomes "
            "WHERE run_id = %s",
            (run_id,),
        ).fetchall()
    return {row["value"]: row for row in rows}


def get_output_file_facts(
    database: Database, task_id: UUID
) -> dict[tuple[str, str], tuple[int | None, int | None]]:
    """The size and row count of each output file of the task, by value and kind."""
    with transaction(database, read_only=True) as connection:
        rows = connection.execute(
            "SELECT value, kind, size_bytes, rows FROM output_files WHERE task_id = %s",
            (task_id,),
        ).fetchall()
    return {(row["value"], row["kind"]): (row["size_bytes"], row["rows"]) for row in rows}


def get_silence_facts(database: Database, task_id: UUID) -> dict[str, tuple]:
    """The silent window count and silent ranges of each recording of the task, by value."""
    with transaction(database, read_only=True) as connection:
        rows = connection.execute(
            "SELECT value, silent_windows, silent_ranges FROM recording_outcomes "
            "WHERE task_id = %s",
            (task_id,),
        ).fetchall()
    return {row["value"]: (row["silent_windows"], row["silent_ranges"]) for row in rows}


def get_coverage_facts(database: Database, task_id: UUID) -> dict[str, tuple]:
    """The window facts and audio checksum of each recording of the task, by value:
    windows completed, first window start, last window end, and input checksum."""
    with transaction(database, read_only=True) as connection:
        rows = connection.execute(
            "SELECT value, windows_completed, first_window_start_s, last_window_end_s, "
            "input_checksum FROM recording_outcomes WHERE task_id = %s",
            (task_id,),
        ).fetchall()
    return {
        row["value"]: (
            row["windows_completed"], row["first_window_start_s"], row["last_window_end_s"],
            row["input_checksum"],
        )
        for row in rows
    }


def get_run_row(database: Database, run_id: UUID) -> dict:
    with transaction(database, read_only=True) as connection:
        return connection.execute(
            "SELECT * FROM runs WHERE run_id = %s", (run_id,)
        ).fetchone()


def get_tasks(database: Database, run_id: UUID) -> list[dict]:
    """The run's tasks in list order, each with the values it holds, sorted."""
    with transaction(database, read_only=True) as connection:
        rows = connection.execute(
            "SELECT t.task_id, t.state, t.created_by, "
            "array_remove(array_agg(o.value ORDER BY o.namespace, o.value), NULL) AS values "
            "FROM tasks t LEFT JOIN recording_outcomes o ON o.task_id = t.task_id "
            "WHERE t.run_id = %s GROUP BY t.task_id ORDER BY t.created_at, t.task_id",
            (run_id,),
        ).fetchall()
    return rows


def add_queued_tasks(
    database, values, *, root, actor="ana", size=1, versions=None,
    configuration=OWL_CONFIGURATION, **frozen,
):
    """A prepared run of `values`, cut into tasks of `size`. Returns the run and its tasks.

    `frozen` replaces fields of the run's execution settings, such as `request`.
    """
    release_versions = versions or RELEASE_OUTPUT_VERSIONS
    settings = {**LOCAL_SETTINGS, "storage": {"kind": "local", "root": root}, **frozen}
    run_id = submit(
        database, values, configuration, actor=actor, execution_settings=settings,
        release_versions=release_versions,
    )
    prepare_run(database, run_id, recordings_per_task=size, release_versions=release_versions)
    return run_id, [task["task_id"] for task in get_tasks(database, run_id)]


def get_task(database, task_id) -> dict:
    with transaction(database, read_only=True) as connection:
        return connection.execute(
            "SELECT * FROM tasks WHERE task_id = %s", (task_id,)
        ).fetchone()


def count_in_flight(database) -> int:
    with transaction(database, read_only=True) as connection:
        return connection.execute(
            "SELECT count(*) AS n FROM tasks "
            "WHERE state IN ('submitting', 'submitted', 'running')"
        ).fetchone()["n"]


def set_execution_settings(database, run_id, settings) -> None:
    with transaction(database) as connection:
        connection.execute(
            "UPDATE runs SET execution_settings = %s WHERE run_id = %s", (Json(settings), run_id)
        )


ROBIN_RELEASE = "robin@sha256:" + "d" * 64
RESULT_STARTED = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)
INPUT_FAILURE = FailureReport(code="input_unavailable", stage="acquire_input", detail="gone")


def get_work_file(database: Database, task_id: UUID) -> WorkFile:
    with transaction(database, read_only=True) as connection:
        return build_work_file(connection, task_id)


def build_completed(
    work_file: WorkFile,
    failed=(),
    input_checksum: str | None = None,
    silence: Mapping[str, SilentWindows] | None = None,
    all_silent=(),
) -> InferenceCompleted:
    """A completed result of the work file's task. Each recording whose value is not in
    `failed` is covered, with one scores file under the task's output root. Each
    covered recording has `input_checksum` as its audio checksum, and the silent windows
    that `silence` gives for its value. Each recording in `all_silent` is covered with 3
    silent windows and no file."""
    task = work_file.task
    silence = dict(silence or {})
    for value in all_silent:
        silence[value] = SilentWindows(count=3, ranges=((0.0, 9.0),))
    covered = [one for one in task.work.recordings if one.value not in failed]
    scored = [one for one in covered if one.value not in all_silent]
    return InferenceCompleted(
        schema_version="robin.inference-result/1",
        work_digest=work_digest(task.work),
        recipe=recipe(task.work.model.card, task.work.settings),
        model=task.work.model,
        window_geometry={"window_duration": 3.0, "window_overlap": 0.0, "pad": "drop"},
        resolved_scores_request=task.work.outputs[0],
        artifacts=tuple(
            ArtifactRecord(
                kind="scores",
                contract_id="robin.scores.parquet/1",
                namespace=one.namespace,
                value=one.value,
                uri=f"{task.output_root}/scores/{one.value}.parquet",
                checksum="sha256:" + "e" * 64,
                size_bytes=100,
                rows=3,
            )
            for one in scored
        ),
        coverage=tuple(
            RecordingCoverage(
                namespace=one.namespace, value=one.value, windows_completed=3,
                score_rows=0 if one.value in all_silent else 3,
                embedding_rows=0, detection_rows=0, first_window_start_s=0.0,
                last_window_end_s=9.0, input_checksum=input_checksum,
                silence=silence.get(one.value),
            )
            for one in covered
        ),
        failed=tuple(
            RecordingFailed(namespace=one.namespace, value=one.value, failure=INPUT_FAILURE)
            for one in task.work.recordings
            if one.value in failed
        ),
    )


def build_task_result(work_file: WorkFile, outcome, **fields) -> InferenceTaskResult:
    """A result of the work file's task with `outcome`. `fields` replace its other values."""
    values = {
        "schema_version": "robin.inference-task-result/1",
        "task_id": work_file.task.task_id,
        "work_file_digest": work_file.digest,
        "robin_release": ROBIN_RELEASE,
        "started_at": RESULT_STARTED,
        "finished_at": RESULT_STARTED,
        "result": outcome,
    }
    return InferenceTaskResult(**(values | fields))


def write_task_result(work_file: WorkFile, result: InferenceTaskResult | bytes) -> None:
    """Write `result.json` in the task's folder, as the worker does at its end."""
    path = get_local_path(work_file.work_uri).with_name("result.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = result if isinstance(result, bytes) else result.model_dump_json().encode()
    path.write_bytes(data)


def add_submitted_task(
    database, root, values=("a", "b"), *, actor="ana", configuration=OWL_CONFIGURATION
):
    """A submitted task of a new run that holds `values`. Gives the task and its compute."""
    _, [task_id] = add_queued_tasks(
        database, list(values), root=root, actor=actor, size=len(values),
        configuration=configuration,
    )
    reserve_tasks(
        database, actor=actor, profile=get_local_profile(root), setup="local",
        storage_kinds={"local"},
    )
    compute = ScriptedCompute()
    assert submit_reserved_task(
        database, task_id, setup=get_task_setup(database, task_id), compute=compute,
        storage=LocalTaskStorage(), split_location=split_location, storage_env_vars={},
    ) == "submitted"
    return task_id, compute


def add_finalizing_task(database, root, values=("a", "b"), configuration=OWL_CONFIGURATION):
    """A finalizing task of a new run that holds `values`. Gives the task and its work file."""
    task_id, compute = add_submitted_task(database, root, values, configuration=configuration)
    compute.script("describe", ComputeStatus(state="ended"))
    assert update_task(database, task_id, compute) == "finalizing"
    return task_id, get_work_file(database, task_id)


def update_task(database, task_id, compute, storage_env_vars=None):
    return update_task_from_compute(
        database, task_id, setup=get_task_setup(database, task_id), compute=compute,
        storage_env_vars=storage_env_vars or {},
    )
