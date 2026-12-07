"""What each `robin` command runs, and the result that it gives.

Each handler takes a `Context` and the parsed arguments, and returns an `Output`.
"""

import json
from datetime import UTC, datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from robin_cli.catalog import get_manifest_from_catalog, parse_selection
from robin_run_manager import migrations, models, presets, reconcile, runs, submit, withdrawal
from robin_run_manager.compose import Services
from robin_run_manager.configuration import read_configuration
from robin_run_manager.errors import (
    INVALID_PROFILE,
    INVALID_REQUEST,
    OperationError,
    Refused,
)
from robin_run_manager.files_index import export_index
from robin_run_manager.pages import Page
from robin_run_manager.profile import get_compute_section, resolve_run_settings
from robin_run_manager.reconcile import ReconcileReport, StepFailure
from robin_run_manager.recording_inputs import (
    RecordingManifest,
    read_recordings_file,
    read_uris_file,
)

MODEL_COLUMNS = ("MODEL", "KIND", "CARD_DIGEST")
PRESET_COLUMNS = ("NAME", "MODEL", "CONFIGURATION_DIGEST")
RUN_COLUMNS = ("RUN", "STATUS", "SUBMITTED_BY", "CREATED_AT", "RECORDINGS")
RECORDING_COLUMNS = ("NAMESPACE", "VALUE", "STATE", "SKIP_REASON", "SILENT_S")
TASK_COLUMNS = ("TASK", "STATE", "RECORDINGS", "REASON")


@dataclass(frozen=True)
class Output:
    """A command's result. With --json, `data` is printed.

    Without --json, a list command sets `columns` and `rows`, a show command sets
    `fields`, the `(name, value)` pairs to print, and other commands set `text`.
    `notice` is an extra message for people. It goes to stderr, and only without --json.
    `errors` are failures that the command reported in its result and went on past.
    The most serious of them gives the exit code.
    """

    data: Any
    text: str = ""
    notice: str | None = None
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    fields: tuple[tuple[str, str], ...] = ()
    errors: tuple[OperationError, ...] = ()


@dataclass(frozen=True)
class Context:
    """What each command gets: the services, the actor, and the selected profile.

    `actor` is the database login, which PostgreSQL has checked. `environ` holds the
    environment variables, which fill in the catalog adapter's settings.
    """

    services: Services
    actor: str
    profile: Path
    environment: str
    environ: Mapping[str, str]


def migrate(context: Context, arguments) -> Output:
    names = [migration.name for migration in migrations.migrate(context.services.database)]
    text = "\n".join(f"Applied {name}." for name in names) or "The schema is current."
    return Output(data={"applied": names}, text=text)


def whoami(context: Context, arguments) -> Output:
    database = context.services.profile.database
    data = {
        "login": context.actor,
        "host": database.host,
        "database": database.dbname,
        "profile": str(context.profile),
        "environment": context.environment,
    }
    return Output(data=data, fields=tuple(data.items()))


def register_model(context: Context, arguments) -> Output:
    if arguments.card is not None:
        card = models.read_card_file(arguments.card)
        model = models.prepare_model(
            card, dict(arguments.files), remote_files=context.services.remote_files
        )
    else:
        model = models.prepare_built_in_model(
            arguments.model, dict(arguments.files), remote_files=context.services.remote_files
        )

    registered_model = models.register_model(context.services.database, model, actor=context.actor)
    data = {
        "model_id": registered_model.model_id,
        "card_digest": registered_model.card_digest,
        "created": registered_model.created,
    }
    if registered_model.created:
        return Output(data=data, text=f"Registered {registered_model.model_id}.")
    return Output(data=data, text=f"{registered_model.model_id} was already registered.")


def list_models(context: Context, arguments) -> Output:
    return _list(
        partial(models.list_models, context.services.database),
        arguments,
        MODEL_COLUMNS,
        lambda item: (item["model_id"], item["kind"], item["card_digest"]),
    )


def show_model(context: Context, arguments) -> Output:
    return _show(models.show_model(context.services.database, arguments.id))


def create_preset(context: Context, arguments) -> Output:
    unresolved = read_configuration(arguments.configuration)
    created = presets.create_preset(
        context.services.database, arguments.name, unresolved, actor=context.actor
    )
    data = {
        "name": created.name,
        "configuration_digest": created.configuration_digest,
        "created": created.created,
    }
    if created.created:
        text = f"Created preset {created.name}: {created.configuration_digest}."
    else:
        text = f"Preset {created.name} already exists: {created.configuration_digest}."
    return Output(data=data, text=text)


def list_presets(context: Context, arguments) -> Output:
    return _list(
        partial(presets.list_presets, context.services.database),
        arguments,
        PRESET_COLUMNS,
        lambda item: (
            item["name"],
            f"{item['model_name']}/{item['model_version']}",
            item["configuration_digest"],
        ),
    )


def show_preset(context: Context, arguments) -> Output:
    return _show(presets.show_preset(context.services.database, arguments.name))


def submit_run(context: Context, arguments) -> Output:
    # Refused before the recordings are read, so that a catalog error does not hide it.
    get_compute_section(context.services.profile)
    recordings = _read_recordings(context, arguments)
    configuration = (
        read_configuration(arguments.configuration)
        if arguments.configuration is not None
        else None
    )

    submitted_run = submit.submit_run(
        context.services.database,
        preset=arguments.preset,
        configuration=configuration,
        recordings=recordings,
        resolve_run_settings=partial(
            resolve_run_settings,
            context.services.profile,
            compute=context.services.compute,
            setup=arguments.setup,
            resources=dict(arguments.resources),
        ),
        actor=context.actor,
    )
    data = {
        "run_id": str(submitted_run.run_id),
        "status": "preparing",
        "configuration_digest": submitted_run.configuration_digest,
        "recording_count": submitted_run.recording_count,
    }
    text = (
        f"Submitted run {submitted_run.run_id} with {submitted_run.recording_count} recordings. "
        "It is preparing."
    )
    return Output(data=data, text=text)


def list_runs(context: Context, arguments) -> Output:
    read = partial(
        runs.list_runs,
        context.services.database,
        submitted_by=arguments.submitted_by,
        created_after=arguments.created_after,
    )
    return _list(
        read,
        arguments,
        RUN_COLUMNS,
        lambda item: (
            item["run_id"],
            item["status"],
            item["submitted_by"],
            item["created_at"],
            str(item["recording_count"]),
        ),
    )


def show_run(context: Context, arguments) -> Output:
    return _show(runs.show_run(context.services.database, arguments.run_id))


def withdraw_runs(context: Context, arguments) -> Output:
    return _show(
        withdrawal.withdraw_runs(
            context.services.database, arguments.run_ids,
            reason=arguments.reason, actor=context.actor,
        )
    )


def list_run_recordings(context: Context, arguments) -> Output:
    read = partial(
        runs.list_run_recordings,
        context.services.database,
        arguments.run_id,
        state=arguments.state,
        skip_reason=arguments.skip_reason,
    )
    return _list(
        read,
        arguments,
        RECORDING_COLUMNS,
        lambda item: (
            item["namespace"],
            item["value"],
            item["state"] or "-",
            item["skip_reason"] or "-",
            "-" if item["silent_seconds"] is None else f"{item['silent_seconds']:g}",
        ),
    )


def list_run_tasks(context: Context, arguments) -> Output:
    return _list(
        partial(runs.list_run_tasks, context.services.database, arguments.run_id),
        arguments,
        TASK_COLUMNS,
        lambda item: (
            item["task_id"],
            item["state"],
            str(item["recording_count"]),
            "-" if item["failure"] is None else item["failure"]["reason"],
        ),
    )


def export_files(context: Context, arguments) -> Output:
    storage = context.services.profile.storage
    if storage is None:
        raise Refused(
            INVALID_PROFILE,
            "The profile has no storage section, so there is nowhere to write the "
            "current files index. Add a storage section, then run the command again.",
        )
    task_storage = context.services.task_storage["local" if storage.kind == "local" else "s3"]
    try:
        exported = export_index(
            context.services.database, task_storage, storage.root, datetime.now(UTC)
        )
    except FileExistsError:
        raise Refused(
            INVALID_REQUEST,
            "An index with this time exists already. Robin did not change the current "
            "index file. Run the command again.",
        ) from None
    data = {
        "uri": exported.uri,
        "dated_uri": exported.dated_uri,
        "rows": exported.rows,
        "checksum": exported.checksum,
    }
    rows = "1 row" if exported.rows == 1 else f"{exported.rows} rows"
    text = f"Wrote {rows} to {exported.uri}.\nThe dated copy is {exported.dated_uri}."
    return Output(data=data, text=text)


def reconcile_once(
    context: Context,
    arguments,
    *,
    should_stop: Callable[[], bool] = lambda: False,
    failures: Sequence[StepFailure] = (),
) -> Output:
    """One pass. `failures` happened before the pass, and go first in its report."""
    report = reconcile.reconcile_once(
        context.services, actor=context.actor, should_stop=should_stop
    )
    report.failures[:0] = failures
    return get_pass_output(report)


def get_pass_output(report: ReconcileReport) -> Output:
    body = report.body()
    return Output(
        data=body,
        text="\n".join([_get_report_line(body), *map(_get_failure_line, body["failures"])]),
        errors=tuple(failure.error for failure in report.failures),
    )


def _get_report_line(body: dict) -> str:
    """The counts of a pass, such as `prepared 1, launched 2, ...`. A count of tasks
    that another setup handles is shown only if it is not 0."""
    names = ["prepared", "launched", "outcomes_recorded", "released"]
    names += [name for name in ("tasks_queued_elsewhere", "tasks_active_elsewhere") if body[name]]
    counts = [f"{name.replace('_', ' ')} {body[name]}" for name in names]
    return ", ".join([*counts, f"failures {len(body['failures'])}"])


def _get_failure_line(failure: dict) -> str:
    where = [failure["step"]]
    where += [f"{name} {failure[f'{name}_id']}" for name in ("run", "task") if failure[f"{name}_id"]]
    return f"  {', '.join(where)}: {failure['message']} ({failure['reason']})"


def _read_recordings(context: Context, arguments) -> RecordingManifest:
    """The run's recordings, from whichever of --selection, --uris, or --recordings was given."""
    if arguments.selection is not None:
        selection, provenance = parse_selection(arguments.selection)
        return get_manifest_from_catalog(
            context.services.profile, context.environ, selection, provenance
        )
    if arguments.uris is not None:
        return read_uris_file(arguments.uris, arguments.namespace)
    return read_recordings_file(arguments.recordings)


def _list(
    read: Callable[..., Page],
    arguments,
    columns: tuple[str, ...],
    row: Callable[[dict], tuple[str, ...]],
) -> Output:
    if arguments.all:
        page = _read_all_pages(read, arguments.limit)
    else:
        page = read(limit=arguments.limit, cursor=arguments.cursor)
    notice = None
    if page.next_cursor is not None:
        notice = f"There are more. Show them with --cursor {page.next_cursor}"
    rows = tuple(row(item) for item in page.items)
    return Output(data=page.body(), notice=notice, columns=columns, rows=rows)


def _read_all_pages(read: Callable[..., Page], limit: int) -> Page:
    """All pages as one page. The filters stay the same on every page.

    If a page fails, nothing is printed.
    """
    items, cursor = [], None
    while True:
        page = read(limit=limit, cursor=cursor)
        items.extend(page.items)
        cursor = page.next_cursor
        if cursor is None:
            return Page(items=tuple(items), next_cursor=None)


def _show(data: dict) -> Output:
    fields = tuple(
        (name, value if isinstance(value, str) else json.dumps(value, indent=2))
        for name, value in data.items()
    )
    return Output(data=data, fields=fields)
