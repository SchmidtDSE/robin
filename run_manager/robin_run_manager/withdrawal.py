"""Withdraw finished runs, so that their results stop being current.

Withdrawal changes no output file and no `output_files` row. It sets who withdrew the
run, when, and why, and marks the run's covered recordings `withdrawn`.
"""

from collections.abc import Sequence
from typing import NoReturn
from uuid import UUID

import psycopg

from robin_run_manager.database import Database, transaction
from robin_run_manager.errors import (
    INVALID_REQUEST,
    NOT_FOUND,
    RUN_HAS_DEPENDENTS,
    RUN_NOT_FINISHED,
    Refused,
)
from robin_run_manager.runs import parse_storable_text
from robin_run_manager.status import ACTIVE_TASK_STATES

REASON_MAX_LENGTH = 500


def withdraw_runs(
    database: Database, run_ids: Sequence[str], *, reason: str, actor: str
) -> dict:
    """Withdraw every run in `run_ids` in one transaction, or, if one is refused, none.

    Returns `{"runs": [...]}`, with one entry for each distinct run, in the order given.
    A run that is already withdrawn keeps its first withdrawal, and its entry says
    `already_withdrawn`. Raises `Refused`: `invalid_request` for no run or a bad
    reason, `not_found` for an unknown run, `run_not_finished` for a run with work
    left, and `run_has_dependents` for a run whose files another run still uses.
    """
    reason = _parse_reason(reason)
    run_uuids = _parse_run_ids(run_ids)
    with transaction(database) as connection:
        # Use `FOR UPDATE`, not a weaker lock. It must conflict with the lock that
        # recording an outcome takes (`FOR NO KEY UPDATE`), and with the lock that a head
        # preparation takes on its backbone runs (`FOR KEY SHARE`). Then no outcome and
        # no pin is added after the checks below. Lock in order of run ID, so that two
        # calls that share runs cannot deadlock.
        rows = connection.execute(
            "SELECT run_id, state, withdrawn_at, withdrawn_by, withdrawn_reason FROM runs "
            "WHERE run_id = ANY(%s) ORDER BY run_id FOR UPDATE",
            (run_uuids,),
        ).fetchall()
        rows_by_id = {row["run_id"]: row for row in rows}
        for run_id in run_uuids:
            if run_id not in rows_by_id:
                _refuse_unknown_run(str(run_id))
        to_withdraw = [row for row in rows if row["withdrawn_at"] is None]
        withdraw_ids = [row["run_id"] for row in to_withdraw]
        for row in to_withdraw:
            _check_finished(connection, row)
            _check_no_dependents(connection, row, withdraw_ids)
        withdrawn_rows, recording_counts = _mark_withdrawn(
            connection, withdraw_ids, reason, actor
        )
    rows_by_id |= withdrawn_rows
    return {
        "runs": [
            _summarize_withdrawal(
                rows_by_id[run_id],
                withdrawn_recordings=recording_counts.get(run_id, 0),
                already_withdrawn=run_id not in withdrawn_rows,
            )
            for run_id in run_uuids
        ]
    }


def _parse_reason(reason: str) -> str:
    """Return the reason, trimmed. Raise `invalid_request` if it is empty, too long, or
    not storable."""
    trimmed = reason.strip()
    if not 1 <= len(trimmed) <= REASON_MAX_LENGTH:
        raise Refused(
            INVALID_REQUEST,
            f"A withdrawal reason must have 1 to {REASON_MAX_LENGTH} characters.",
            details={"field": "reason"},
        )
    try:
        return parse_storable_text(trimmed)
    except ValueError:
        raise Refused(
            INVALID_REQUEST, "A withdrawal reason cannot hold a NUL or a lone surrogate.",
            details={"field": "reason"},
        ) from None


def _parse_run_ids(run_ids: Sequence[str]) -> list[UUID]:
    """Return the distinct run IDs, in the order given. Raise `not_found` for one that is
    not a run ID, and `invalid_request` for none."""
    if not run_ids:
        raise Refused(INVALID_REQUEST, "Give at least one run to withdraw.")
    parsed = []
    for run_id in run_ids:
        try:
            parsed.append(UUID(run_id))
        except ValueError:
            _refuse_unknown_run(run_id)
    return list(dict.fromkeys(parsed))


def _refuse_unknown_run(run_id: str) -> NoReturn:
    raise Refused(
        NOT_FOUND, f"There is no run {run_id}. No run was withdrawn.",
        details={"run_id": run_id},
    )


def _check_finished(connection: psycopg.Connection, run: dict) -> None:
    """Raise `run_not_finished` if the run is preparing, or has a task or a recording
    with work left."""
    counts = connection.execute(
        "SELECT "
        "(SELECT count(*) FROM tasks WHERE run_id = %(run_id)s AND state = 'queued') AS queued, "
        "(SELECT count(*) FROM tasks WHERE run_id = %(run_id)s AND state = ANY(%(active)s)) "
        "AS active, "
        "(SELECT count(*) FROM recording_outcomes WHERE run_id = %(run_id)s "
        "AND state = 'pending') AS pending",
        {"run_id": run["run_id"], "active": list(ACTIVE_TASK_STATES)},
    ).fetchone()
    preparing = run["state"] == "preparing"
    if preparing or any(counts.values()):
        raise Refused(
            RUN_NOT_FINISHED,
            f"Run {run['run_id']} has work left, so it cannot be withdrawn. "
            "No run was withdrawn.",
            details={
                "run_id": str(run["run_id"]),
                "preparing": preparing,
                "queued_tasks": counts["queued"],
                "active_tasks": counts["active"],
                "pending_recordings": counts["pending"],
            },
        )


def _check_no_dependents(
    connection: psycopg.Connection, run: dict, withdraw_ids: list[UUID]
) -> None:
    """Raise `run_has_dependents` if a pending or covered recording of another run, not
    withdrawn and not in this call, uses one of the run's output files.

    A pending recording counts, because its run can still record a result from the file.
    """
    rows = connection.execute(
        "SELECT DISTINCT o.run_id FROM recording_outcomes o "
        "JOIN output_files f ON f.file_id = o.input_file_id "
        "JOIN runs r ON r.run_id = o.run_id "
        "WHERE f.run_id = %s AND o.state IN ('pending', 'covered') "
        "AND r.withdrawn_at IS NULL AND NOT o.run_id = ANY(%s) ORDER BY o.run_id",
        (run["run_id"], withdraw_ids),
    ).fetchall()
    if rows:
        dependents = [str(row["run_id"]) for row in rows]
        raise Refused(
            RUN_HAS_DEPENDENTS,
            f"Other runs use the files of run {run['run_id']}: {', '.join(dependents)}. "
            "Withdraw them first, or in the same call. A run with work left must finish "
            "before it can be withdrawn. No run was withdrawn.",
            details={"run_id": str(run["run_id"]), "runs": dependents},
        )


def _mark_withdrawn(
    connection: psycopg.Connection, run_ids: list[UUID], reason: str, actor: str
) -> tuple[dict[UUID, dict], dict[UUID, int]]:
    """Withdraw the runs and their covered recordings. Return each run's new row, and
    the number of recordings withdrawn for each run, both by run ID."""
    if not run_ids:
        return {}, {}
    rows = connection.execute(
        "UPDATE runs SET withdrawn_at = now(), withdrawn_by = %s, withdrawn_reason = %s "
        "WHERE run_id = ANY(%s) "
        "RETURNING run_id, withdrawn_at, withdrawn_by, withdrawn_reason",
        (actor, reason, run_ids),
    ).fetchall()
    counts = connection.execute(
        "WITH changed AS (UPDATE recording_outcomes SET state = 'withdrawn' "
        "WHERE run_id = ANY(%s) AND state = 'covered' RETURNING run_id) "
        "SELECT run_id, count(*) AS count FROM changed GROUP BY run_id",
        (run_ids,),
    ).fetchall()
    return (
        {row["run_id"]: row for row in rows},
        {row["run_id"]: row["count"] for row in counts},
    )


def _summarize_withdrawal(
    row: dict, *, withdrawn_recordings: int, already_withdrawn: bool
) -> dict:
    return {
        "run_id": str(row["run_id"]),
        "withdrawn_at": row["withdrawn_at"].isoformat(),
        "withdrawn_by": row["withdrawn_by"],
        "withdrawn_reason": row["withdrawn_reason"],
        "withdrawn_recordings": withdrawn_recordings,
        "already_withdrawn": already_withdrawn,
    }
