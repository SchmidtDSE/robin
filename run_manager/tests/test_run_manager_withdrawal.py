"""Withdrawing finished runs, so that their results stop being current."""

import threading

import pytest

from robin_run_manager.database import transaction
from robin_run_manager.errors import (
    INVALID_REQUEST,
    NOT_FOUND,
    RUN_HAS_DEPENDENTS,
    RUN_NOT_FINISHED,
    Refused,
)
from robin_run_manager.preparation import prepare_run
from robin_run_manager.withdrawal import withdraw_runs
from run_fixtures import (
    HEAD_CONFIGURATION,
    OWL_VERSION,
    PERCH_CONFIGURATION,
    add_covered_result,
    add_finished_run,
    add_output_file,
    add_task,
    get_current_files,
    get_outcomes,
    get_release,
    get_run_row,
    register_fixture_models,
    set_outcome,
    submit,
    wait_for_lock_wait,
)


@pytest.fixture
def registered(migrated_database):
    register_fixture_models(migrated_database)
    return migrated_database


def call_withdraw_runs(database, *run_ids, reason="bad input", actor="ana") -> dict:
    return withdraw_runs(database, [str(run_id) for run_id in run_ids], reason=reason, actor=actor)


def get_refusal(database, *run_ids, reason="bad input") -> Refused:
    with pytest.raises(Refused) as refused:
        call_withdraw_runs(database, *run_ids, reason=reason)
    return refused.value


def get_states(database, run_id) -> dict[str, str]:
    return {value: row["state"] for value, row in get_outcomes(database, run_id).items()}


def add_head_run_on(database, backbone, value="a", state="covered"):
    """A head run whose outcome of `value`, in `state`, pins the backbone's file."""
    file_id = add_output_file(database, backbone, value)
    head = add_finished_run(database, [value], HEAD_CONFIGURATION, state=state)
    with transaction(database) as connection:
        connection.execute(
            "UPDATE recording_outcomes SET input_file_id = %s WHERE run_id = %s",
            (file_id, head),
        )
    return head


def make_preparing(database):
    return submit(database, ["a"])


def make_queued_task(database):
    run_id = add_finished_run(database, ["a"])
    add_task(database, run_id, "queued")
    return run_id


def make_running_task(database):
    run_id = add_finished_run(database, ["a"])
    add_task(database, run_id, "running")
    return run_id


def make_pending_outcome(database):
    return add_finished_run(database, ["a"], state="pending")


def test_withdrawal_marks_covered_recordings_withdrawn_and_records_who_when_and_why(registered):
    run_id = add_finished_run(registered, ["a", "b"])

    result = call_withdraw_runs(registered, run_id, reason="bad input", actor="ana")

    assert get_states(registered, run_id) == {"a": "withdrawn", "b": "withdrawn"}
    row = get_run_row(registered, run_id)
    assert (row["withdrawn_by"], row["withdrawn_reason"]) == ("ana", "bad input")
    assert result["runs"] == [{
        "run_id": str(run_id),
        "withdrawn_at": row["withdrawn_at"].isoformat(),
        "withdrawn_by": "ana",
        "withdrawn_reason": "bad input",
        "withdrawn_recordings": 2,
        "already_withdrawn": False,
    }]


def test_withdrawal_removes_the_run_from_current_files(registered):
    run_id = submit(registered, ["a"])
    add_covered_result(registered, run_id, "a")

    call_withdraw_runs(registered, run_id)

    assert get_current_files(registered) == []


def test_an_older_result_becomes_current_again_and_not_up_to_date(registered):
    older = submit(registered, ["a"])
    add_covered_result(registered, older, "a")
    newer = submit(registered, ["a"], release_versions=get_release({"model:owl/v4": OWL_VERSION + 1}))
    add_covered_result(registered, newer, "a")

    call_withdraw_runs(registered, newer)

    assert [(row["run_id"], row["up_to_date"]) for row in get_current_files(registered)] == [
        (older, False)
    ]


def test_a_new_run_claims_a_recording_whose_result_was_withdrawn(registered):
    withdrawn = add_finished_run(registered, ["a"])
    call_withdraw_runs(registered, withdrawn)
    run_id = submit(registered, ["a"])

    prepare_run(registered, run_id, recordings_per_task=10)

    assert get_states(registered, run_id) == {"a": "pending"}


def test_only_covered_outcomes_are_withdrawn(registered):
    run_id = submit(registered, ["a", "b", "c", "d"])
    task_id = add_task(registered, run_id)
    with transaction(registered) as connection:
        connection.execute("UPDATE runs SET state = 'ready' WHERE run_id = %s", (run_id,))
    for value, state in [("a", "covered"), ("b", "failed"), ("c", "skipped"), ("d", "released")]:
        set_outcome(registered, run_id, value, state, task_id=task_id)

    result = call_withdraw_runs(registered, run_id)

    assert get_states(registered, run_id) == {
        "a": "withdrawn", "b": "failed", "c": "skipped", "d": "released",
    }
    assert result["runs"][0]["withdrawn_recordings"] == 1


def test_withdrawing_again_changes_nothing_and_keeps_the_first_reason(registered):
    run_id = add_finished_run(registered, ["a"])
    first = call_withdraw_runs(registered, run_id, reason="first", actor="ana")["runs"][0]

    again = call_withdraw_runs(registered, run_id, reason="second", actor="bo")["runs"][0]

    assert again == first | {"withdrawn_recordings": 0, "already_withdrawn": True}
    assert get_run_row(registered, run_id)["withdrawn_reason"] == "first"


@pytest.mark.parametrize(
    "make_run", [make_preparing, make_queued_task, make_running_task, make_pending_outcome]
)
def test_a_run_with_work_left_is_refused(registered, make_run):
    run_id = make_run(registered)
    states = get_states(registered, run_id)

    refusal = get_refusal(registered, run_id)

    assert refusal.reason == RUN_NOT_FINISHED
    assert refusal.details["run_id"] == str(run_id)
    assert get_run_row(registered, run_id)["withdrawn_at"] is None
    assert get_states(registered, run_id) == states


@pytest.mark.parametrize("state", ["covered", "pending"])
def test_a_run_whose_files_a_head_run_uses_is_refused(registered, state):
    backbone = add_finished_run(registered, ["a"], PERCH_CONFIGURATION)
    head = add_head_run_on(registered, backbone, state=state)

    refusal = get_refusal(registered, backbone)

    assert refusal.reason == RUN_HAS_DEPENDENTS
    assert refusal.details == {"run_id": str(backbone), "runs": [str(head)]}
    assert get_states(registered, backbone) == {"a": "covered"}


def test_a_withdrawn_head_run_does_not_block_its_backbone(registered):
    backbone = add_finished_run(registered, ["a"], PERCH_CONFIGURATION)
    head = add_head_run_on(registered, backbone)
    call_withdraw_runs(registered, head)

    call_withdraw_runs(registered, backbone)

    assert get_states(registered, backbone) == {"a": "withdrawn"}


def test_a_head_run_and_its_backbone_withdraw_together_in_one_call(registered):
    backbone = add_finished_run(registered, ["a"], PERCH_CONFIGURATION)
    head = add_head_run_on(registered, backbone)

    call_withdraw_runs(registered, backbone, head)

    assert get_states(registered, backbone) == {"a": "withdrawn"}
    assert get_states(registered, head) == {"a": "withdrawn"}


def test_several_runs_are_withdrawn_in_one_call_in_the_order_given(registered):
    first = add_finished_run(registered, ["a"])
    second = add_finished_run(registered, ["b"])
    ordered = sorted([first, second], reverse=True)

    result = call_withdraw_runs(registered, *ordered)

    assert [run["run_id"] for run in result["runs"]] == [str(run_id) for run_id in ordered]
    assert all(get_run_row(registered, run_id)["withdrawn_at"] for run_id in ordered)


def test_one_refused_run_leaves_every_run_of_the_call_as_it_was(registered):
    finished = add_finished_run(registered, ["a"])
    preparing = submit(registered, ["b"])

    refusal = get_refusal(registered, finished, preparing)

    assert refusal.reason == RUN_NOT_FINISHED
    assert refusal.details["run_id"] == str(preparing)
    assert get_run_row(registered, finished)["withdrawn_at"] is None
    assert get_states(registered, finished) == {"a": "covered"}


def test_a_run_given_twice_is_withdrawn_once(registered):
    run_id = add_finished_run(registered, ["a"])

    result = call_withdraw_runs(registered, run_id, run_id)

    assert [(run["run_id"], run["withdrawn_recordings"]) for run in result["runs"]] == [
        (str(run_id), 1)
    ]


def test_no_run_is_refused(registered):
    assert get_refusal(registered).reason == INVALID_REQUEST


@pytest.mark.parametrize("reason", ["", "   ", "x" * 501, "a\x00b"])
def test_an_empty_or_unstorable_reason_is_refused(registered, reason):
    run_id = add_finished_run(registered, ["a"])

    assert get_refusal(registered, run_id, reason=reason).reason == INVALID_REQUEST
    assert get_run_row(registered, run_id)["withdrawn_at"] is None


@pytest.mark.parametrize("run_id", ["00000000-0000-0000-0000-000000000000", "not-a-run"])
def test_an_unknown_run_is_refused(registered, run_id):
    assert get_refusal(registered, run_id).reason == NOT_FOUND


def start_withdrawal(database, run_id, refusals) -> threading.Thread:
    """Start withdrawing the run in a thread. The thread adds a refusal's reason to `refusals`."""

    def withdraw_and_keep_the_refusal():
        try:
            call_withdraw_runs(database, run_id)
        except Refused as refused:
            refusals.append(refused.reason)

    worker = threading.Thread(target=withdraw_and_keep_the_refusal)
    worker.start()
    return worker


def test_withdrawal_locks_the_run_before_it_checks_for_work(registered):
    run_id = add_finished_run(registered, ["a"])
    refusals = []
    worker = None
    try:
        with transaction(registered) as connection:
            connection.execute("SELECT 1 FROM runs WHERE run_id = %s FOR UPDATE", (run_id,))
            worker = start_withdrawal(registered, run_id, refusals)
            wait_for_lock_wait(registered)
            # A late outcome, recorded while the run is locked: the withdrawal must see it.
            connection.execute(
                "UPDATE recording_outcomes SET state = 'pending' WHERE run_id = %s", (run_id,)
            )
    finally:
        if worker is not None:
            worker.join(timeout=10)

    assert not worker.is_alive()
    assert refusals == [RUN_NOT_FINISHED]
    assert get_states(registered, run_id) == {"a": "pending"}


def test_withdrawal_waits_for_a_head_preparation_and_then_sees_its_pin(registered):
    backbone = add_finished_run(registered, ["a"], PERCH_CONFIGURATION)
    file_id = add_output_file(registered, backbone, "a")
    head = add_finished_run(registered, ["a"], HEAD_CONFIGURATION, state="pending")
    refusals = []
    worker = None
    try:
        with transaction(registered) as connection:
            # Hold the lock that a head preparation holds, and pin while the withdrawal waits.
            connection.execute("SELECT 1 FROM runs WHERE run_id = %s FOR SHARE", (backbone,))
            worker = start_withdrawal(registered, backbone, refusals)
            wait_for_lock_wait(registered)
            connection.execute(
                "UPDATE recording_outcomes SET input_file_id = %s WHERE run_id = %s",
                (file_id, head),
            )
    finally:
        if worker is not None:
            worker.join(timeout=10)

    assert not worker.is_alive()
    assert refusals == [RUN_HAS_DEPENDENTS]
    assert get_states(registered, backbone) == {"a": "covered"}
