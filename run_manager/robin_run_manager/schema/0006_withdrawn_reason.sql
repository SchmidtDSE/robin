-- Why a run was withdrawn. Only a withdrawn run has a reason.

ALTER TABLE runs
    ADD COLUMN withdrawn_reason text,
    ADD CHECK (withdrawn_reason IS NULL OR withdrawn_at IS NOT NULL);
