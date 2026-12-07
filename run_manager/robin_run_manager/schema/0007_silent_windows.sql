-- The silent windows of each covered recording: windows whose samples were all equal,
-- which have no outputs. silent_windows is their count, and silent_ranges their time
-- ranges in seconds, as [[start, end], ...] with neighbouring windows merged. The count
-- is stored, because overlapping windows make it impossible to derive from the ranges.
-- "No silent windows" has one form: 0 and [].

ALTER TABLE recording_outcomes
    ADD COLUMN silent_windows integer NOT NULL DEFAULT 0 CHECK (silent_windows >= 0),
    ADD COLUMN silent_ranges jsonb NOT NULL DEFAULT '[]',
    ADD CHECK ((silent_windows = 0) = (silent_ranges = '[]'::jsonb));

-- A head skips a recording whose backbone windows were all silent: it has no
-- embeddings file, and no window to run on.
ALTER TABLE recording_outcomes
    DROP CONSTRAINT recording_outcomes_skip_reason_check,
    ADD CONSTRAINT recording_outcomes_skip_reason_check CHECK (skip_reason IN (
        'already_covered', 'in_progress', 'input_not_available', 'input_has_no_windows',
        'input_all_silent', 'input_location_unsupported'
    ));
