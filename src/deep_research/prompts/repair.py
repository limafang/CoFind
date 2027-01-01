"""Formatting recovery only; transport retries remain in providers."""

PI_REPAIR_PROMPT = """## Goal
Repair the Pi response into valid JSON matching plan/claim_blocks/unresolved.
Preserve per-source evidence inside each claim block. Return JSON only.

## Validation Error
{error}

## Previous Output
{raw}
"""

JSON_REPAIR_PROMPT = """## Goal
Repair the JSON object using its existing IDs and content. Return JSON only.

## Validation Error
{error}

## Previous Output
{raw}
"""

PROJECTION_REPAIR_PROMPT = """{prompt}

## Validation Error
{error}

## Repair Instructions
Return a corrected complete projection. Continue supplied concepts by their ref and
use integer positions, never identifiers; include every unlinked claim reference in pending.

## Previous Output
{raw}
"""

AUDIT_REPAIR_PROMPT = """## Goal
Repair existing JSON only.

## Validation Error
{error}

## Previous Output
{raw}
"""


def render_pi_repair(raw, error):
    return PI_REPAIR_PROMPT.format(raw=raw, error=error)


def render_json_repair(raw, error):
    return JSON_REPAIR_PROMPT.format(raw=raw, error=error)


def render_projection_repair(prompt, error, raw):
    return PROJECTION_REPAIR_PROMPT.format(prompt=prompt, raw=raw, error=error)


def render_audit_repair(raw, error):
    return AUDIT_REPAIR_PROMPT.format(raw=raw, error=error)
