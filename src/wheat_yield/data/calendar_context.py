"""Isolated runtime replacement: legacy identities plus explicit nested-v2 scopes.

Copied only into a new independent runtime, never over a frozen runtime/hardlink.
"""
import re

DESIGNS = ("temporal", "spatial", "spatiotemporal", "cold_start")
LEADS = (90, 60, 30)
LEGACY = "buffered_spatial_fold1/calendar_midseason"


def calendar_context(design, lead):
    if design not in (*DESIGNS, "shared") or lead not in LEADS:
        raise ValueError("Undeclared main calendar context")
    return f"main12/{design}/lead{lead}"


def validation_context(fold, year, level, lead):
    if fold not in range(5) or year not in range(2020, 2024) or level not in ("inner", "outer") or lead not in LEADS:
        raise ValueError("Undeclared nested validation scope")
    return f"calendar-validation-v2/fold{fold}/year{year}/{level}/lead{lead}"


def validate_context(value, *, fitted=False):
    if value == LEGACY:
        return value
    if isinstance(value, str) and re.fullmatch(r"calendar-validation-v2/fold[0-4]/year202[0-3]/(?:inner|outer)/lead(?:90|60|30)", value):
        return value
    allowed = [calendar_context(d, lead) for d in DESIGNS for lead in LEADS]
    if not fitted:
        allowed += [calendar_context("shared", lead) for lead in LEADS]
    if value not in allowed:
        raise ValueError("Undeclared calendar context or shared context used for fitting")
    return value
