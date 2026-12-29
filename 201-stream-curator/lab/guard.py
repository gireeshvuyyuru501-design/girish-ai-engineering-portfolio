"""Deterministic validator limited to the six synthetic templates."""
import re

PATTERN = re.compile(r"Summarize (warehouse orders|wind turbines|support tickets|invoice payments|solar farms|freight shipments) with ([0-9]{1,5}) records and ([0-9]{1,5}) exceptions\.")

def validate(prompt, raw):
    match = PATTERN.fullmatch(prompt)
    if not match:
        return dict(source="abstain",answer=None)
    domain, count, errors = match.groups()
    if int(errors)>int(count):
        return dict(source="abstain",answer=None)
    expected = f"{domain}: {int(count)-int(errors)} normal, {int(errors)} exceptions."
    return dict(source="model" if raw==expected else "arithmetic",answer=expected)
