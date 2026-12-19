"""Redirect superseded documentation paths within the version being built."""

import os
from pathlib import Path

REDIRECTS = {
    "developer-guide/internals/bart-fork": "developer-guide/bart-fork",
    "developer-guide/internals/capabilities": "developer-guide/capabilities",
    "developer-guide/internals/data-layout": "technical-reference/data-layout",
    "developer-guide/internals/documentation": "developer-guide/documentation",
    "developer-guide/internals/encoding": "technical-reference/encoding",
    "developer-guide/internals/index": "technical-reference/index",
    "developer-guide/internals/layout": "developer-guide/layout",
    "developer-guide/internals/maintenance": "developer-guide/maintenance",
    "developer-guide/internals/model-based": "technical-reference/model-based",
    "developer-guide/internals/nufft": "technical-reference/nufft",
    "developer-guide/internals/performance": "technical-reference/performance",
    "developer-guide/internals/solvers": "technical-reference/solvers",
    "developer-guide/internals/source-builds": "developer-guide/source-builds",
    "developer-guide/internals/terminology": "developer-guide/terminology",
}


def write_redirects(app, exception):
    """Keep old latest URLs valid without adding obsolete pages to the sidebar."""
    if exception is not None or app.builder.name != "html":
        return
    root = Path(app.outdir)
    for old, new in REDIRECTS.items():
        path = root / (old + ".html")
        target = os.path.relpath(root / (new + ".html"), path.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<title>Page moved</title><link rel="canonical" href="{target}">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<script>location.replace("{target}" + location.hash);</script>'
            f'</head><body><p><a href="{target}">Continue to the new page.</a></p></body></html>',
            encoding="utf-8",
        )
