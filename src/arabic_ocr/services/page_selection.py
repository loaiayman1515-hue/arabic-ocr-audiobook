from __future__ import annotations

import re

from arabic_ocr.core.exceptions import ErrorDetail, ValidationError

PAGES_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")


def parse_pages(spec: str | None, page_count: int, max_pages: int, field: str = "pages") -> list[int]:
    """'228-232' / '1,3,5-9' / None (= all pages) -> sorted unique 1-based page numbers."""
    if spec is None or str(spec).strip() == "":
        pages = list(range(1, page_count + 1))
    else:
        s = str(spec).replace(" ", "")
        if not PAGES_RE.fullmatch(s):
            raise ValidationError("Invalid page selection.", [ErrorDetail("use e.g. '228-232' or '1,3,5-9'", field)])
        out: set[int] = set()
        for part in s.split(","):
            a, _, b = part.partition("-")
            lo, hi = int(a), int(b or a)
            if lo > hi:
                raise ValidationError("Invalid page range.", [ErrorDetail(f"range {part} is descending", field)])
            if lo < 1 or hi > page_count:
                raise ValidationError(
                    "Page out of range.", [ErrorDetail(f"pages must be within 1..{page_count}", field)]
                )
            out.update(range(lo, hi + 1))
        pages = sorted(out)
    if len(pages) > max_pages:
        raise ValidationError("Too many pages for one job.", [ErrorDetail(f"at most {max_pages} pages per job", field)])
    return pages
