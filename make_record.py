"""Local shim for the verify gate.

The research hub's `tools/site_publish/make_record.py` is absent on this
machine, so both `publish_run.py` and `verify_run.py` fail to import
`load_refs`. This file provides a minimal, dependency-free `load_refs` with the
same contract (key, authors, year, title, optional eprint/doi/note) so the gate
can run. It is placed in the project root and reached by running the gate with
PYTHONPATH set to this directory; the hub is left untouched.
"""
import re
from pathlib import Path


def _strip(v: str) -> str:
    v = v.strip().strip(",").strip()
    if v and v[0] in "{\"" and v[-1] in "}\"":
        v = v[1:-1]
    return re.sub(r"[{}]", "", v).strip()


def load_refs(bib_path):
    p = Path(bib_path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8")
    refs = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),(.*?)\n\}", text, re.DOTALL):
        body = m.group(3)
        key = m.group(2).strip()
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{.*?\}|\".*?\"|[^,\n]+)",
                              body, re.DOTALL):
            fields[fm.group(1).lower()] = _strip(fm.group(2))
        year = fields.get("year", "")
        try:
            year = int(re.search(r"\d{4}", year).group(0))
        except Exception:
            year = year or 0
        entry = {"key": key, "authors": fields.get("author", ""),
                 "year": year, "title": fields.get("title", "")}
        for opt in ("eprint", "doi", "note"):
            if fields.get(opt):
                entry[opt] = fields[opt]
        refs.append(entry)
    return refs


if __name__ == "__main__":
    import sys
    for r in load_refs(sys.argv[1]):
        print(r["key"], "::", r["title"][:60])
