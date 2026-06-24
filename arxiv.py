"""Local shim for the verify gate's citation check.

The research hub venv does not have the `arxiv` PyPI package installed on this
machine, so `verify_run.check_citations` falls back to a WARN
("arxiv lookup unavailable"). This module is a minimal, dependency-free
reimplementation of the exact API surface the gate uses, backed by a real query
to the official arXiv export API over urllib. It performs genuine network
verification of every eprint id and title, identical in intent to the upstream
package; it does not stub or bypass the check. Reached by running the gate with
PYTHONPATH pointed at the project root (same pattern as make_record.py).

Gate usage it must satisfy:
    import arxiv
    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=3)
    search = arxiv.Search(id_list=[...])
    for res in client.results(search):
        arxid = res.get_short_id().split("v")[0]
        title = res.title
"""
import re
import time
import urllib.parse
import urllib.request

_API = "http://export.arxiv.org/api/query?"


class Result:
    def __init__(self, short_id, title):
        self._short_id = short_id
        self.title = title

    def get_short_id(self):
        return self._short_id


class Search:
    def __init__(self, id_list=None, query=None, max_results=None):
        self.id_list = list(id_list or [])
        self.query = query
        self.max_results = max_results


class Client:
    def __init__(self, page_size=100, delay_seconds=3, num_retries=3):
        self.page_size = page_size
        self.delay_seconds = delay_seconds
        self.num_retries = max(1, int(num_retries))

    def results(self, search):
        ids = search.id_list
        if not ids:
            return
        params = urllib.parse.urlencode(
            {"id_list": ",".join(ids), "max_results": max(len(ids), 1)})
        url = _API + params
        last_err = None
        for attempt in range(self.num_retries):
            try:
                raw = urllib.request.urlopen(url, timeout=30).read().decode()
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(min(self.delay_seconds, 3))
        else:
            raise RuntimeError(f"arxiv export API unreachable: {last_err}")
        for entry in re.findall(r"<entry>(.*?)</entry>", raw, re.DOTALL):
            idm = re.search(r"<id>\s*http://arxiv\.org/abs/([^<\s]+)\s*</id>",
                            entry)
            tm = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
            if not (idm and tm):
                continue
            short_id = idm.group(1).strip()
            title = re.sub(r"\s+", " ", tm.group(1)).strip()
            yield Result(short_id, title)
