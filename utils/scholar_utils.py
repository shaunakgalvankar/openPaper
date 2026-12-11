# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from the original PaperOrchestra: searches several scholarly indexes, so
# that citations still work without a Semantic Scholar key or a Google API key.

"""Finding and verifying papers.

Four indexes are used, in this order:

  Semantic Scholar  best data; without a key it refuses most requests
  arXiv             free, no key
  OpenAlex          free; a key raises the daily limit
  Crossref          free, no key; often has no abstract

Every function returns papers in Semantic Scholar's format. An index that keeps
refusing requests is left alone for the rest of the run.
"""

import datetime
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv  # type: ignore
from thefuzz import fuzz  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))

S2_FIELDS = "title,authors,venue,year,abstract,citationCount,journal,publicationDate"
_HEADERS = {"User-Agent": "PaperOrchestra/1.0"}
_MAX_FAILURES = 3


class _Index:
    """One scholarly index: spaces out its requests, and gives up if it keeps failing."""

    def __init__(self, name: str, search, interval: float):
        self.name, self._search, self.interval = name, search, interval
        self.lock = threading.Lock()
        self.last_call = 0.0
        self.failures = 0

    @property
    def available(self) -> bool:
        return self.failures < _MAX_FAILURES

    def search(self, query: str, limit: int, title: bool = False) -> List[Dict]:
        with self.lock:
            if not self.available or not query.strip():
                return []
            wait = self.last_call + self.interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                papers = self._search(query, limit, title)
                self.failures = 0
                return [p for p in papers if p.get("title")]
            except Exception as e:
                self.failures += 1
                if not self.available:
                    print(f"      ⚠️ {self.name} keeps failing; not using it any more. ({e})")
                return []
            finally:
                self.last_call = time.monotonic()


def _get(url: str, params: Dict, headers: Optional[Dict] = None) -> requests.Response:
    response = requests.get(
        url, params=params, headers={**_HEADERS, **(headers or {})}, timeout=20
    )
    if response.status_code != 200:
        # The URL may hold a key, so only the status is reported.
        raise RuntimeError(f"HTTP {response.status_code}")
    return response


def _search_s2(query: str, limit: int, title: bool) -> List[Dict]:
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    response = _get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        {"query": query, "limit": limit, "fields": S2_FIELDS},
        {"X-API-KEY": key} if key else None,
    )
    return response.json().get("data") or []


_STOPWORDS = set(
    "a an and are as at by for from in into is it its of on or that the their this to using"
    " via with we our find search identify papers paper survey surveys recent highly cited".split()
)


def _arxiv_query(query: str, title: bool) -> str:
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query)
    if title:
        return 'ti:"' + " ".join(words) + '"'
    words = [w for w in words if w.lower() not in _STOPWORDS and len(w) > 1]
    return " AND ".join(f"all:{w}" for w in words[:5])


def _search_arxiv(query: str, limit: int, title: bool) -> List[Dict]:
    arxiv_query = _arxiv_query(query, title)
    if not arxiv_query:
        return []
    response = _get(
        "https://export.arxiv.org/api/query",
        {"search_query": arxiv_query, "max_results": limit, "sortBy": "relevance"},
    )
    ns = {"a": "http://www.w3.org/2005/Atom"}

    def text(entry, tag):
        return " ".join((entry.findtext(f"a:{tag}", "", ns) or "").split())

    papers = []
    for entry in ET.fromstring(response.content).findall("a:entry", ns):
        published = text(entry, "published")[:10]
        arxiv_id = re.sub(r"v\d+$", "", text(entry, "id").rsplit("/abs/", 1)[-1])
        papers.append(
            {
                "title": text(entry, "title"),
                "abstract": text(entry, "summary"),
                "authors": [
                    {"name": " ".join((a.findtext("a:name", "", ns) or "").split())}
                    for a in entry.findall("a:author", ns)
                ],
                "venue": "arXiv",
                "journal": {"name": f"arXiv preprint arXiv:{arxiv_id}"},
                "year": int(published[:4]) if published else None,
                "publicationDate": published or None,
                "citationCount": 0,
            }
        )
    return papers


def _search_openalex(query: str, limit: int, title: bool) -> List[Dict]:
    cleaned = re.sub(r"[^\w\s-]", " ", query)
    params = {
        "per-page": limit,
        "select": "title,authorships,publication_year,publication_date,cited_by_count,"
        "abstract_inverted_index,primary_location,biblio",
    }
    if title:
        params["filter"] = f"title.search:{cleaned}"
    else:
        params["search"] = cleaned
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    papers = []
    for work in _get("https://api.openalex.org/works", params).json().get("results", []):
        positions = [
            (i, word)
            for word, places in (work.get("abstract_inverted_index") or {}).items()
            for i in places
        ]
        venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
        biblio = work.get("biblio") or {}
        pages = "--".join(p for p in (biblio.get("first_page"), biblio.get("last_page")) if p)
        papers.append(
            {
                "title": _plain(work.get("title")),
                "abstract": " ".join(word for _, word in sorted(positions)),
                "authors": [
                    {"name": a["author"]["display_name"]}
                    for a in work.get("authorships") or []
                    if (a.get("author") or {}).get("display_name")
                ],
                "venue": venue or "",
                "journal": {"name": venue, "volume": biblio.get("volume"), "pages": pages}
                if venue
                else None,
                "year": work.get("publication_year"),
                "publicationDate": work.get("publication_date"),
                "citationCount": work.get("cited_by_count") or 0,
            }
        )
    return papers


def _search_crossref(query: str, limit: int, title: bool) -> List[Dict]:
    response = _get(
        "https://api.crossref.org/works",
        {"query.title" if title else "query": query, "rows": limit},
    )
    papers = []
    for work in response.json()["message"].get("items", []):
        date = ((work.get("issued") or {}).get("date-parts") or [[None]])[0]
        venue = (work.get("container-title") or [""])[0]
        papers.append(
            {
                "title": _plain((work.get("title") or [""])[0]),
                "abstract": _plain(work.get("abstract")),
                "authors": [
                    {"name": f"{a.get('given', '')} {a['family']}".strip()}
                    for a in work.get("author") or []
                    if a.get("family")
                ],
                "venue": venue,
                "journal": {
                    "name": venue,
                    "volume": work.get("volume"),
                    "pages": work.get("page"),
                }
                if venue
                else None,
                "year": date[0],
                "publicationDate": "-".join(f"{int(d):02d}" for d in date)
                if len(date) == 3
                else None,
                "citationCount": work.get("is-referenced-by-count") or 0,
            }
        )
    return papers


def _plain(text: Optional[str]) -> str:
    """Drops the XML tags that publishers leave in titles and abstracts."""
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split())


S2 = _Index("Semantic Scholar", _search_s2, 1.05)
ARXIV = _Index("arXiv", _search_arxiv, 3.1)  # arXiv asks for 3 s between requests
OPENALEX = _Index("OpenAlex", _search_openalex, 0.2)
CROSSREF = _Index("Crossref", _search_crossref, 1.05)


def normalize_title(title: str) -> str:
    # Keeps letters of every alphabet, so non-Latin titles are not all equal.
    return re.sub(r"[\W_]+", "", (title or "").lower())


def is_before(paper: Dict, cutoff_date: Optional[str]) -> bool:
    """True if a paper came out before the cutoff month ("YYYY-MM"), or has no date."""
    if not cutoff_date:
        return True
    try:
        cutoff_year, cutoff_month = (int(x) for x in cutoff_date.split("-")[:2])
    except ValueError:
        return True
    if paper.get("publicationDate"):
        try:
            published = datetime.datetime.strptime(paper["publicationDate"], "%Y-%m-%d")
            return published < datetime.datetime(cutoff_year, cutoff_month, 1)
        except ValueError:
            pass
    if paper.get("year"):
        year = int(paper["year"])
        return year < cutoff_year or (year == cutoff_year and cutoff_month > 1)
    return True


def search_papers(query: str, limit: int = 10, cutoff_date: Optional[str] = None) -> List[Dict]:
    """Papers about a topic that have an abstract, best sources first, no duplicates."""
    papers: Dict[str, Dict] = {}
    for index in (S2, OPENALEX, ARXIV):
        for paper in index.search(query, limit):
            if paper.get("abstract") and is_before(paper, cutoff_date):
                papers.setdefault(normalize_title(paper["title"]), paper)
        if len(papers) >= limit:
            break
    return list(papers.values())[:limit]


def find_paper(
    title: str, year_hint: Optional[int] = None, cutoff_date: Optional[str] = None
) -> Optional[Dict]:
    """The real paper with this title, or None. This is what stops made-up citations."""
    for index in (S2, ARXIV, OPENALEX, CROSSREF):
        best, best_score = None, 0
        for paper in index.search(title, 3, title=True):
            if not paper.get("abstract") or not is_before(paper, cutoff_date):
                continue
            score = fuzz.ratio(title.lower(), paper["title"].lower())
            if score <= 70:
                continue
            if year_hint and paper.get("year") == year_hint:
                score += 10
            if score > best_score:
                best, best_score = paper, score
        if best:
            return best
    return None


# The name the original code uses.
s2_title_search = find_paper
