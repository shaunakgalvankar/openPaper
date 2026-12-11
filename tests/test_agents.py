import json
import os

import pytest

from methods.agents import literature_review_agent as lit
from methods.agents.outline_agent import parse_outline
from utils import common_utils, paper_banana_utils, scholar_utils
from utils.plot_sandbox import run_plot_code

# --- Plotting -------------------------------------------------------------------

PLOT = "```python\nimport matplotlib.pyplot as plt\nplt.plot([1, 2])\n```"


def test_plot_code_makes_an_image():
    image, error = run_plot_code(PLOT)
    assert image.startswith(b"\xff\xd8") and not error


@pytest.mark.parametrize("ending", ["plt.show()", "plt.close()", "plt.savefig('x.png'); plt.close('all')"])
def test_plot_code_may_show_or_close(ending):
    assert run_plot_code(PLOT.replace("\n```", f"\n{ending}\n```"))[0]


def test_plot_code_cannot_read_api_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    code = "import os\nassert 'OPENAI_API_KEY' not in os.environ\n"
    image, error = run_plot_code(code + "import matplotlib.pyplot as plt\nplt.plot([1])")
    assert image, error


def test_plot_code_errors_and_hangs_are_reported():
    assert "ZeroDivisionError" in run_plot_code("1 / 0")[1]
    assert "did not create a figure" in run_plot_code("x = 1")[1]
    assert "did not finish" in run_plot_code("while True: pass", timeout=3)[1]


def test_model_fixes_its_own_plot_code(monkeypatch):
    replies = ["1 / 0", PLOT]
    prompts = []

    def fake(contents, model_name, **kwargs):
        prompts.append(contents[-1].text)
        return {"parsed_response": replies[len(prompts) - 1]}

    monkeypatch.setattr(paper_banana_utils, "call_llm_with_contents", fake)
    assert paper_banana_utils.generate_figure_visuals("plot", "a line", "m")
    assert "ZeroDivisionError" in prompts[1]


def test_diagram_falls_back_to_code(monkeypatch):
    def no_image(*args):
        raise RuntimeError("no such image model")

    monkeypatch.setattr(paper_banana_utils, "generate_image", no_image)
    monkeypatch.setattr(
        paper_banana_utils, "call_llm_with_contents", lambda **kwargs: {"parsed_response": PLOT}
    )
    assert paper_banana_utils.generate_figure_visuals("diagram", "boxes", "m", "x/y", "1:1")


# --- Outline ---------------------------------------------------------------------


def test_outline_is_tidied():
    outline = parse_outline(
        json.dumps(
            {
                "section_plan": [{"section_title": "Method", "subsections": None}, "junk"],
                "intro_related_work_plan": {"introduction_strategy": None},
                "plotting_plan": [{"figure_id": "f"}, {"title": "no id"}, "junk"],
            }
        )
    )
    assert outline["section_plan"] == [{"section_title": "Method", "subsections": []}]
    assert outline["plotting_plan"] == [{"figure_id": "f"}]
    assert outline["intro_related_work_plan"]["related_work_strategy"]["subsections"] == []


def test_unusable_outline_is_rejected():
    for reply in ("no", "[]", "{}", '{"section_plan": []}'):
        assert parse_outline(reply) is None


# --- Literature -------------------------------------------------------------------


def paper(title, year=2020, abstract="About things.", cited=5, **extra):
    return {"title": title, "year": year, "abstract": abstract, "citationCount": cited,
            "authors": [{"name": "Ada Lovelace"}], "venue": "ICML", **extra}  # fmt: skip


@pytest.fixture
def indexes(monkeypatch):
    """Replaces the scholarly indexes. Maps an index name to its papers, or to an error."""
    results = {"S2": [], "ARXIV": [], "OPENALEX": [], "CROSSREF": []}

    def make(name):
        def search(query, limit, title):
            if isinstance(results[name], Exception):
                raise results[name]
            return results[name]

        return scholar_utils._Index(name, search, 0)

    for name in results:
        monkeypatch.setattr(scholar_utils, name, make(name))
    return results


def test_invented_papers_are_not_found(indexes):
    indexes["ARXIV"] = [paper("Attention Is All You Need")]
    assert scholar_utils.find_paper("Quantum Sandwich Caching for Cats") is None


def test_next_index_is_used_when_one_refuses(indexes):
    indexes["S2"] = RuntimeError("HTTP 429")
    indexes["ARXIV"] = [paper("Attention Is All You Need")]
    for _ in range(4):
        assert scholar_utils.find_paper("Attention is all you need")["year"] == 2020
    assert not scholar_utils.S2.available  # left alone from now on


def test_papers_after_the_cutoff_are_left_out(indexes):
    indexes["S2"] = [
        paper("Old", publicationDate="2024-05-31", year=2024),
        paper("New", publicationDate="2024-06-01", year=2024),
        paper("No abstract", abstract=None),
    ]
    found = scholar_utils.search_papers("things", cutoff_date="2024-06")
    assert [p["title"] for p in found] == ["Old"]


def test_non_latin_titles_stay_distinct():
    assert scholar_utils.normalize_title("深度学习") != scholar_utils.normalize_title("机器学习")


@pytest.fixture
def agent(tmp_path):
    return lit.HybridLiteratureAgent(
        "idea", "log", "template", "guidelines", str(tmp_path), model_name="ollama/m"
    )


def test_search_backend_follows_the_model(tmp_path):
    def backend(model, **kwargs):
        args = ("i", "l", "t", "g", str(tmp_path))
        return lit.HybridLiteratureAgent(*args, model_name=model, **kwargs).search_backend

    assert backend("gemini/x") == "google"
    assert backend("ollama/x") == "scholar"
    assert backend("gemini/x", search_backend="scholar") == "scholar"


def test_literature_search_without_google(agent, indexes, monkeypatch):
    indexes["S2"] = [paper("Real Paper One"), paper("Real Paper Two"), paper("Irrelevant")]
    replies = [
        {"0": "keywords"},
        {"chosen": [{"number": 0, "reason": "r"}, 1, {"number": 99}, {"number": "x"}],
         "others": [{"title": "A Paper That Does Not Exist", "year": 2020}]},
    ]  # fmt: skip
    monkeypatch.setattr(
        lit, "call_llm_with_contents", lambda **kwargs: {"parsed_response": replies.pop(0)}
    )
    registry = {}
    task = {"section": "Introduction", "focus": "f", "context": "c", "search_type": "exploration"}
    agent._execute_tasks_in_parallel([task], {}, registry, set(), "2026-01")
    assert sorted(p.title for p in registry.values()) == ["Real Paper One", "Real Paper Two"]


def test_google_search_falls_back(agent, monkeypatch):
    agent.search_backend = "google"

    def no_quota(**kwargs):
        raise RuntimeError("429 quota")

    monkeypatch.setattr(lit, "call_llm_with_contents", no_quota)
    monkeypatch.setattr(agent, "_discover_candidates_scholar", lambda *args: ["found"])
    task = {"section": "s", "focus": "f", "context": "c"}
    assert agent._process_search_task(task, {}, "2026-01") == ["found"]


def test_paper_limit_keeps_must_haves(agent):
    agent.max_papers = 2

    def data(section, cited):
        return lit.PaperData(
            citation_key="k", title="t", authors=[], venue="v", year=1, abstract="a",
            citation_count=cited, found_in_section=section, reason="r",
        )  # fmt: skip

    registry = {
        "famous": data("Introduction", 900),
        "minor": data("Related Work: x", 3),
        "must": data("Method - Setup", 0),
    }
    agent._limit_papers(registry)
    assert sorted(registry) == ["famous", "must"]


# --- Figures the user provides ------------------------------------------------------


def test_provided_figures_are_described(tmp_path):
    (tmp_path / "my_plot.png").write_bytes(b"")
    (tmp_path / "other.JPG").write_bytes(b"")
    (tmp_path / "other.txt").write_text("A fine caption.")
    common_utils.describe_provided_figures(str(tmp_path))
    info = json.loads((tmp_path / "info.json").read_text())
    assert info == [
        {"name": "my_plot.png", "caption": "my plot"},
        {"name": "other.JPG", "caption": "A fine caption."},
    ]
    (tmp_path / "info.json").write_text("[]")  # the user's own file is kept
    common_utils.describe_provided_figures(str(tmp_path))
    assert (tmp_path / "info.json").read_text() == "[]"
    common_utils.describe_provided_figures(os.path.join(tmp_path, "missing"))
