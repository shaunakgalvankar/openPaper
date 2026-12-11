"""Writes a whole paper, from notes to PDF, with a fake model. Needs LaTeX."""

import json
import os
import re
import shutil

import pymupdf
import pytest
from conftest import openai_reply

import paper_writing_cli
from utils import scholar_utils

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs LaTeX")

OUTLINE = {
    "plotting_plan": [
        {"figure_id": "fig_results", "title": "Results", "plot_type": "plot",
         "data_source": "experimental_log.md", "objective": "Bars", "aspect_ratio": "16:9"},
        {"figure_id": "fig_overview", "title": "Overview", "plot_type": "diagram",
         "data_source": "idea.md", "objective": "Boxes", "aspect_ratio": "16:9"},
    ],
    "intro_related_work_plan": {
        "introduction_strategy": {"search_directions": ["Find surveys of caching"]},
        "related_work_strategy": {"subsections": []},
    },
    "section_plan": [{"section_title": "Method", "subsections": []}],
}  # fmt: skip
REVIEW = {"Summary": "s", "Strengths": [], "Weaknesses": [], "Originality": 3, "Quality": 3,
          "Clarity": 3, "Significance": 3, "Questions": [], "Soundness": 3, "Presentation": 3,
          "Contribution": 3, "Overall": 6, "Confidence": 4, "Decision": "Accept"}  # fmt: skip
PLOT = "```python\nimport matplotlib.pyplot as plt\nplt.bar(['LRU', 'Ours'], [1, 2])\n```"


def document(body):
    with open(os.path.join(REPO, "templates/iclr2025/template.tex"), encoding="utf-8") as f:
        template = f.read()
    latex = template.replace("Introduction here.", body)
    latex = latex.replace(r"\usepackage{url}", r"\usepackage{url}\usepackage{graphicx}")
    assert body in latex
    return f"```latex\n{latex}\n```"


def fake_model(path, body):
    if path.endswith("/models"):
        return 200, {"object": "list", "data": [{"id": "m", "object": "model"}]}
    prompt = json.dumps(body["messages"])
    answers = [
        (r"Reply with exactly this JSON", '{"status": "ready"}'),
        (r"senior AI researcher drafting a paper", json.dumps(OUTLINE)),
        (r"Write one keyword query", '{"0": "caching"}'),
        (r"SEARCH RESULTS", '{"chosen": [{"number": 0, "reason": "r"}]}'),
        (r"DIAGRAM_|matplotlib", PLOT),
        (r"Generate the LaTeX for Introduction", document("Caching matters.")),
        (r"REFLECTION ITERATION", '```json\n{"plan": "p"}\n```\n'
         + document("REVISED with Figure \\\\ref{fig:a} and \\\\cite{Lovelace2020RealPaper}."
                    "\\\\begin{figure}\\\\includegraphics[width=\\\\linewidth]{figures/fig_results.jpg}"
                    "\\\\caption{C}\\\\label{fig:a}\\\\end{figure}").replace("\\\\", "\\")),
        (r"Return the \*\*full\*\* compilable LaTeX file", document("First draft.")),
        (r"REVIEW JSON", "THOUGHT: ok\n```json\n" + json.dumps(REVIEW) + "\n```"),
        (r"formatting issues", '{"figure_and_tables": {}, "other_issues": []}'),
    ]  # fmt: skip
    for pattern, answer in answers:
        if re.search(pattern, prompt):
            return openai_reply(answer)
    return openai_reply('{"critic_suggestions": "No changes needed.", "revised_description": ""}')


@pytest.fixture
def fake(server, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", f"{server.url}/v1")
    server.reply = fake_model
    paper = {"title": "Real Paper", "year": 2020, "abstract": "About caching.", "venue": "ICML",
             "citationCount": 5, "authors": [{"name": "Ada Lovelace"}]}  # fmt: skip
    monkeypatch.setattr(scholar_utils, "S2", scholar_utils._Index("S2", lambda *a: [paper], 0))
    return server


def write(tmp_path, *extra):
    return paper_writing_cli.main(
        [
            "--model", "vllm",
            "--raw_materials_dir", os.path.join(REPO, "examples/quickstart"),
            "--output_dir", str(tmp_path / "out"),
            "--max_refinement_rounds", "1", "--num_reviews", "1",
            *extra,
        ]
    )  # fmt: skip


def test_writes_a_paper_with_figures(fake, tmp_path):
    assert write(tmp_path, "--use_plotting") == 0
    out = tmp_path / "out"
    with pymupdf.open(out / "final_paper.pdf") as pdf:
        text = "".join(page.get_text() for page in pdf)
        images = sum(len(page.get_images()) for page in pdf)
    assert "REVISED" in text  # the last accepted revision
    assert "Lovelace" in text  # the citation was found, verified and typeset
    assert images == 1
    assert (out / "figures/fig_overview.jpg").exists()  # drawn as code
    assert json.loads((out / "llm_usage.json").read_text())["vllm/m"]["calls"] > 5


def test_failure_gives_an_error_exit_code(fake, tmp_path, capsys):
    fake.reply = lambda path, body: (401, {"error": {"message": "bad key"}})
    assert write(tmp_path) == 1
    assert "API key" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()  # stopped before doing anything
