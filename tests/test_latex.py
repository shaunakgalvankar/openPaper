import shutil

import pytest

from methods.agents import content_refinement_agent as refinement
from utils.latex_utils import add_missing_packages, fix_citations

KEYS = ["Zheng2024Lmsyschat1mLargescale", "Vaswani2017AttentionIs"]


def test_misspelled_citation_is_corrected():
    # A real slip, by a small local model.
    latex = r"Chats \citep[see][]{Zhao2024Lmsyschat1mLargescale, Vaswani2017AttentionIs}."
    assert fix_citations(latex, KEYS) == (
        r"Chats \citep[see][]{Zheng2024Lmsyschat1mLargescale, Vaswani2017AttentionIs}."
    )


def test_invented_citation_is_removed():
    assert fix_citations(r"It works~\cite{Nobody1999Nothing}.", KEYS) == "It works."
    assert fix_citations(r"It \cite{Nobody1999Nothing, Vaswani2017AttentionIs}.", KEYS) == (
        r"It \cite{Vaswani2017AttentionIs}."
    )


def test_good_citations_and_other_text_are_left_alone():
    latex = r"A \citet{Vaswani2017AttentionIs} , b . \ref{x}"
    assert fix_citations(latex, KEYS) == latex
    assert fix_citations(r"\cite{anything}", []) == r"\cite{anything}"


def test_missing_packages_are_added():
    latex = "\\usepackage{a,booktabs}\n%\\usepackage{multirow}\n\\begin{document}\n" + (
        r"\toprule \multirow{4}{*}{Chat} \includegraphics{x}"
    )
    fixed = add_missing_packages(latex)
    preamble = fixed.split(r"\begin{document}")[0]
    assert "\n\\usepackage{multirow}" in preamble and "\\usepackage{graphicx}" in preamble
    assert preamble.count("booktabs") == 1
    assert add_missing_packages(fixed) == fixed


# --- Repairing a draft --------------------------------------------------------------

GOOD = "\\documentclass{article}\n\\begin{document}\nHello.\n\\begin{itemize}\\item A\\end{itemize}\n\\end{document}"
BAD = GOOD.replace(r"\end{itemize}", r"\end{itemicle}")


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs LaTeX")
@pytest.mark.parametrize(
    "reply, result",
    [
        (GOOD, GOOD),
        (BAD, BAD),  # no better: the draft is kept
        (r"\documentclass{article}\begin{document}x\end{document}", BAD),  # gutted
    ],
)
def test_repair(monkeypatch, tmp_path, reply, result):
    monkeypatch.setattr(
        refinement, "call_llm_with_contents", lambda **kwargs: {"parsed_response": reply}
    )
    agent = refinement.ContentRefinementAgent("log", "map", "guide", "m", work_dir=str(tmp_path))
    agent.current_tex = BAD
    (tmp_path / "initial_draft.tex").write_text(BAD)
    pdf = tmp_path / "initial_draft_out.pdf"
    refinement.compile_latex(str(tmp_path), str(pdf), "initial_draft")
    agent._repair_initial_draft(str(pdf))
    assert agent.current_tex == result
    assert pdf.exists()
