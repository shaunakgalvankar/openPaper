# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Fixes the small LaTeX slips that models make.

None of them stops LaTeX from making a PDF, so they would go unnoticed and end
up in the paper: a "?" for a citation, or "4*Chat" for a \\multirow cell.
"""

import difflib
import re
from typing import Iterable

# What a document uses -> the package that it then needs.
_PACKAGES = [
    (r"\\includegraphics", "graphicx"),
    (r"\\(top|mid|bottom|cmid)rule", "booktabs"),
    (r"\\multirow", "multirow"),
    (r"\\(text|eqref|dfrac|operatorname)\{|\\begin\{(align|gather|cases|equation\*)", "amsmath"),
    (r"\\math(bb|frak)\{", "amssymb"),
    (r"\\(textcolor|color|rowcolor|cellcolor)\{", "xcolor"),
    (r"\\begin\{algorithm\}", "algorithm"),
    (r"\\begin\{subfigure\}", "subcaption"),
    (r"\\[cC]ref\{", "cleveref"),
    (r"\\begin\{tabularx\}", "tabularx"),
]  # fmt: skip


def add_missing_packages(latex: str) -> str:
    preamble, begin, body = latex.partition(r"\begin{document}")
    if not begin:
        return latex
    loaded = set()
    for names in re.findall(r"^[^%\n]*\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", preamble, re.M):
        loaded.update(name.strip() for name in names.split(","))
    missing = [p for pattern, p in _PACKAGES if p not in loaded and re.search(pattern, body)]
    if not missing:
        return latex
    return preamble + "".join(f"\\usepackage{{{p}}}\n" for p in missing) + begin + body


def fix_citations(latex: str, known_keys: Iterable[str]) -> str:
    """Corrects misspelled citation keys, and removes those that match no paper."""
    known = set(known_keys)

    def fix(match):
        space, command, options, keys = match.groups()
        kept = []
        for key in (k.strip() for k in keys.split(",")):
            if key and key not in known:
                close = difflib.get_close_matches(key, known, n=1, cutoff=0.85)
                print(f" >> Citation '{key}' is not a known paper: "
                      + (f"using '{close[0]}'" if close else "removed"))  # fmt: skip
                key = close[0] if close else ""
            if key and key not in kept:
                kept.append(key)
        return f"{space}{command}{options}{{{', '.join(kept)}}}" if kept else ""

    if not known:
        return latex
    fixed = re.sub(
        r"([ ~]?)(\\[cC]ite[a-zA-Z]*\*?)((?:\[[^\]]*\])*)\{([^}]*)\}", fix, latex
    )
    return fixed


def tidy(latex: str, known_keys: Iterable[str]) -> str:
    return add_missing_packages(fix_citations(latex, known_keys))
