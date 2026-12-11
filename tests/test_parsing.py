import json

from utils.llm.parsing import (
    parse_json_latex_response,
    parse_json_results,
    parse_latex_document,
    parse_latex_results,
    strip_reasoning,
)

DOC = "\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}"


def test_json_in_many_wrappings():
    for reply in (
        '{"a": 1}',
        'Sure!\n```json\n{"a": 1}\n```\nDone.',
        '```\n{"a": 1}\n```',
        'The answer is {"a": 1}. Hope it helps.',
        '<think>Maybe {"a": 2}?</think>{"a": 1}',
        'Maybe {"a": 2}?</think>\n{"a": 1}',  # the template ate the opening tag
        '{"a": 1,}',
        '```json\n{"a": 1',  # cut off
    ):
        assert parse_json_results(reply) == {"a": 1}, reply


def test_json_list_of_objects():
    assert parse_json_results('[{"a": 1}]') == [{"a": 1}]
    assert parse_json_results('[{"a": 1}, {"a": 2}]') == [{"a": 1}, {"a": 2}]


def test_json_absent():
    for reply in ("", None, "I cannot do that.", "Use {curly} braces."):
        assert parse_json_results(reply) is None, reply


def test_latex():
    assert parse_latex_results(f"```latex\n{DOC}\n```") == DOC
    assert parse_latex_results(f"```tex\n{DOC}\n```") == DOC
    assert parse_latex_results(f"Here it is:\n{DOC}\nEnjoy!") == DOC
    assert parse_latex_results(f"```latex\n{DOC}") == DOC  # never closed
    assert parse_latex_results(f"<think>hmm</think>```latex\n{DOC}\n```") == DOC


def test_a_cut_off_document_is_not_accepted():
    assert parse_latex_document(f"```latex\n{DOC}\n```") == DOC
    assert parse_latex_document("```latex\n\\documentclass{article}\n\\begin{document}\nHi") is None
    assert parse_latex_document("Sorry, no.") is None


def test_worklog_and_latex():
    reply = f'```json\n{{"plan": "x"}}\n```\n```latex\n{DOC}\n```'
    assert json.loads(parse_json_latex_response(reply)) == {"json": {"plan": "x"}, "latex": DOC}
    missing = json.loads(parse_json_latex_response("no idea"))
    assert missing["latex"] is None


def test_strip_reasoning_leaves_ordinary_text_alone():
    assert strip_reasoning("a < b and b > c") == "a < b and b > c"
