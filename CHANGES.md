# What openPaper changes from PaperOrchestra

Forked from [google-research/paper-orchestra](https://github.com/google-research/paper-orchestra)
at commit `4e3c0c0`. The agents, their prompts and the order in which they work are the
original authors'.

## Works with any model

- `utils/llm/` is new: one interface to Claude, Gemini, Ollama and every OpenAI-compatible API.
  It replaces `utils/gemini_utils.py` and `utils/openai_utils.py`. In the original, most agents
  called Gemini directly.
- It adapts to the model. If a provider rejects a setting, or the model cannot see images or
  read PDFs, the request is changed and sent again.
- Errors that retrying cannot fix, such as a bad key, stop the run at once.

## What needed Gemini before

| | Original | Here |
|---|---|---|
| Finding papers | Gemini's Google Search | Scholarly indexes, with any model. Gemini still uses Google, and falls back if the key has no search quota |
| Verifying papers | Semantic Scholar only. Without a key it refuses most requests, and the papers were dropped without a warning | Also arXiv, OpenAlex and Crossref |
| Diagrams | Gemini's image model | Your provider's image model, or matplotlib code |
| Reviewing the PDF | PDF sent to Gemini | PDF, page images or text, whichever the model can read |

## Easier to run

- `orchestra.py`: set up, check and run from one command.
- Docker setup with LaTeX included.
- The web app runs on macOS, works with any model, and no longer demands an email address.
- Options for shorter and cheaper runs, and a count of the tokens used.

## Fixes

- Plotting code runs in its own process with a time limit, without your API keys in its
  environment. If it fails, the model gets to fix it.
- Figures you provide reach the paper. Before, they were left out unless you also wrote an
  `info.json`.
- LaTeX errors in the draft are repaired, missing packages are added, and misspelled or invented
  citation keys are corrected or removed.
- Replies that are cut off or incomplete are asked for again.
- The command line reports failure in its exit code.
- `--use_plotting` works without a value.
