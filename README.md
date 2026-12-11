# 🎻 openPaper

Turn your research notes and experiment logs into a LaTeX paper, with **the model you already
pay for or run yourself**: Claude, GPT, Gemini, Grok, DeepSeek, Qwen, Kimi, GLM, MiniMax,
OpenRouter, or a local model on Ollama, vLLM, SGLang, TensorRT-LLM, llama.cpp or LM Studio.

> **openPaper is a fork of [PaperOrchestra](https://github.com/google-research/paper-orchestra)
> by Yiwen Song, Yale Song, Tomas Pfister and Jinsung Yoon (Google Cloud AI Research).**
> The method, the agents and their prompts are their work, and this project would not exist
> without it. Please read [their paper](https://arxiv.org/abs/2604.05018), star
> [their repository](https://github.com/google-research/paper-orchestra), and
> [cite them](#credits-and-citation) if you use this.
>
> openPaper adds support for models other than Gemini ([what changed](CHANGES.md)). It is an
> independent project, not affiliated with or endorsed by Google.

<div align="center">
  <img src="assets/overview.png" alt="Overview of the PaperOrchestra method" width="90%"/>
  <br><sub>How it works. Figure by the PaperOrchestra authors.</sub>
</div>

## Quick start

```bash
git clone https://github.com/shaunakgalvankar/openPaper.git
cd openPaper
cp .env.example .env
```

Open `.env` and fill in two lines, your model and its key:

```env
PAPER_MODEL=anthropic/claude-opus-5-5
ANTHROPIC_API_KEY=your-key
```

Then start it with Docker, which brings its own LaTeX (a download of about 1.6 GB):

```bash
docker compose up
```

and open <http://localhost:8501>.

<details>
<summary><b>Without Docker</b></summary>

You need Python 3.11 or newer, and LaTeX: `brew install --cask mactex-no-gui` on macOS, or
`sudo apt install texlive-latex-extra texlive-fonts-recommended texlive-science` on Ubuntu.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python orchestra.py setup    # choose a provider and save its key
python orchestra.py ui       # open the web app
```

</details>

## Choose your model

Write it as `provider/model`. These are a few; [docs/providers.md](docs/providers.md) has all of
them.

| You have | `PAPER_MODEL` | Key |
|---|---|---|
| Claude | `anthropic/claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/gpt-6.2-sol` | `OPENAI_API_KEY` |
| Gemini | `gemini/gemini-3.1-pro-preview` | `GEMINI_API_KEY` |
| Grok | `xai/grok-4.7` | `XAI_API_KEY` |
| DeepSeek | `deepseek/deepseek-v4-pro` | `DEEPSEEK_API_KEY` |
| Qwen | `qwen/qwen4-max` | `DASHSCOPE_API_KEY` |
| Kimi | `kimi/kimi-k3.1-pro` | `MOONSHOT_API_KEY` |
| GLM | `glm/glm-5.4` | `ZAI_API_KEY` |
| OpenRouter | `openrouter/any/model` | `OPENROUTER_API_KEY` |
| Ollama | `ollama/qwen3.6` | none |
| vLLM, SGLang, TensorRT-LLM, llama.cpp, LM Studio | `vllm`, `sglang`, `tensorrt`, `llamacpp`, `lmstudio` | none |
| Any other OpenAI-compatible server | `custom/model` | `LLM_BASE_URL` |

Check that it works before you start:

```bash
docker compose run --rm app python orchestra.py check     # with Docker
python orchestra.py check                                 # without
```

### Running on your own GPU or cluster

Point it at the server in `.env`. The model name can be left out: the server is asked.

```env
PAPER_MODEL=vllm
VLLM_BASE_URL=http://gpu-node:8000/v1
```

Give the model 32K tokens of context or more, or it cannot read all of your material
([details](docs/providers.md#your-own-machine-or-cluster)).

## Write a paper

You need a folder with two files, like [examples/quickstart](examples/quickstart):

| File | What to put in it |
|---|---|
| `idea_sparse.md` | The problem, your hypothesis, your method, your contributions |
| `experimental_log.md` | Setup, every result as a table, what you observed |
| `figures/` (optional) | Your own figures. Put each caption in a `.txt` file of the same name |

Paste them into the web app, or use the command line:

```bash
python orchestra.py write --raw_materials_dir examples/quickstart --use_plotting
```

With Docker, put your folder inside `my_paper/`; the paper appears in `paper_output/`:

```bash
docker compose run --rm app python orchestra.py write \
  --raw_materials_dir my_paper --output_dir paper_output/my_paper --use_plotting
```

| Option | What it does |
|---|---|
| `--model provider/model` | Use this model instead of `PAPER_MODEL` |
| `--use_plotting` | Make the figures too |
| `--latex_template_dir templates/cvpr2025` | Another template. Add your own as a folder in `templates/` |
| `--research_cutoff 2026-06` | Only cite papers published before this month |
| `--max_refinement_rounds 1 --num_reviews 1` | Faster and cheaper: one round of revision, one reviewer |
| `--max_papers 20 --max_figures 2` | Faster and cheaper: a shorter paper |

The result is `final_paper.pdf`, its LaTeX in `content_refinement_workdir/`, and the tokens it
used in `llm_usage.json`.

## Good to know

- **It can make things up, so check every claim against your notes.** The revision step tries to
  raise an AI reviewer's score, and may do it by inventing results. In our test with a local
  Qwen 3.6, the first draft was faithful, but the revision claimed comparisons with two systems
  that were never run. Compare `initial_draft.pdf` with the final paper, both in
  `content_refinement_workdir/`, or turn revision off with `--max_refinement_rounds 0`.
- **It is a first draft.** Know your venue's rules on AI-written text.
- **The model matters.** A small local model will finish a paper, but a weaker one.
- **Citations are real papers.** Each is found in Semantic Scholar, arXiv, OpenAlex or Crossref,
  or it is left out. Whether it supports the sentence that cites it is yours to check.
  The free `SEMANTIC_SCHOLAR_API_KEY` and `OPENALEX_API_KEY` find more of them.
- **Figures are drawn by code that the model writes**, run on your computer without your API
  keys in its environment. Docker isolates it further.
- **Your material goes only to the provider you chose**, and search keywords to the indexes
  above. With a local model, nothing else leaves your machine.

## Development

```bash
pip install -r requirements.txt pytest
python -m pytest
```

No test calls a real model. Adding a provider takes
[one entry in a table](docs/providers.md#adding-a-provider).

## Credits and citation

openPaper is built on **PaperOrchestra**, by
[Yiwen Song](https://research.google/people/yiwensong/),
[Yale Song](https://research.google/people/yalesong/),
[Tomas Pfister](https://research.google/people/105803/) and
[Jinsung Yoon](https://research.google/people/106672/) of Google Cloud AI Research. All credit
for the method is theirs.

- Paper: [PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper
  Writing](https://arxiv.org/abs/2604.05018)
  ([Google Research page](https://research.google/pubs/paperorchestra-a-multi-agent-framework-for-automated-ai-research-paper-writing/))
- Code: [google-research/paper-orchestra](https://github.com/google-research/paper-orchestra)

If openPaper helps your work, please cite their paper:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

## License

[Apache 2.0](LICENSE), like the original. The original code is Copyright 2026 Google LLC; files
that openPaper changed say so at the top. See [NOTICE](NOTICE).

This is not an officially supported Google product.
