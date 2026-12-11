# Providers

Every model is written as `provider/model`. Run `python orchestra.py providers` for the list
and `python orchestra.py models PROVIDER` for the models your key can use.

The default models below are only what you get when you name a provider and no model. They
will age: name any newer model and it works without a code change.

## Cloud

| Provider | Write it as | Key in `.env` | Default model |
|---|---|---|---|
| Anthropic (Claude) | `anthropic/` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| OpenAI (GPT) | `openai/` | `OPENAI_API_KEY` | `gpt-6.2-sol` |
| Google (Gemini) | `gemini/` | `GEMINI_API_KEY`, or Vertex AI | `gemini-3.1-pro-preview` |
| xAI (Grok) | `xai/` | `XAI_API_KEY` | `grok-4.7` |
| Mistral | `mistral/` | `MISTRAL_API_KEY` | `mistral-large-latest` |
| Cohere | `cohere/` | `COHERE_API_KEY` | `command-a-plus-05-2026` |
| Meta (Muse) | `meta/` | `META_MODEL_API_KEY` | `muse-spark-1.3` |
| DeepSeek | `deepseek/` | `DEEPSEEK_API_KEY` | `deepseek-v4-pro` |
| Alibaba (Qwen) | `qwen/`, `qwen-cn/` | `DASHSCOPE_API_KEY` | `qwen4-max` |
| Moonshot (Kimi) | `kimi/`, `kimi-cn/` | `MOONSHOT_API_KEY` | `kimi-k3.1-pro` |
| Z.ai / Zhipu (GLM) | `glm/`, `glm-cn/` | `ZAI_API_KEY` / `ZHIPU_API_KEY` | `glm-5.4` |
| MiniMax | `minimax/`, `minimax-cn/` | `MINIMAX_API_KEY` | `MiniMax-M4` |
| StepFun | `stepfun/` | `STEPFUN_API_KEY` | `step-5` |
| ByteDance (Doubao) | `doubao/` | `ARK_API_KEY` | `doubao-seed-2-1-pro-260915` |
| Tencent (Hunyuan) | `hunyuan/` | `TENCENT_TOKENHUB_API_KEY` | `hy4` |
| Xiaomi (MiMo) | `mimo/` | `XIAOMI_API_KEY` | `mimo-v2.6-pro` |
| OpenRouter | `openrouter/` | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-5.5` |
| Together, Fireworks, Groq, Cerebras, DeepInfra, SiliconFlow, Novita, NVIDIA NIM, Hugging Face | `together/`, `fireworks/`, ... | see [.env.example](../.env.example) | |
| Azure OpenAI | `azure/<deployment>` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | |

The `-cn` names are for accounts on the mainland-China sites.

## Your own machine or cluster

| Server | Write it as | Usual address |
|---|---|---|
| Ollama | `ollama/qwen3.6` | `http://localhost:11434` |
| LM Studio | `lmstudio` | `http://localhost:1234/v1` |
| llama.cpp (`llama-server`) | `llamacpp` | `http://localhost:8080/v1` |
| vLLM | `vllm` | `http://localhost:8000/v1` |
| SGLang | `sglang` | `http://localhost:30000/v1` |
| TensorRT-LLM (`trtllm-serve`) | `tensorrt` | `http://localhost:8000/v1` |
| Anything OpenAI-compatible | `custom/model` | `LLM_BASE_URL` |

Without a model name, the server is asked what it serves. If the server is on another machine,
set its address in `.env`, for example `VLLM_BASE_URL=http://gpu-node:8000/v1`.

**From Docker**, `localhost` means your computer, so the addresses above work as they are. On
Linux, the server must also accept connections from the container: start Ollama with
`OLLAMA_HOST=0.0.0.0`, or vLLM with `--host 0.0.0.0`, and keep your firewall up, because that
opens it to your network too.

**Give the model enough context.** The section writer reads your notes, the conference
guidelines and the abstract of every cited paper, and writes a whole paper: plan on 32K tokens
at least, 64K to be comfortable. Ollama cuts long prompts without an error, so set
`OLLAMA_NUM_CTX`. If memory is short, use 32768 below and cite fewer papers with
`--max_papers 20`.

```bash
vllm serve MODEL --max-model-len 65536
python -m sglang.launch_server --model-path MODEL --context-length 65536
trtllm-serve MODEL --max_seq_len 65536 --max_num_tokens 65536   # without the second, 8192
llama-server -m MODEL.gguf -c 65536
```

**Thinking models are slow.** A local model that thinks before it answers can take minutes for
each of the 100 or so calls. `OLLAMA_THINK=false` turns it off; for other servers, use the
server's own setting.

**Seeing images is optional.** With a vision model, figures are checked by looking at them. A
text-only model works from text instead; this is detected automatically.

## Different models for different jobs

| Option | Job | Default |
|---|---|---|
| `--model` | everything below | `PAPER_MODEL` |
| `--writer_model_name` | outline, literature review, writing | `--model` |
| `--reflection_model_name` | reviewing and revising | `--model` |
| `--plotting_model_name` | figures | `--model` |
| `--search_model_name` | choosing papers to cite (a cheap model is fine) | the writer |
| `--image_model_name` | drawing diagrams | the writer's provider, else `code` |

For example, write with Claude but let a local model choose the papers:

```bash
python orchestra.py write --model anthropic/claude-opus-5-5 --search_model_name ollama/qwen3.6 ...
```

Diagrams use an image model only if your own provider has one (OpenAI, Gemini, Grok,
OpenRouter). Otherwise your model draws them in matplotlib. Nothing is sent to a provider that
you did not choose, even if its key is in `.env`.

## Adding a provider

If it has an OpenAI-compatible API, add one entry to `PROVIDERS` in
[utils/llm/providers.py](../utils/llm/providers.py). Without any code, set `LLM_BASE_URL` and
`LLM_API_KEY` and use `custom/model`.
