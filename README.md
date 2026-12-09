# VerdiWM

VerdiWM is a local research workbench for improving world-model projects. It
connects a model, its data, an evaluation method, and a research goal into one
repeatable workflow. Use the command line for automation or open the local
Workbench for a visual view of projects, tasks, and results.

## Install

VerdiWM 1.0.4 requires Linux or WSL2, Python 3.12, and [uv](https://docs.astral.sh/uv/).

Install `uv`, then clone the repository and create the locked environment:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/littlamber/VerdiWM.git
cd VerdiWM
uv sync --locked --group dev
uv run verdi doctor
```

## Start a project

Give VerdiWM the model directory, source directory, data directory, and a goal:

```bash
uv run verdi init \
  --model /path/to/model \
  --source /path/to/model-source \
  --data /path/to/data \
  --goal "improve long-horizon prediction stability"
```

The source and weights can live in different directories. VerdiWM writes the
project configuration beside the command's working directory and leaves model
and data directories unchanged. Run the project check whenever you change an
input:

```bash
uv run verdi check
```

For a model that needs an adapter or an evaluation setup, generate the guided
questionnaire:

```bash
uv run verdi guide-model --output ./.verdiwm/onboarding-questions.json
```

## Run research

Create a plan from the project configuration or pass the inputs directly:

```bash
uv run verdi research plan \
  --model /path/to/model \
  --data /path/to/data \
  --goal "improve long-horizon interaction consistency" \
  --budget 4gpu-hours \
  --mode hybrid \
  --output ./.verdiwm/research-plan.json
```

Review the plan and start it with one explicit confirmation:

```bash
uv run verdi research run \
  --plan ./.verdiwm/research-plan.json \
  --confirm
```

The workflow covers model onboarding, diagnostics, method search, candidate
evaluation, and result tracking. A project can be resumed, inspected, or
cancelled at any time:

```bash
uv run verdi status CAMPAIGN_ID
uv run verdi cancel CAMPAIGN_ID
uv run verdi reproduce CAMPAIGN_ID
```

For a direct run, use the model checkpoint as an asset:

```bash
uv run verdi run \
  --model /path/to/model \
  --data /path/to/data \
  --goal "improve action-conditioned prediction" \
  --asset=--ckpt_path=/path/to/checkpoint.pt \
  --budget 8gpu-hour \
  --mode hybrid
```

## Use an LLM assistant

VerdiWM can connect to an OpenAI-compatible LLM to organize diagnostic results,
search for related methods, propose ideas, and prepare an adapter workspace.
This integration is optional.

Create a configuration file and keep the credential in a separate owner-only
file:

```bash
mkdir -p ~/.config/verdiwm
cat > ~/.config/verdiwm/config.toml <<'EOF'
[llm]
base_url = "https://api.openai.com"
model = "gpt-4.1"
api_style = "responses"
token_file = "auth"
EOF
read -r -s -p 'LLM API key: ' VERDI_LLM_KEY
printf '\n'
printf '%s' "$VERDI_LLM_KEY" > ~/.config/verdiwm/auth
unset VERDI_LLM_KEY
chmod 600 ~/.config/verdiwm/auth
uv run verdi llm status
```

OpenAI-compatible providers only need a different `base_url` and `model`. A
local Ollama or vLLM service can set `auth_required = false` explicitly. The
interactive shell also exposes the setup as `/llm`.

## Open the Workbench

Start the local visual interface:

```bash
uv run verdi workbench --port 8765
```

Open <http://127.0.0.1:8765>. The Workbench provides project setup, research
modes, task control, task details, and an interactive graph. The standalone
`verdiwm-workbench` command remains available for scripts.

## CPU example

The repository includes a small example that exercises the workflow without a
model installation:

```bash
uv run python examples/portrait_first_minimal_loop_v1/run.py
```

## Supported platforms

The supported environment is Linux with Python 3.12. Windows users can run
VerdiWM inside WSL2. The local interface listens on the loopback address and
uses a per-start login token shown by the terminal.

## Documentation

- [Chinese README](README_zh.md)
- [Model onboarding](docs/ONBOARDING.md)
- [Research lifecycle](docs/RUN_LIFECYCLE.md)
- [Workbench authentication](docs/LOCAL_HTTP_AUTH.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)
- [Citation](docs/CITATION.md)

## License

VerdiWM is distributed under the [Apache License 2.0](LICENSE). External
datasets, model weights, and upstream projects keep their own licenses.
