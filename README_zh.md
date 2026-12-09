# VerdiWM

VerdiWM 是一个面向世界模型项目的本地研究工作台。它把模型、数据、评测方式和
研究目标连接成一套可重复的工作流。你可以用命令行自动执行，也可以打开本地
Workbench 查看项目、任务和结果。

## 安装

VerdiWM 1.0.4 需要 Linux 或 WSL2、Python 3.12 和
[uv](https://docs.astral.sh/uv/)。

安装 `uv` 后克隆仓库并创建锁定环境：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/littlamber/VerdiWM.git
cd VerdiWM
uv sync --locked --group dev
uv run verdi doctor
```

## 创建项目

提供模型目录、源码目录、数据目录和研究目标：

```bash
uv run verdi init \
  --model /path/to/model \
  --source /path/to/model-source \
  --data /path/to/data \
  --goal "提升长时域预测稳定性"
```

源码和权重可以放在不同目录。VerdiWM 会在当前工作目录生成项目配置，不会修改
模型和数据目录。输入发生变化时运行检查：

```bash
uv run verdi check
```

如果模型需要适配器或评测配置，可以生成接入问卷：

```bash
uv run verdi guide-model --output ./.verdiwm/onboarding-questions.json
```

## 运行研究任务

可以使用项目配置，也可以直接传入参数生成研究计划：

```bash
uv run verdi research plan \
  --model /path/to/model \
  --data /path/to/data \
  --goal "提升长时域交互一致性" \
  --budget 4gpu-hours \
  --mode hybrid \
  --output ./.verdiwm/research-plan.json
```

检查计划后显式确认运行：

```bash
uv run verdi research run \
  --plan ./.verdiwm/research-plan.json \
  --confirm
```

工作流覆盖模型接入、诊断、方法检索、候选评测和结果管理。任务可以随时查看、
取消或复现：

```bash
uv run verdi status CAMPAIGN_ID
uv run verdi cancel CAMPAIGN_ID
uv run verdi reproduce CAMPAIGN_ID
```

也可以直接运行任务，并把 checkpoint 作为资源传入：

```bash
uv run verdi run \
  --model /path/to/model \
  --data /path/to/data \
  --goal "提升动作条件预测能力" \
  --asset=--ckpt_path=/path/to/checkpoint.pt \
  --budget 8gpu-hour \
  --mode hybrid
```

## 配置 LLM 助手

VerdiWM 可以连接兼容 OpenAI API 的 LLM，用于整理诊断结果、检索相关方法、提出
候选方案和准备 adapter 工作区。LLM 配置是可选的。

创建配置文件，并将凭据单独保存为当前用户可读的文件：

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

兼容 OpenAI API 的服务只需要修改 `base_url` 和 `model`。本地 Ollama 或 vLLM
服务可以显式设置 `auth_required = false`。交互式终端也提供 `/llm` 配置入口。

## 打开 Workbench

启动本地可视化界面：

```bash
uv run verdi workbench --port 8765
```

浏览器打开 <http://127.0.0.1:8765>。Workbench 提供项目设置、研究模式、任务控制、
任务详情和交互式图谱。脚本仍可使用独立的 `verdiwm-workbench` 命令。

## CPU 示例

仓库包含一个无需模型安装的基础示例：

```bash
uv run python examples/portrait_first_minimal_loop_v1/run.py
```

## 支持平台

当前支持 Linux 和 Python 3.12。Windows 用户可以在 WSL2 中运行 VerdiWM。本地界面
只监听回环地址，每次启动时使用终端显示的登录令牌。

## 文档

- [English README](README.md)
- [模型接入](docs/ONBOARDING.md)
- [研究流程](docs/RUN_LIFECYCLE.md)
- [Workbench 认证](docs/LOCAL_HTTP_AUTH.md)
- [系统架构](docs/ARCHITECTURE.md)
- [贡献指南](CONTRIBUTING.md)
- [安全说明](SECURITY.md)
- [引用说明](docs/CITATION.md)

## 许可证

VerdiWM 使用 [Apache License 2.0](LICENSE) 发布。外部数据集、模型权重和上游项目
遵循各自的许可证。
