# Enterprise RAG Core Pipeline

> 私有化部署的企业知识库智能问答系统 —— 把分散的企业文档变成一个能多轮对话、自动引用来源、并主动拒答的问答 Agent。

基于 **LangChain + LangGraph** 构建，采用 **BM25 + FAISS 混合检索（RRF 融合）**，配合查询改写、任务拆解、工具调用与幻觉校验，把"文档分散、人工答疑低效、模型乱答"这几个企业落地痛点一次性解决。LLM 走 OpenAI 兼容 / Anthropic 兼容协议，可对接火山方舟、DeepSeek、OpenAI、vLLM、Ollama 等；向量模型支持本地化（无需联网调 API），适合内网私有化部署。

## 为什么做这个

企业知识（制度、手册、教材、报告）通常散落在一堆 PDF/DOCX 里，员工找答案靠人工翻、靠同事问，效率低且不一致。直接丢给大模型又会"一本正经地胡说"。本项目用 RAG + 工程化手段解决三件事：

- **找得到**：混合检索（关键词 + 语义）保证相关片段被召回，避免漏检。
- **答得准**：只基于检索到的上下文作答，每条结论标注来源页码。
- **不乱说**：上下文不足时主动拒答；可选的幻觉校验进一步过滤无依据的回答。

实测在《操作系统》知识库上，混合检索相比纯关键词基线把**幻觉率从 0.44 降到 0.22（下降约 50%）**。

## 核心特性

| 能力 | 说明 |
|---|---|
| 📄 文档处理 | PDF/DOCX 加载、清洗、切片，输出带页码元数据的 JSONL chunk |
| 🔍 混合检索 | BM25 稀疏 + FAISS 稠密向量，RRF 融合去重；可选 PGVector、可选 cross-encoder 重排 |
| 🧠 LangGraph Agent | 查询改写（解决多轮断层）→ 任务拆解 → 检索 → 上下文充分性判断 → 生成 → 幻觉校验 |
| 🛠️ 工具调用 | LLM 自主调用通用工具：知识库检索、安全计算器、文档摘要 |
| 💬 多轮记忆 | 基于会话 ID 的多轮上下文 |
| 🔌 多模型支持 | OpenAI 兼容 / Anthropic 兼容；本地向量模型（bge 系列），可纯内网运行 |
| 🌐 接口 | CLI（ingest/index/ask/chat/serve/evaluate）+ FastAPI（含 API Key 鉴权） |
| 📊 评估 | Recall@k / MRR / Faithfulness（LLM judge）/ 拒答准确率，支持基线对比量化幻觉下降 |
| 🔐 安全 | 密钥仅走环境变量，配置文件零明文；`.env` 默认忽略 |

## 架构概览

```text
文档(PDF/DOCX)
   │  ingest: 加载 → 清洗 → 切片
   ▼
chunks.jsonl ──► 索引: BM25(pickle) + FAISS(local embedding) [+ PGVector]
                          │
用户提问 ──► LangGraph Agent
   rewrite_query   多轮问题改写（解决上下文断层）
     → decompose   复杂问题拆成 1–4 个子问题
     → retrieve    各子问题混合检索 + 重排，RRF 融合去重
     → check_context  上下文不足 → 拒答
     → generate    基于上下文作答 + 自主调用工具(计算器/摘要)
     → check_hallucination  可选答案支撑性校验
   ▼
带来源引用的答案
```

## 技术栈

LangChain · LangGraph · FAISS · rank-bm25 · sentence-transformers(本地向量) · langchain-postgres(PGVector) · FastAPI · Typer · loguru · PyMuPDF · python-docx

## 第一版范围

已实现核心管线：

- PDF/DOCX 文档加载与清洗
- JSONL chunk 生成
- BM25 sparse index
- FAISS dense vector index
- 可选 PGVector index
- RRF 混合检索
- 可选 cross-encoder rerank
- LangGraph 多轮问答（含任务拆解 + 工具调用）
- 通用工具：知识库检索、安全计算器、文档摘要
- FastAPI HTTP 服务（chat / search / ingest / index）
- 评估框架（Recall@k / MRR / Faithfulness / 拒答准确率）

暂不包含：OCR 扫描 PDF、Excel/CSV 问数、前端页面。

## 安装

建议使用 Python 3.11。当前代码也会尽量兼容更高版本，但部分向量/机器学习依赖在新 Python 版本上可能下载较慢或缺少轮子。

```bash
cd d:/coding/rag
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash
pip install -e .[dev]
cp .env.example .env
```

可选功能：

```bash
# 本地向量检索（FAISS 语义召回，安装 torch + sentence-transformers）
pip install -e .[rerank]

# PGVector 支持
pip install -e .[pgvector]

# HTTP API 服务
pip install -e .[api]
```

> 本地向量模型默认从 hf-mirror.com 下载（国内可达）。如需自定义可在 `config.yaml` 设 `embeddings.hf_endpoint`，或导出环境变量 `HF_ENDPOINT`。

在 `.env` 中填入：

```env
LLM_API_KEY=...
EMBED_API_KEY=...
```

默认配置在 `config.yaml`，默认使用 OpenAI-compatible 接口。你可以将 `llm.base_url` 改成 DeepSeek、OpenAI-compatible vLLM/Ollama、或其他兼容服务。

## 使用

### 1. 放入文档

把 PDF/DOCX 放到：

```text
data/raw/
```

### 2. 清洗与切片

```bash
rag ingest
```

输出：

- `data/cleaned/*.json`
- `data/chunks/chunks.jsonl`

### 3. 构建索引

```bash
rag index build
rag index status
```

### 4. 检索测试

```bash
rag index search "你的问题"
```

### 5. 命令行问答

```bash
rag ask "你的问题"          # 单次提问（脚本友好）
rag chat --session default # 交互式多轮问答
```

### 6. HTTP API 服务

安装 API 依赖并启动：

```bash
pip install -e .[api]
rag serve --host 127.0.0.1 --port 8000
```

可选鉴权：设置环境变量 `RAG_API_KEY` 后，除 `/health` 外所有接口都需要请求头 `X-API-Key`。不设则不鉴权（仅建议内网/本地）。

接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活检查（无需鉴权） |
| POST | `/v1/chat` | 问答：`{"message": "...", "session_id": "default"}` |
| POST | `/v1/search` | 检索：`{"query": "...", "top_k": 5}` |
| POST | `/v1/ingest` | 触发清洗+切片：`{"reset": false}` |
| POST | `/v1/index/build` | 重建索引 |
| GET | `/v1/index/status` | 索引状态 |

示例：

```bash
curl -s http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $RAG_API_KEY" \
  -d '{"message":"差旅住宿一线城市每晚上限是多少？","session_id":"u1"}'
```

交互式文档：启动后访问 `http://127.0.0.1:8000/docs`。

### 7. 评估（量化召回与幻觉）

准备 gold 数据集 `data/evaluation/gold_qa.jsonl`（每行一条）：

```json
{"question": "...", "expected_answer": "...", "expected_sources": ["travel_policy.docx"], "answerable": true}
{"question": "知识库外的问题", "expected_sources": [], "answerable": false}
```

运行：

```bash
rag evaluate                 # 含 LLM faithfulness 判定（调用 chat 模型）
rag evaluate --no-judge      # 只算检索指标，不调用 API
rag evaluate --k 5 --dataset path/to/gold.jsonl
```

指标说明：

| 指标 | 含义 |
|---|---|
| Recall@k | 期望来源是否出现在 top-k 召回中 |
| MRR | 正确来源的平均倒数排名 |
| Faithfulness | LLM 判定答案是否被检索上下文支持（幻觉的反向指标） |
| Refusal accuracy | 知识库外问题是否被正确拒答、库内问题是否被正常作答 |

**如何度量「幻觉降低」**：把同一份 gold 数据集分别在「弱基线」和「优化版」上跑 `rag evaluate`，对比 Faithfulness。基线用环境变量临时关闭语义检索：

```bash
# 基线：仅 BM25 关键词检索
RAG_RETRIEVAL__USE_FAISS=false rag evaluate
# 优化版：BM25 + FAISS 混合检索
rag evaluate
```

本项目在《王道操作系统》知识库（9 题）上的实测：

| | 基线（仅 BM25） | 优化版（BM25+FAISS 混合） |
|---|---|---|
| Faithfulness | 0.556 | 0.778 |
| 幻觉率 (1−Faithfulness) | 0.444 | 0.222 |

混合检索使幻觉率下降约 50%（0.444 → 0.222），优于「降低 30%」目标。结果存于 `data/evaluation/results/`。

结果写入 `data/evaluation/results/latest.json`。

## Agent 工作流

`rag ask` / `rag chat` / `/v1/chat` 背后是一个 LangGraph 状态机：

```text
rewrite_query   多轮问题改写，解决上下文断层
  → decompose   复杂问题拆解为 1-4 个子问题（任务拆解）
  → retrieve    各子问题分别混合检索 + rerank，按 chunk 去重合并
  → check_context  上下文不足则进入拒答分支
  → generate_answer  基于上下文作答，可自主调用通用工具
  → check_hallucination  可选的答案支撑性校验
```

**通用工具**（`generate_answer` 阶段由 LLM 自主决定是否调用）：

| 工具 | 用途 |
|---|---|
| `calculate` | 安全算术计算（仅允许数值与 + - * / // % **，拦截任意代码） |
| `summarize_source` | 汇总指定来源文件的关键内容 |
| `retrieve_knowledge_base` | 知识库检索（也可作为独立工具暴露） |

模型不支持工具调用时自动降级为普通生成，不影响问答。

## PGVector 可选模式

> 状态：**代码就绪、待启用**。PGVector 与 FAISS 同为 dense 向量检索，单机开发用 FAISS 即可；
> 需要多实例共享索引或数据库持久化时再启用 PGVector。启用后它作为第三路 dense retriever 参与 RRF 融合。

需要先安装依赖并准备一个 Postgres + pgvector 实例：

```bash
pip install -e .[pgvector]
docker compose up -d        # 需本机已装 Docker
```

设置 `.env`：

```env
PGVECTOR_DSN=postgresql+psycopg://raguser:ragpass@localhost:5432/ragdb
```

在 `config.yaml` 中开启：

```yaml
retrieval:
  use_pgvector: true
```

然后重新构建索引：

```bash
rag index build
```

## 扫描版 PDF 说明

第一版仅支持文本型 PDF。扫描件或图片 PDF 需要后续接 OCR（例如 PaddleOCR、MinerU 或 unstructured）。

## 安全说明

- 不要把 API key 写入 `config.yaml`。
- 使用 `.env` 或系统环境变量存放密钥。
- `.env` 与本地 data/index 文件已加入 `.gitignore`。
