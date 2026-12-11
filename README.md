# 🧵 LoreWeaver —— 基于 RAG 与多模态大模型的世界观知识管理与辅助创作系统

> **智能实训课程项目** ｜ 对应选题报告《基于 RAG 与多模态大模型的世界观知识管理与辅助创作系统（LoreWeaver）》

LoreWeaver 面向原创世界观（OC / 小说 / 跑团 / 游戏叙事）创作者，以 **混合检索 RAG（ChromaDB 向量检索 + BM25 关键词检索 + RRF 倒数排序融合）** 为底层知识中枢，以 **多工具意图路由创作智能体（Agent）** 与 **两阶段多模态视觉原型图工作流** 为上层引擎，帮助创作者解决设定资料分散、长篇创作“吃书 / OOC”、以及角色/场景概念图与文字设定脱节三大核心痛点。

---

## ✨ 核心特性

- **多格式设定知识库与标题层级切片**：支持 Markdown (`.md`)、纯文本 (`.txt`，自动 UTF-8 / GBK 识别) 与 Word (`.docx`，含段落与表格) 文档解析；按标题层级保留 `section_path` 上下文，并按「人物 OC / 势力阵营 / 地理环境 / 力量规则 / 历史时间线」五大维度结构化管理。
- **混合检索与原文编号溯源**：结合 ChromaDB 语义向量检索与 `jieba` 分词 + 二元组 BM25 关键词检索，通过 RRF（Reciprocal Rank Fusion）融合排序，确保专有名词、纪年数字与规则条款高召回，所有生成结论附带 `[1]`、`[2]` 可展开原文溯源。
- **多工具智能体创作台**：支持**自动意图路由 (Auto)** 与手动切换五大专业工具：
  - 📖 **资料检索问答 (QA)**：严格基于世界观知识库回答，拒绝无据臆造；
  - 💡 **设定灵感扩展 (Expand)**：围绕既有世界观规则拓展新角色、新势力或支线构想；
  - ✍️ **防 OOC 续写润色 (Polish)**：支持显式挂载核心人物/规则文档作为强制上下文；
  - ⚠️ **设定冲突检测 (Conflict Check)**：逐条比对草稿与既有设定，输出结构化冲突报告与修正建议；
  - 🎨 **视觉 Prompt 提炼 (Visual Prompt)**：从设定档案中提炼结构化六要素英文绘画提示词。
- **两阶段 OC / 场景原型图工坊**：先由 Agent 提取可自由微调的六要素结构化英文 Prompt（外貌特征、服饰道具、姿态神情、场景氛围、画风预设、画质修饰 + 负向词），再调用文生图 API 生成高清概念图并自动落盘至项目画廊，内置 5 套画风预设（二次元立绘、奇幻概念原画、赛博朋克、水墨古风、写实电影光影）。
- **内置示例世界观 & 零 API Key 离线 Mock 模式**：内置完整原创世界观《悬铃群岛：余响纪年》（6 份设定文档 + 20 题评测集），一键导入即可体验全流程；默认开启离线 Mock 演示模式，无需联网与密钥即可完整复现检索、对话、生图与评测闭环。
- **三基线自动化对比评测**：内置隔离沙盒评测管线，一键对比 `no_rag`、`bm25_rag`、`hybrid_agent` 三套方案的 7 项核心指标，并自动导出 JSON 报告与 Matplotlib 对比柱状图。

---

## 📁 分层模块化目录结构

```text
lore-weaver/
├── app.py                              # Streamlit 应用统一入口与页面调度
├── pyproject.toml                      # 项目元数据、Python 3.12 约束与 uv / pytest 配置
├── requirements.txt                    # 锁定版本的直接依赖清单（pip 备选安装）
├── uv.lock                             # uv 精确锁文件
├── .env.example                        # 环境变量配置模板（硅基流动 / 智谱 / 百炼）
├── .gitignore                          # Git 忽略规则（虚拟环境、密钥、运行时数据与缓存）
├── README.md                           # 项目说明与复现指南
│
├── sample_world/                       # 内置示例世界观：《悬铃群岛：余响纪年》
│   ├── manifest.json                   # 示例文档清单与分类元数据
│   ├── 01_character_lin_qinghe.md      # 人物 OC：林清禾
│   ├── 02_character_shen_lan.md        # 人物 OC：沈岚
│   ├── 03_faction_clockwork_guild.md   # 势力阵营：发条共鸣师公会 / 断弦兄弟会 / 苍穹观测院
│   ├── 04_geography_floating_archipelago.md  # 地理环境与空域禁令
│   ├── 05_magic_system_resonance.md    # 力量规则：音律共鸣术与铁律
│   ├── 06_history_timeline.md          # 历史时间线：发条历纪年表
│   └── eval_dataset.json               # 20 题自动化对比评测数据集（QA / 防 OOC / 冲突检测）
│
├── src/                                # 核心业务与算法层（与 UI 框架完全解耦）
│   ├── config.py                       # AppConfig 配置管理、五大设定分类与 5 套画风预设
│   ├── models.py                       # 全局共享 Pydantic v2 数据模型
│   ├── api_client.py                   # OpenAI 兼容 API 客户端（含指数退避重试与高保真 Mock 引擎）
│   ├── rag/                            # 文档解析与切分模块
│   │   ├── parser.py                   # Markdown / TXT / DOCX 解析器
│   │   └── chunker.py                  # 标题层级感知滑动窗口切片器
│   ├── storage/                        # 持久化与混合检索存储层
│   │   ├── db.py                       # SQLite (WAL) 项目、文档、切片、会话与图像资产管理
│   │   └── vector_store.py             # ChromaDB 向量 + BM25 关键词 + RRF 混合检索封装
│   ├── agent/                          # 智能体编排与工具集
│   │   ├── prompts.py                  # 五大创作模式 System Prompt 与引用格式化模板
│   │   ├── tools.py                    # 5 个核心创作工具与 OpenAI Tool Schema 定义
│   │   └── orchestrator.py             # 自动意图路由、流式生成与会话持久化编排器
│   ├── multimodal/                     # 多模态图像生成模块
│   │   └── image_gen.py                # 两阶段视觉 Prompt 提炼、文生图落盘与画廊服务
│   └── eval/                           # 自动化评测模块
│       └── benchmark.py                # 隔离沙盒三基线对比评测与 Matplotlib 图表导出
│
├── ui/                                 # Streamlit 交互界面层
│   ├── common.py                       # 服务依赖容器、全局侧边栏、项目切换与 API 热配置
│   ├── kb_page.py                      # 📚 设定资料库页面
│   ├── chat_page.py                    # 💬 智能体创作台页面
│   ├── studio_page.py                  # 🎨 OC/场景原型图工坊页面
│   └── eval_page.py                    # 📊 评测与历史记录页面
│
└── tests/                              # 自动化测试套件（49 项单测与端到端测试）
    ├── test_config_and_client.py       # 配置、模型、Mock 引擎与重试逻辑测试
    ├── test_rag_storage.py             # 解析器、切片器、SQLite 与混合检索测试
    ├── test_agent_multimodal.py        # 5 大工具、路由编排与两阶段生图测试
    ├── test_eval.py                    # 评测集、指标口径与三基线沙盒测试
    └── test_e2e.py                     # 完整业务闭环与 Streamlit 四页面渲染 E2E 测试
```

> **运行时数据目录（已配置 `.gitignore`，自动创建）**：`data/loreweaver.db`（SQLite 数据库）、`data/chroma/`（ChromaDB 向量持久化目录）、`data/generated_images/`（生成的 PNG 原型图）、`data/eval_results/`（评测 JSON 报告与 PNG 图表）。

---

## 🛠️ 环境要求与一键安装启动

### 环境要求

- **Python 3.12**（`pyproject.toml` 明确约束 `>=3.12,<3.13`，以保证 `chromadb` 等底层依赖在 Windows/macOS/Linux 上的最佳兼容性）
- 推荐使用 [`uv`](https://docs.astral.sh/uv/) 进行环境与依赖管理（自动拉取并隔离 Python 3.12 环境）

### 方式一：使用 `uv` 一键安装与启动（推荐）

```bash
# 1. 进入项目根目录
cd lore-weaver

# 2. 创建 Python 3.12 虚拟环境并同步锁文件依赖
uv venv --python 3.12
uv sync

# 3. 启动 Streamlit Web 应用（默认端口 8501）
uv run streamlit run app.py
```

启动后在浏览器访问 `http://localhost:8501` 即可进入系统。

### 方式二：使用 `venv` + `requirements.txt` 安装（备选）

若环境中未安装 `uv`，可直接使用 Python 3.12 标准虚拟环境与 `requirements.txt`：

```bash
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 🔑 API Key 配置指南（一站式硅基流动 / 多平台兼容）

LoreWeaver 采用标准 OpenAI 兼容协议，默认对接 **硅基流动（SiliconFlow）**，仅需 **一个 API Key** 即可同时驱动对话大模型、中文向量 Embedding 与文生图模型。

### 1. 通过 `.env` 文件配置（推荐长期使用）

复制 `.env.example` 为 `.env` 并填入密钥（`.env` 已被 `.gitignore` 忽略，不会进入 Git 仓库）：

```bash
cp .env.example .env
```

`.env` 示例（硅基流动默认配置）：

```env
API_BASE_URL=https://api.siliconflow.cn/v1
API_KEY=sk-你的硅基流动APIKey
CHAT_MODEL=deepseek-ai/DeepSeek-V3
EMBEDDING_MODEL=BAAI/bge-m3
IMAGE_MODEL=black-forest-labs/FLUX.1-schnell
MOCK_MODE=false
```

> **提示**：生图模型亦可在硅基流动切换为 `Kwai-Kolors/Kolors`（擅长国风与二次元风格）。

### 2. 通过侧边栏「⚙️ API 与模型配置」热覆盖（适合演示与临时切换）

无需重启服务或修改 `.env`：展开左侧边栏 **「⚙️ API 与模型配置」**，关闭 **「离线 Mock 演示模式」**，填入 `API Base URL`、`API Key` 及各模型名称，点击 **「应用配置」** 即可实时生效；点击 **「重置默认」** 可随时恢复 `.env` 初始配置。

### 3. 兼容其他 OpenAI 协议平台

| 平台 | `API_BASE_URL` | 推荐对话模型 | 推荐向量模型 | 推荐生图模型 |
| :--- | :--- | :--- | :--- | :--- |
| **硅基流动（默认）** | `https://api.siliconflow.cn/v1` | `deepseek-ai/DeepSeek-V3` | `BAAI/bge-m3` | `black-forest-labs/FLUX.1-schnell` / `Kwai-Kolors/Kolors` |
| **智谱 BigModel** | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-plus` | `embedding-3` | `cogview-3-plus` |
| **阿里云百炼 DashScope** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` | `text-embedding-v3` | *(按平台生图接口或搭配硅基流动)* |

---

## 🟢 离线 Mock 演示模式说明（零 API Key 开箱体验）

为方便课程评审、离线答辩与助教零门槛复现，系统内置高保真离线 Mock 引擎：

- **自动启用机制**：当 `MOCK_MODE=true` **或** `API_KEY` 为空时，`AppConfig.effective_mock_mode` 自动生效，侧边栏顶部显示 **「🟢 离线 Mock 演示模式」** 状态标识。
- **全流程真实闭环**：
  - **向量检索**：基于 `jieba` 分词 + 字符二元组确定性哈希生成 256 维 L2 归一化向量并真实写入 ChromaDB，与真实 BM25 + RRF 协同检索；
  - **创作对话与冲突检测**：根据系统提示词与检索到的 `[1]`、`[2]` 设定上下文生成上下文感知回复、防 OOC 续写、结构化冲突检测与 JSON 六要素视觉 Prompt；
  - **概念原型图生成**：使用 Pillow 渲染带配色渐变、画风标签与六要素摘要的 768×768 PNG 概念卡并落盘入库，支持预览、下载与画廊管理；
  - **自动化对比评测**：完整执行三基线隔离评测并生成真实 JSON 报告与 PNG 图表。

---

## 🖥️ 四大核心功能页面使用说明

左侧边栏支持**多世界观项目切换 / 新建**、**页面导航**与**API 配置热更新**。

### 1. 📚 设定资料库（`ui/kb_page.py`）
- **一键导入示例世界观**：点击 **「🚀 一键导入示例世界观（悬铃群岛）」**，幂等导入 6 份涵盖五大分类的设定文档并自动完成切片与索引。
- **上传设定文档**：支持上传 `.md` / `.txt` / `.docx` 文件，自定义文档标题与所属设定分类（人物 OC / 势力阵营 / 地理环境 / 力量规则 / 历史时间线），即时构建 ChromaDB + BM25 索引。
- **文档与切片浏览**：支持按分类与关键词筛选文档，展开查看切片详情（含 `section_path` 与字符数），支持单篇文档重建索引或删除（同步清理 SQLite 与 ChromaDB）。
- **混合检索与原文溯源测试**：内置检索沙盒，可自由切换 `hybrid` / `bm25` / `vector` 策略、限定分类与 Top-K，直观对比 Vector 分数、BM25 分数与 RRF 综合分。

### 2. 💬 智能体创作台（`ui/chat_page.py`）
- **六种模式选择**：支持 **🤖 智能自动路由 (Auto)**，或手动锁定 QA 问答 / 灵感扩展 / 防 OOC 续写润色 / 设定冲突检测 / 视觉 Prompt 提炼。
- **精准上下文控制**：支持按设定分类过滤检索范围，以及**挂载核心设定文档**（将关键人设或铁律强制注入续写与冲突校验上下文）。
- **一键体验典型场景**：顶部提供「🔍 设定问答」「⚠️ 冲突检测」「✍️ 防 OOC 续写」「💡 灵感扩展」四个快捷示例按钮，点击即触发流式回复并展示可展开的 `[1]`、`[2]` 原文引用卡片，会话历史自动持久化至 SQLite。

### 3. 🎨 OC/场景原型图工坊（`ui/studio_page.py`）
- **阶段一：提炼六要素视觉 Prompt**：从当前项目设定档案（优先展示人物 OC 与地理环境）或自定义描述出发，选择 5 套画风预设之一并可选补充构图要求，一键提炼可自由编辑的 6 项英文视觉要素（`subject_appearance`、`outfit_props`、`pose_expression`、`scene_atmosphere`、`art_style`、`quality_modifiers`）、汇总 Prompt 与负向词，并附带设定原文引用。
- **阶段二：生成概念原型图**：选择画幅尺寸（`1024x1024` / `768x1024` / `1024x768`），点击生成后实时渲染、预览并提供 PNG 下载。
- **视觉原型图资产画廊**：以三列卡片网格集中管理当前项目所有概念图，支持查看完整 Prompt 明细、下载与删除。

### 4. 📊 评测与历史记录（`ui/eval_page.py`）
- **自动化对比评测**：可预览 `sample_world/eval_dataset.json`（20 题，覆盖 QA、防 OOC 与防吃书冲突检测），调节 Top-K 后点击 **「🧪 一键运行三基线对比评测」**，查看 KPI 对比表、渲染后的指标/延迟对比图、单题明细过滤与 JSON 报告下载。
- **会话与资产历史**：按项目与模式检索历史对话记录（含引用溯源）与历史生成图像资产，支持导出对话记录为 Markdown 文件。

---

## 📊 自动化对比评测脚本与三基线指标说明

除在 Web 界面运行外，也可直接通过命令行执行自动化对比评测：

```bash
# 运行默认三基线完整评测（使用 sample_world/eval_dataset.json，输出至 data/eval_results/）
uv run python -m src.eval.benchmark

# 可选参数示例：自定义 Top-K、方法子集或输出目录
uv run python -m src.eval.benchmark --top-k 5 --methods no_rag bm25_rag hybrid_agent --output-dir data/eval_results
```

评测会在**独立临时 SQLite + ChromaDB 沙盒**中运行，不会污染现有项目数据，结束后自动输出：
- `data/eval_results/latest_eval_report.json`（完整聚合指标与逐题评测明细）
- `data/eval_results/metrics_comparison.png`（三基线核心质量指标分组柱状图）
- `data/eval_results/latency_comparison.png`（三基线平均单题延迟对比图）

### 三大对比基线

| 基线代号 | 中文名称 | 检索与生成机制 |
| :--- | :--- | :--- |
| `no_rag` | 无 RAG 基线 | 不检索世界观知识库，直接由大模型裸答 |
| `bm25_rag` | 仅 BM25 检索 RAG | 仅使用 `jieba` + 二元组 BM25 词法检索后注入上下文作答 |
| `hybrid_agent` | 混合检索 RAG + Agent | ChromaDB 向量 + BM25 + RRF 混合检索，结合专业防 OOC / 冲突检测 Agent 工具链 |

### 7 项核心评测指标

1. **Doc Hit@K**：Top-K 检索结果中命中至少一篇参考设定文档的比例；
2. **MRR（Mean Reciprocal Rank）**：首个命中参考文档排名倒数的平均值，衡量排序精准度；
3. **关键词召回率（KW Recall）**：回复中覆盖标准答案核心设定关键词的平均比例（已做空格与千分位逗号归一化）；
4. **防 OOC 通过率（Anti-OOC）**：在含禁用项约束的题目中不违规违背人设红线的通过率（支持否定/禁止语境与引述豁免识别）；
5. **冲突检出率（Conflict Detection）**：在吃书/设定矛盾类题目中成功检出冲突的比例；
6. **引用溯源率（Citation Rate）**：回复中包含有效编号引用 `[1]..[9]` 的比例；
7. **平均响应延迟（Avg Latency, ms）**：单题端到端平均耗时。

### 离线 Mock 模式参考基线结果（20 题，`top_k=5`）

| 评测方法 | Hit@K | MRR | KW 召回 | 防 OOC | 冲突检测 | 溯源率 | 平均延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_rag`（无 RAG 基线） | 0.0% | 0.000 | 0.0% | 0.0% | 0.0% | 0.0% | 0.06 |
| `bm25_rag`（仅 BM25 检索 RAG） | 100.0% | 0.975 | 47.2% | 83.3% | 0.0% | 100.0% | 23.09 |
| `hybrid_agent`（混合检索 RAG + Agent） | 100.0% | **1.000** | **49.9%** | **83.3%** | **25.0%** | **100.0%** | 34.30 |

> 切换为云端真实大模型（如 SiliconFlow `deepseek-ai/DeepSeek-V3` + `BAAI/bge-m3`）后，关键词召回与复杂语义冲突检出率将进一步显著提升。

---

## 🧪 单元测试与端到端测试

项目包含 5 个测试模块、共 **49 项自动化测试用例**，覆盖配置与重试客户端、文档解析/切片/混合存储、五工具 Agent 与两阶段生图、三基线评测管线以及全流程 + Streamlit 四页面 AppTest 渲染验证：

```bash
# 运行全部测试（默认全离线，无需 API Key）
uv run pytest -v

# 按模块运行示例
uv run pytest tests/test_rag_storage.py -v
uv run pytest tests/test_agent_multimodal.py -v
uv run pytest tests/test_eval.py tests/test_e2e.py -v
```

---

## 📄 许可与声明

本项目为高校智能实训课程开发作品，内置示例世界观《悬铃群岛：余响纪年》为原创测试设定资料。请在配置真实云端 API Key 时妥善保管 `.env` 文件，切勿将其提交至公共代码仓库。
