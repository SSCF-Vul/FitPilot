# FitPilot — 智能健身与训练记录 AI Agent 全栈助手

<p align="center">
  <b>Python · FastAPI SSE · LangGraph · Agentic RAG · SQLite Dual-DB · Docker + Nginx</b>
</p>

FitPilot 是一个面向力量训练场景的 **AI Agent 全栈应用**，打通自然语言训练记录（新建 / 向前指代修改 / 逻辑软删除）、跨会话个人成绩与 PR 趋势查询、动作纠错与渐进超负荷加重建议的完整工程闭环。

相比简单的单轮 Prompt/API 问答 Demo，FitPilot 重点落地了 **读写分离混合编排、人机协同与幂等落库、长短期双库记忆与跨会话任务域 TTL、加权 RRF 混合检索调优、分阶段 Trace 延迟优化以及多访客安全隔离**。

---

## 系统总架构

![FitPilot v2.2 系统总架构图](docs/architecture.png)

---

## 核心工程亮点

1. **二级瀑布路由与 TTFT 延迟优化**
   - 入口采用 **0.1ms 确定性规则快路径 + LLM Structured Output** 瀑布式意图理解（9 类枚举意图），写操作与半成品草稿严格走 LLM 兜底；
   - 通过分阶段耗时 Trace（拆解 `intent_parse / model_decision / db_query / embedding / rag_fusion / final_generation`、`llm_calls` 与 `token_usage`）定位串行调用瓶颈，结合快慢路径分流、域外 0-LLM 拦截与 `asyncio` 异步并行，将单动作历史查询中位 TTFT 由 **8.75s 降至 17.7ms**。
2. **「确定性工作流 + 受约束 ReAct」读写分离混合编排**
   - **只读咨询侧**：通过原生 `bind_tools` 按需自主调度 3 个只读工具，`asyncio.gather` 同轮并行；配置 4 道代码级护栏（只读最小权限 + 服务端注入 `user_id`、2 轮/4 次硬预算、同轮与跨轮参数指纹去重、Pydantic 入参二次校验与超时降级）；
   - **写/改/软删侧**：强制走确定性 `StateGraph`，经 **Pydantic `@model_validator`** 跨字段硬校验、长词优先动作归一、缺参 SSE 下发「执练风」交互滑块表单，以及 LangGraph `interrupt()` 人机确认（新建确认卡 / 修改前后 Diff 对比卡 / 红色软删除确认卡），靠 `UNIQUE(user_id, draft_id)` 保证并发幂等落库，全库零物理 `DELETE`（统一采用 `is_deleted=1` 逻辑软删除）。
3. **长短期双库记忆与跨会话任务域治理**
   - `fitpilot_checkpoints.db`（LangGraph `AsyncSqliteSaver`）管理单会话断点、滑窗裁剪与 F5 恢复；
   - `fitpilot_workouts.db` 管理跨会话训练账本、个人档案、会话归属 `thread_owners`、链路日志 `agent_traces` 以及跨会话未完成任务索引 `pending_tasks`（跨自然日或超时 30min 自动切域防串台，并在进入助手时顶部全局提醒 + 一键补记）。
4. **36 专题加权 RRF 混合检索与 90 题消融调优**
   - 本地 36 个细粒度力量训练专题按章节分块并保留 `[来源：fitness_kb#章节]` 溯源，文档向量按内容 SHA256 本地磁盘增量缓存，上游 Embedding 异常透明降级 TF-IDF；
   - 通过自建 **50 题标准集 + 40 题高难对抗集**定位 `text-embedding-3-small (1536d)` 在中文细粒度健身词汇上的语义 Hubness，升级 **`text-embedding-3-large (3072d)` + 加权 RRF（`1.2:0.8, k=20`）+ 双阈值拒答门控**，高难 Top-1 由 **76.7% 升至 93.3%**（Hit@3 **100%**，MRR **0.9611**），标准集保持 **100%**。
5. **真 Token SSE 流式、HMAC 访客隔离与容器化部署**
   - `graph.astream(..., stream_mode=["updates", "messages"])` + `skip_stream` 标签与节点白名单彻底防止内部结构化 JSON 泄漏；
   - 服务端签发 HMAC-SHA256 `HttpOnly` Cookie 强制隔离多访客数据，防跨会话越权（403/404）；
   - 提供生产级 `Dockerfile` + `deploy/docker-compose.yml` + `deploy/nginx.conf`（SSE 关缓冲 `proxy_buffering off`、单 IP 限流、封堵 `/docs` 与 `/openapi.json`）。

---

## 实测数据汇总

### 1. RAG 36 专题 × 90 题三路消融对照（全程 `dense_fallback = 0`）

| 评测集与配置 | 检索策略 | 库内 Top-1 | 库内 Hit@3 | 库内 MRR | 近域库外门控检出 |
|---|---|---:|---:|---:|---:|
| **高难 40 题 · 优化前**<br/>`3-small (1536d)` + 1:1 RRF (`k=60`) | BM25 | 27/30 (90.0%) | 100.0% | 0.9500 | 0/10 |
|  | Dense (1536d) | 17/30 (56.7%) | 76.7% | 0.6722 | 0/10 |
|  | Hybrid (1:1 RRF) | 23/30 (76.7%) | 96.7% | 0.8444 | 0/10 |
| **高难 40 题 · v2.2 优化后**<br/>`3-large (3072d)` + 加权 RRF (`1.2:0.8, k=20`) | BM25 | 27/30 (90.0%) | 100.0% | 0.9500 | — |
|  | Dense (3072d) | 21/30 (70.0%) | 90.0% | 0.7944 | — |
|  | **Hybrid (加权 RRF)** | **28/30 (93.3%)** | **100.0%** | **0.9611** | **6/10 (60%)** |
| **标准 50 题 · v2.2 优化后** | BM25 / Dense / **Hybrid** | 95.2% / 90.5% / **100.0%** | 100% / 100% / **100%** | 0.9762 / 0.9484 / **1.0000** | 校准通过 |

### 2. 分阶段 Trace 驱动的延迟优化对比（同模型 5×3 基准）

| 场景 | 优化前中位 TTFT | 优化后中位 TTFT | 总耗时变化 | 说明 |
|---|---:|---:|---|---|
| **单动作历史查询** | 8,749.1 ms | **17.7 ms** | -98.6% | 规则快路径 0-LLM 直查 SQLite |
| **纯健身知识问答** | 10,131.2 ms | **8,576.9 ms** | -14.9% | 砍掉前置串行路由 LLM + 缓存 Embedding |
| **复合个性化建议** | 15,169.9 ms | 16,809.4 ms | **-9.9%** | 升级原生 `bind_tools` 跳过冗余工具（总耗时降，首字因新增决策轮略升） |

---

## 快速开始

### 1. 本地运行

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置环境变量（填入自己的 OpenAI 兼容 API Key）
cp .env.example .env

# 3. 启动服务
PYTHONPATH=src uvicorn fitpilot_app.main:app --host 127.0.0.1 --port 8080
```

打开浏览器访问 `http://127.0.0.1:8080` 即可体验（左下角可切换「开发者调试视图」实时查看原生工具调用、分阶段耗时、TTFT 与 RAG 溯源）。

### 2. Docker Compose 一键部署（含 Nginx SSE 反代与限流）

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
cd deploy
docker compose up -d --build
```

### 3. 运行自动化测试与评测

```bash
# 运行 13 项核心单元测试（隔离临时数据库，不消耗真实 LLM 额度）
PYTHONPATH=src pytest tests/ -v

# 运行 50 题标准 RAG 消融与 40 题高难对抗 RAG 消融（需配置 Embedding API Key）
PYTHONPATH=src python eval/run_rag_ablation.py
PYTHONPATH=src python eval/run_rag_hard_ablation.py
```

---

## 目录结构

```text
FitPilot/
├── src/fitpilot_app/
│   ├── main.py          # FastAPI 网关、SSE 双模流式推送、表单提交与看板 API
│   ├── graph.py         # LangGraph 状态机：任务域 TTL、二级路由、HITL 与受约束 ReAct
│   ├── schemas.py       # Pydantic 强校验模型、工具契约与长词优先动作归一
│   ├── tools.py         # 权限分级工具箱（只读咨询工具 vs 受控写/改/软删工具）
│   ├── rag.py           # BM25 + 3072d 向量加权 RRF 混合检索引擎与 SHA256 缓存
│   ├── storage.py       # SQLite 长期业务仓储（幂等约束、软删除迁移、pending_tasks）
│   ├── auth.py          # HMAC-SHA256 HttpOnly Cookie 多访客隔离
│   ├── config.py        # 环境变量配置
│   └── static/index.html# 单页现代 C 端对话工作台、滑块表单、看板与调试面板
├── data/fitness_kb.md   # 36 专题力量训练结构化知识库
├── tests/               # 13 项并发幂等、故障降级、越权隔离、软删与任务域单测
├── eval/                # 50 题标准集、40 题高难集、端到端回归与延迟基准脚本/报告
├── deploy/              # Docker Compose 与生产级 Nginx SSE 反代限流配置
├── docs/architecture.png# 五层系统总架构图
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## License

[MIT License](LICENSE)
