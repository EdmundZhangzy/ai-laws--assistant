# AI法律助手 — RAGFlow与MongoDB模块设计与开发报告

---

## 一、模块概述

本人在项目中负责**RAGFlow 法律知识库**和**MongoDB 数据管理**两大模块的设计与开发。RAGFlow 模块承担法律文档的向量化存储与语义检索，为 AI 对话提供真实法条依据；MongoDB 模块承担全部业务数据的持久化存储，涵盖用户、会话、消息、法条引用、案件、分析报告、审计日志等 8 个数据集合。两个模块共同构成项目的"数据底座"——RAGFlow 提供检索能力，MongoDB 提供存储能力，上层 AI 对话、案件管理、历史记录等功能均依赖这两个模块。

---

## 二、RAGFlow 法律知识库模块

### 2.1 模块架构设计

```
┌─────────────────────────────────────────────────────────┐
│                    RAGFlow v0.26.4                       │
├──────────┬──────────┬──────────┬──────────┬─────────────┤
│  MySQL   │    ES    │  Valkey  │  MinIO   │  ragflow-   │
│  8.0.39  │  8.11.3  │    8     │ (对象)    │  server     │
│ (元数据)  │ (向量索引) │ (缓存)   │ (文件)    │  (核心)     │
└──────────┴──────────┴──────────┴──────────┴─────────────┘
                              ↑
                    7 个独立 Dataset
        ┌──────────┬──────────┬──────────┬──────────┐
        │  综合     │ 婚姻家庭  │ 劳动纠纷  │ 合同纠纷  │
        │ ~1663份  │  100+    │  100+    │  100+    │
        ├──────────┼──────────┼──────────┼──────────┤
        │ 交通事故  │ 房产纠纷  │ 消费维权  │          │
        │  100+    │  100+    │  100+    │          │
        └──────────┴──────────┴──────────┴──────────┘
```

### 2.2 知识库设计决策

**为什么拆分为 7 个独立 Dataset 而非单一库？**

单一库虽然检索逻辑简单，但在法律场景下有致命缺陷：用户问"离婚财产怎么分"时，单一库会返回劳动法、交通法的无关条款，污染 AI 的回答上下文。拆分为 7 个独立 Dataset 后，用户选择"婚姻家庭"场景时只在对应库检索，精准度大幅提升。

**为什么保留一个"综合"库？**

宪法、刑法、行政法等通用法律不宜归入任一专业领域。综合库存储 1663 份通用法律文档，当用户选择"综合"模式时，系统并发检索全部 7 个库后合并去重，取 Top-5 最相关结果。

### 2.3 核心类设计

**RAGFlowClient（ragflow_client.py）**

封装 RAGFlow SDK 的所有交互操作，提供异步接口供上层调用：

| 方法 | 功能 | 实现细节 |
|------|------|---------|
| `search(query, dataset_id, top_k)` | 向量语义检索 | 调用 SDK `rag.retrieve()` → 相似度阈值过滤(0.3) → 文档名缓存匹配 → 标准化输出 |
| `list_documents(dataset_id, page, page_size)` | 分页获取文档列表 | 调用 SDK 同步方法 → `asyncio.to_thread()` 线程池包装 → HTTP API fallback 获取真实 chunk_count |
| `get_document_chunks(doc_id, dataset_id)` | 获取文档全部 chunk | 直接调用 RAGFlow REST API 分页获取（每页 50 条） |
| `list_all_datasets_documents()` | 聚合 7 库全部文档 | 遍历 7 个 Dataset ID → 循环分页 → 按 name+id 去重合并 |

**RAGFlowRetriever（langchain_retriever.py）**

继承 LangChain 标准 `BaseRetriever`，将 RAGFlow 检索结果统一转换为 `Document(page_content, metadata)` 格式，使检索结果可直接注入 LangChain Prompt Template，实现 Retriever→Prompt→LLM 的标准 RAG 链路。

### 2.4 检索链路设计

```
用户提问 "离婚财产怎么分"
   │
   ▼
场景路由 (CATEGORY_DATASET_MAP)
   │  category="marriage" → dataset_id="350004b8..."
   ▼
RAGFlowRetriever._aget_relevant_documents(query, dataset_id)
   │
   ▼
RAGFlowClient.search(dataset_id, top_k=5)
   ├── _ensure_doc_names(dataset_id)  // 文档名缓存预热
   ├── rag.retrieve(question, dataset_ids, top_k)
   │     └── ES dense_vector 余弦相似度检索
   ├── 相似度阈值过滤 (similarity < 0.3 → 丢弃)
   ├── doc_id → law_name 缓存匹配
   └── 标准化输出 [{law_name, article_num, law_text, relevance}]
   │
   ▼
LangChain Document 转换 → format_docs() → Prompt 注入 → LLM 生成
```

**综合模式跨库检索（并发优化后）**：

```python
all_ids = [6个专业库] + [原始综合库]  # 共7个

async def _search_one(ds_id):
    return await asyncio.wait_for(
        retriever._aget_relevant_documents(query, dataset_id=ds_id),
        timeout=8.0
    )

results_list = await asyncio.gather(*[_search_one(ds_id) for ds_id in all_ids])

# 合并、按 relevance 降序排序、content[:80] 去重、取 Top-5
```

### 2.5 文档名缓存机制

RAGFlow SDK 返回的检索结果中 `chunk.document_name` 字段经常为空，导致前端法条卡片显示"未知法律"。本模块设计了一套按数据集独立缓存文档名映射的机制：

- **缓存结构**：`{dataset_id: True, doc_id: "法律名称", ...}`，一个 dict 同时存储标记位和映射
- **加载时机**：首次检索某数据集时触发，分页遍历该数据集全部文档
- **名称清洗**：去除路径前缀（`/` 分割取最后一段）→ 去除文件后缀（`.docx`）→ 去除日期后缀（正则 `_\d{8}$`）
- **独立标记**：`if dataset_id in self._doc_name_cache: return` 确保每个数据集只加载一次

### 2.6 关键问题与解决

| 问题 | 根因 | 解决方案 |
|------|------|---------|
| 综合模式漏搜宪法等通用法律 | 检索循环仅遍历 6 个专业库 ID | 追加原始综合库 `e2d5546a...` |
| 综合库 1663 份文档全部 UNSTART | 文档上传后未触发 RAGFlow 解析 | HTTP API 批量调用 `POST /chunks` |
| 法条名称显示"未知法律" | 缓存用全局布尔判断，跨库后跳过加载 | 改为按 `dataset_id` 独立索引 |
| `list_documents()` 返回 0 条 | SDK 同步方法在 async 中不兼容 | `asyncio.to_thread()` 线程池包装 |
| 知识库页面 `chunk_count` 为 0 | SDK 对 UNSTART 文档固定返回 0 | HTTP API fallback 获取真实值 |
| 文档详情页 404 | 跨库查找逻辑不完善，UNSTART 库直接抛异常 | 两层 fallback 机制 |

---

## 三、MongoDB 数据管理模块

### 3.1 数据模型设计

基于 MongoDB 文档型数据库的特性，设计了 8 个集合覆盖全部业务数据需求：

```
┌─────────────────────────────────────────────────────────────┐
│                      MongoDB (ai_law)                        │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│  users   │sessions  │messages  │law_refs  │     cases      │
│ 用户信息  │ 会话列表  │ 聊天消息  │ 法条引用  │   案件信息      │
├──────────┼──────────┼──────────┼──────────┼────────────────┤
│ 用户名    │ 标题     │ 角色     │ 法条名    │  标题/类型/状态  │
│ 密码哈希  │ 分类     │ 内容     │ 条款号    │  胜诉率/当事人   │
│ 昵称     │ AI摘要   │ Token   │ 法条原文  │  标签/法院层级  │
│ 隐私设置  │ 消息数   │ 时间     │ 相关度    │  创建/更新时间  │
├──────────┴──────────┴──────────┴──────────┼────────────────┤
│         case_documents       │ case_analyses │ audit_logs  │
│         案件文档              │  案件分析报告  │  审计日志    │
├──────────────────────────────┼───────────────┼──────────────┤
│  文件名/路径/类别/上传时间     │ 分析类型/内容  │ 操作/目标/IP  │
│  file_path(磁盘路径)          │ (JSON结构化)  │ 时间戳        │
└──────────────────────────────┴───────────────┴──────────────┘
```

### 3.2 集合间关联设计

```
sessions ──1:N──→ messages ──1:N──→ law_refs
    │
    └── summary 字段（会话摘要）

cases ──1:N──→ case_documents（案件文档）
    │
    └──1:N──→ case_analyses（分析报告）
```

- **会话→消息→法条**：一次对话对应一个 session，多条 message，每条 AI 回复可引用多条 law_ref
- **案件→文档→分析**：一个案件可上传多份文档，多次分析结果以数组形式追加
- **用户密码安全**：`password_hash` 字段存储 bcrypt 单向哈希结果，登录时用 `bcrypt.verify()` 比对，原文永不存在数据库中

### 3.3 核心数据流

**聊天消息流**：

```
用户发消息
  → messages.insert_one({role:"user", content, ...})
  → sessions.update_one({$inc:{msg_count:1}})
  → RAGFlow 检索 → LLM 生成
  → messages.insert_one({role:"assistant", content, ...})
  → law_refs.insert_many([{law_name, article_num, law_text, relevance}, ...])
  → (后台) SummaryService → sessions.update_one({summary:"..."})
```

**案件分析流**：

```
用户上传文件
  → 文件存磁盘 /app/uploads/{uuid}.docx
  → case_documents.insert_one({name, file_path, doc_category, ...})
  → 触发 AI 分析
    → 读取 file_path → parse_file() 解析文本内容
    → DeepSeek LLM 生成结构化分析报告 (JSON)
    → case_analyses.insert_one({analysis_type, content:{...}})
    → cases.update_one({status:"已分析", win_rate:65})
```

**批量操作**：

```
用户点击"清除全部历史记录"
  → DELETE /sessions/clear-all
  → sessions.update_many({user_id, status:1}, {$set:{status:0}})
  → 返回删除数量
```

### 3.4 异步驱动集成

使用 Motor（`AsyncIOMotorClient`）作为 MongoDB 异步驱动，与 FastAPI 的 `async/await` 模式无缝配合。所有数据库操作均为非阻塞，确保高并发场景下不阻塞事件循环。

### 3.5 关键问题与解决

| 问题 | 根因 | 解决方案 |
|------|------|---------|
| 知识库检索全部失败 | docker-compose `${RAGFLOW_DATASET_ID:-}` 取空 | 创建 `.env` 文件，填入所有环境变量 |
| AI 分析报告永远"文件信息不足" | `case_documents.file_path` 字段为空 | upload 接口中直接 update_one 补写路径 |
| 历史详情页总结区域空白 | `get_detail()` 返回 dict 漏了 `summary` 字段 | 补全 summary 和 created_at |
| Summary API 全部 404 | `main.py` 未注册 SummaryService | 补充 import/实例/路由/创建顺序 |
| 容器重建后上传文件丢失 | uploads 目录未挂载 Volume | `./backend/uploads:/app/uploads` |
| 清除历史按钮无反应 | 前端 mock 占位，后端 API 已实现未对接 | 接入 `DELETE /sessions/clear-all` |
| 密码安全 | 明文存储风险 | bcrypt 单向哈希，不可逆 |

---

## 四、两个模块的协作关系

RAGFlow 和 MongoDB 在项目中各司其职、相互配合：

```
用户提问
   │
   ├──→ MongoDB: 保存用户消息 (messages.insert)
   │
   ├──→ RAGFlow: 检索法条 (search → ES 向量检索)
   │         │
   │         └──→ MongoDB: 文档名缓存已持久化 (_doc_name_cache)
   │
   ├──→ DeepSeek: 法条 + 问题 → 生成回答
   │
   └──→ MongoDB: 保存 AI 回复 + 法条引用 (messages.insert + law_refs.insert_many)
              │
              └──→ MongoDB: 会话摘要 (sessions.update → summary 字段)
```

**分工总结**：RAGFlow 是检索引擎，负责"找到什么"；MongoDB 是数据仓库，负责"记住什么"。两者通过 Python 服务层串联，共同支撑 AI 对话、案件管理、历史记录、知识库浏览等全部业务功能。

---

## 五、模块统计

| 指标 | RAGFlow | MongoDB |
|------|---------|---------|
| 部署规模 | 5 容器集群 | 1 容器 |
| 知识库/集合数 | 7 Dataset | 8 Collection |
| 数据总量 | 2500+ 文档 / 90000+ chunk | 累计数千条记录 |
| 核心代码文件 | 3 个 (ragflow_client, langchain_retriever, knowledge_service) | 7 个 (各 service + database.py + config.py) |
| 关键优化 | 并发检索(2s→0.5s)、文档名缓存、相似度阈值过滤 | bcrypt 哈希、复合索引、异步驱动、Volume 持久化 |
| 解决的 P0 问题 | 未知法律、UNSTART 解析、chunk_count=0 | file_path 缺失、summary 字段遗漏、.env 缺失 |
