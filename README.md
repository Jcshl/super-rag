# 江苏三支一扶考题 Agent

基于 FastAPI + RAG 的历年真题与答案检索问答系统。每套考题放在 `data/exams/` 下的独立文件夹中，Agent 根据检索到的材料、题目与答案回答用户问题。

## 目录结构

```
super-rag/
├── app/
│   ├── main.py             # FastAPI 入口
│   ├── agent/              # 对话 Agent
│   └── rag/                # 文档加载、分块、向量检索
│       ├── exam_meta.py    # 考题元数据（年份、科目、文档类型）
│       └── ...
├── static/index.html       # 聊天页
├── data/
│   ├── exams/              # 考题资料（每集合一个子文件夹）
│   │   ├── 2024/
│   │   └── _template/      # meta.json 模板（不会被索引）
│   ├── models/             # 本地嵌入模型
│   └── chroma/             # 向量库（自动生成）
└── .env
```

## 快速开始

```bash
uv sync
uv run python scripts/download_embedding_model.py --mirror
copy .env.example .env
uv run super-rag
```

浏览器打开：http://127.0.0.1:8000

## 导入考题

1. 在 `data/exams/` 下新建文件夹，如 `2024`
2. 放入真题 PDF、答案等文件（详见 `data/exams/README.md`）
3. 重启服务，或在页面点击「重新索引该集合」

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 聊天页面 |
| GET | `/api/collections` | 考题集合列表 |
| POST | `/api/chat` | 对话（需 `collection_id`、`message`） |
| POST | `/api/collections/{id}/index` | 重建该集合索引 |
| POST | `/api/eval/run` | 运行 RAG 检索评测 |

## 检索评测

```bash
uv run rag-eval
uv run rag-eval --reindex
```

用例文件：`data/eval/test_cases.json`（导入真题后按 `collection_id` 补充）。

## 长材料检索（规划）

当前为通用切块 + 元数据透传框架，后续将支持：

- **Parent-Child 双层索引**：子块精准定位，父块保留完整上下文
- **材料-题目-答案关联**：通过 `material_id`、`parent_id` 元数据过滤
- **结构化 PDF 解析**：自动识别阅读材料与对应小题

元数据字段已预留：`year`、`subject`、`doc_type`、`material_id`、`question_no`、`parent_id`。

## 本地模型

```bash
uv run python scripts/download_embedding_model.py --mirror
uv run python scripts/download_rerank_model.py --mirror   # 可选
```

`.env` 中 `RERANK_ENABLED=false` 可关闭重排序；`PDF_OCR_ENABLED=false` 可关闭 PDF 图表 OCR。

## 说明

- 未配置 LLM API Key 时，系统仍可进行向量检索并返回相关片段。
- 配置 `SILICONFLOW_API_KEY` 或 `OPENAI_API_KEY` 后，由大模型基于检索结果生成回答。
