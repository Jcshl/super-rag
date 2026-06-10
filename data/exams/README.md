# 考题资料目录

每个子文件夹代表一个「考题集合」（通常按年份或「年份-科目」命名）。

## 快速导入

1. 新建文件夹，例如 `2024` 或 `2024-综合知识`
2. 放入 `.pdf`、`.txt`、`.md` 等真题与答案文件
3. （可选）添加 `meta.json` 标注元数据
4. 启动服务或在页面点击「重新索引该集合」

### PDF 内容较杂时：先提取再手改

原始 PDF 常有页眉、广告、排版噪声，建议用脚本提取为 **Markdown** 后手动删改，再交给 RAG 索引：

```bash
# 交互式：选择 PDF、指定页码、保存为 .md
uv run python scripts/extract_pdf.py

# 命令行：提取第 1-15 页
uv run python scripts/extract_pdf.py --pdf data/exams/2024/试题.pdf --pages 1-15

# 仅文字层、不做 OCR（更快）
uv run python scripts/extract_pdf.py --pdf 试题.pdf --pages 3,5,7-10 --no-ocr
```

输出 `.md` 带 YAML 头（来源 PDF、页码范围），正文可按 `## 材料一`、`## 第1题` 自行整理。

## meta.json 示例

```json
{
  "year": "2024",
  "subject": "综合知识",
  "region": "江苏",
  "exam_type": "三支一扶",
  "description": "2024年江苏三支一扶综合知识真题"
}
```

未提供 `meta.json` 时，系统会尝试从文件夹名推断年份（如 `2024`）。

## 文件命名建议

| 类型 | 命名示例 |
|------|----------|
| 试题 | `综合知识_试题.pdf` |
| 答案 | `综合知识_答案.pdf` |
| 材料 | `阅读材料1.pdf` |

系统会根据文件名关键词粗推断 `doc_type`（material / question / answer）。  
后续将实现结构化解析（材料-题目-答案关联、Parent-Child 切块）。

## 模板

参考 `_template/meta.json` 复制使用。以 `_` 开头的文件夹不会被索引。
