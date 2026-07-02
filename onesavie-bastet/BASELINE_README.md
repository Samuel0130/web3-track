# OneSavie Bastet Baseline

## 比赛提交格式（根据样例与CSV头确认）

- `Property`: 1 开始的行号
- `repo_path`: `test.csv` 里的仓库 ID
- `severity`: 漏洞严重性（如 `High` / `Medium`）
- `tag`: 漏洞主标签
- `subtag`: 漏洞子标签
- `description`: 漏洞描述文本

## Baseline 思路

- 使用 `train.csv` 统计最常见的 `(severity, tag, subtag)` 组合。
- 为每个组合选择训练集中最常见的 `description`。
- 对 `test.csv` 中每个 `repo_path` 分配预测条数，总计固定为 400 条。
- 生成可直接提交的 `submission_baseline.csv`。

## 运行方法

```bash
python build_baseline.py
```

可选参数：

```bash
python build_baseline.py --max_rows 400 --top_patterns 12
```

输出文件：

- `submission_baseline.csv`
