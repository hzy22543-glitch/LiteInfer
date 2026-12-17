# 实验一 · 数据与复核

2026-12-18 在独立目录执行 [full](../scripts/reproduce.sh) 后，从本轮原始张量重新计算表格。模型标识、权重摘要和环境见[项目首页](../README.md)。保留全部小型对照结果，原始 BF16、FP32 文件可在本机重新生成。

| 结果 | 内容 |
|---|---|
| [输入清单](data/inputs.json) | 默认提示词、续写 ID、14 个检查点的文件名及形状、扩展序列的精确 ID |
| [单层数据](data/layer.csv) | 3 种数值配置 × 4 步 × 14 个检查点，共 168 行 |
| [生成数据](data/generation.csv) | 回放 4 步、贪心生成 4 步、5+1 对全量 6，共 9 行 |
| [扩展数据](data/smoke.csv) | 6 次全量对参考、5 次增量对参考、5 次增量对全量，共 16 行 |
| [算子日志](operators.txt) | 权重读行负例、RMSNorm、Q/K/V、RoPE、KV、注意力、残差和 FFN |
| [单层日志](layer.txt) · [生成日志](generation.txt) · [扩展日志](smoke.txt) | 标准输出与诊断信息。绝对运行目录替换为 `$RUN`，省略模型加载进度条 |

## 如何阅读

- `pair` 的形式为 `actual_vs_reference`。例如 `incremental_vs_full` 使用全量重算作为分母侧，`ref_*` 此时表示全量结果。
- `n` 为元素数，`different` 为比较后不完全相等的元素数。`max_abs` 与 `rel_l2` 分别表示最大绝对误差与相对 L2 误差，定义见[报告](../docs/report.md)。
- `score1`、`score2` 是原始 logits，`margin` 是分差。`tied_top1` 保留全部最高分 ID，多项以竖线分隔。排序稳定，同分时小 ID 在前。
- `base` 与 `bias` 是观测组，单层数值回归针对 `aligned`。算子日志中 `expected 1` 表示特意提供的错误输入按预期被拒绝。

## 复核

运行 `python scripts/summarize.py "$RUN" "$RUN/new-tables"`，指定一个新的输出目录。相同环境下可用 `diff -ru results/data "$RUN/new-tables"` 查看差异。不同软硬件环境可能改变浮点结果，需结合[实验判定条件](../docs/report.md)解读。
