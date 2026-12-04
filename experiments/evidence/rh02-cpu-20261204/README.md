# RH02 CPU 基础轮 | 2026-12-04

结论：**EXP-000 正确性通过。EXP-001 做完，但没有得到足够的留出集可学性证据。** 没有启动 EXP-002，不做 ABAB 与 AABB 的优劣结论。0 GPU / 0 Colab CU。

## 证据

| 检查 | 结果 |
|---|---|
| NumPy 参考链路 | 3,072 个标签与独立仿射求值一致，含 128 对留出换序样本；跨集合完全重复输入为 0 |
| PyTorch r=1 | 两条路径均为 AB；同权重输出、参数梯度最大绝对差均为 0 |
| PyTorch r=2 / r=4 | 实际调用 ABAB / AABB；ABABABAB / AAAABBBB，等参数、等调用次数 |
| M01 64 条反复训练阳性对照 | 训练样本准确率 0% → 100%，loss 4.7136 → 0.0175，只证明训练链路能拟合 |
| M01 完整 T01 短程序探索 | 训练探针 loss 4.7514 → 3.5253；验证集 loss 4.7537 → 5.1890 |
| 独立同分布留出 | 15/1,024（1.46%）；训练集多数类基线 17/1,024（1.66%），均匀猜测期望 1/97（1.03%） |
| EXP-001 数据校验 | 9,728 个 oracle 交叉一致，三个集合输入哈希无交集 |

独立留出只在固定 1,200 步完成后打分。训练数据 8,192 条，dev 512 条，ID 1,024 条，长度 2–8 步，单种子 11，M01 有 116,961 参数。EXP-001 含阳性对照在 CPU 实测约 13.8 秒，未计依赖安装。随附 JSON 包含逐长度结果、数据指纹、配置/脚本指纹和原始曲线。正式 9–16 步 OOD 数据没有生成或查看；上面 EXP-000 的长程序属于独立诊断冒烟集，不使用它选模型。

当前配置最像是**能拟合但不泛化**。不能由此判断 M01 在更合理的任务设置下不可学。建议下一轮先对同一基线做固定两步、按算子组合分层的诊断，用新的独立留出数据，逐步从 ADD/SUB 加回 MUL，待清楚看到短程序泛化后再花 GPU。诊断不是对原 EXP-001 的追溯性改门槛，也不是对 9–16 步主终点的替代。

## 复跑

在 Linux / Python 3.12，NumPy 2.3.5 / PyTorch 2.15.0+cpu；从仓库根目录执行，选择未存在的输出文件：

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m h5mesh run configs/experiments/exp000.json --output /tmp/h5-exp000-reference.json
python -m scripts.rh02_exp000_gate > /tmp/h5-exp000-pytorch.json
python -m scripts.rh02_cpu_smoke configs/experiments/exp001-cpu-smoke.json /tmp/h5-exp001-m01.json
```
