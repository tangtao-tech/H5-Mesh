# H5-Mesh

可复现的循环 Transformer 结构研究仓库。V0 先隔离比较全局循环 `ABAB` 与逐块循环 `AABB`，不把路由、异构算子或动态深度混入首轮比较。

## CPU 快速验证

需要 Python 3.11 或 3.12。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m h5mesh plan configs/experiments/exp000.json
python -m h5mesh run configs/experiments/exp000.json --output results/exp000.json
python -m unittest discover -s tests -v
```

PyTorch 模型入口：按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 为目标设备安装 PyTorch，然后重跑测试。上面的参考预检不需要 PyTorch 或 GPU。参考预检不是训练结果，也不替代项目模型上的 PyTorch 门禁。

## 目录

| 路径 | 内容 |
|---|---|
| `h5mesh/architectures`、`registry`、`compiler` | 五级结构边界、模型注册、固定调用计划 |
| `h5mesh/datasets`、`evaluator` | T01/T07 合成任务、标签、换序成对评分 |
| `h5mesh/trainer`、`scheduler` | 训练产物接口、运行预算守卫 |
| `h5mesh/research`、`search` | RH02 参考预检与后续搜索边界 |
| `configs/{models,tasks,registry,experiments}` | 可审计配置和研究协议 |
| `experiments/`、`results/`、`scripts/` | 实验索引、结果目录、复现脚本 |
| `docs/`、`tests/` | 设计边界和验证 |

当前可运行的是 **EXP-000 CPU 参考预检**。EXP-001/002 是计划，不会从 CLI 启动训练。PyTorch 正式训练器、多种子 GPU 对照、断点恢复和自动架构搜索不在本次骨架范围内。仓库公开，不提交私有文档、凭据、模型权重或完整数据集。开源许可待仓库所有者选定。
