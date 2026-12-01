# Tasks

## 1. 固定实施基线

- [ ] 1.1 记录本 PR 实施时的上游 `main` SHA、Python 版本和锁定环境。按[设计里的两个问题](design.md#context)记录基线阅读路径，并运行区间、光栅和 GRIN 的专题测试。把实际命令、结果及已有失败写入 PR，供后续在相同条件下比较。

## 2. 解除区间计算的反向导入

- [ ] 2.1 迁移设计列出的四个批量或区间函数及自由曲面的标量函数，更新两个调用模块和相应注释。验证 `lower_share.py` 与共享数值模块均无需从 `tracer.py` 导入，在全新 Python 进程中分别从 `lower_share` 和 `tracer` 开始导入都成功。
- [ ] 2.2 运行 `uv run --no-sync pytest -q tests/test_tracer_batch_shares.py`。核对插桩仍截获真实追迹中 `_meeting_share`、`_sag_region_share` 的调用，且 `float.hex()` 数值与既有固定值逐项相等。

## 3. 集中光栅级次功率规则

- [ ] 3.1 将级次份额、效率表解释和功率结果字段的组装移入 `rays/grating_orders.py`，从实际分支和报告入口调用。运行 `uv run --no-sync pytest -q tests/test_diffraction_grating.py`。2 mW 入射时，给出 20% 和 70% 非偏振平均效率的两个级次均报告未知功率，上界分别是 0.8 mW 和 2 mW。缺失效率的用例只对父光束记一次账。
- [ ] 3.2 核对 `Tracer` 中发出诊断、处理队列和写结果的顺序，以及 `SampleTracer`、`GhostTracer` 的实例分派和 `trace_probes` 的现有调用路径。运行 `uv run --no-sync pytest -q tests/test_sampled_sources.py tests/test_ghosts.py tests/test_trace_regression_fixtures.py tests/test_gradient_index_axial_faces.py`，确认采样、鬼像、探测预算及曲面端面用例通过。

## 4. 验收科学结果与开发路径

- [ ] 4.1 把新模块纳入对应的确定性算术检查，核对 `power_scope` 审计覆盖实际赋值位置。运行 `uv run --no-sync pytest -q tests/test_runtime_identical_arithmetic.py tests/test_containment_register.py tests/test_fixtures_cli_freeze.py`，沿用现有快照、数值容差及引擎身份字段规则。
- [ ] 4.2 在基线提交和实现提交上使用相同的输入、光学材料目录版本及锁定依赖，比较路径、事件顺序、功率账本、科学输出及 `manifest.trace_hash`，至少包含已有的 `tests/fixtures/requests/trace_grating_orders.json`。按[贡献指南](../../../CONTRIBUTING.md)运行 `uv run --no-sync pytest -m pyodide tests/test_packaging_and_pyodide.py`，记录两个提交的 SHA、跨运行时对照结果和任何差异。
- [ ] 4.3 在 `docs/engine/DEVELOPMENT.md` 更新测试和实现入口，运行 `python scripts/check_docs.py`。让新会话只带一个测试、一个入口和共享状态说明，分别解释设计中的光栅上界和 GRIN 端面。把实际阅读与拟编辑的文件和符号、两项任务的交集、仍需协调的共享状态写进同一 PR，与基线逐项比较后再判断 #93 是否完成。
