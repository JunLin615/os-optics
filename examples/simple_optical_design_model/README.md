# 简单光学设计模型示例

这个目录实现了一个可完整跑通的教学模型：为激光扩束器设计两片理想薄透镜。

- 设计变量：`x = [f1, f2, spacing]`，即两片透镜焦距和间距。
- 输入条件：`c = [入射高斯光束腰半径, 波长]`。
- 正向模型：小型 MLP 预测 `x, c -> [输出光束倍率, 发散角比]`。
- 训练标签：全部来自仓库内 OS Optics 的真实高斯光束/光线追迹引擎。
- 逆向设计：用训练好的正向模型做多起点优化，提出候选镜头；随后用真实引擎复核并做局部修正。

这与大型系统的思路一致：**条件编码 → 正向代理模型 → 生成/搜索候选 → 精确物理仿真复核**。区别只是这里的设计表示只有三个连续参数，模型也只有约 1.7 万个参数，因此几分钟内就能观察完整过程。

## 运行

```powershell
.\.venv\Scripts\python.exe .\examples\simple_optical_design_model\train_beam_expander.py
```

先快速试跑可加 `--quick`。默认会在 `output/` 生成：

- `report.json`：数据规模、验证误差、模型给出的设计、真实引擎指标；
- `surrogate_training.svg`：训练曲线以及代理模型预测与真实引擎的对比；
- `design_comparison.svg`：逆向设计目标、代理预测、引擎复核和引擎修正后的指标对比。

也可以指定需求：

```powershell
.\.venv\Scripts\python.exe .\examples\simple_optical_design_model\train_beam_expander.py `
  --target-magnification 4 --waist-mm 0.6 --wavelength-nm 532
```

## 模型结构

```text
[f1, f2, spacing, waist, wavelength]
                 │  物理特征展开为 8 维：
                 │  log(f1), log(f2), log(spacing), log(f1+f2),
                 │  log(f2/f1), 相对失焦, log(waist), log(wavelength)
                 │
        Linear 8→96 + tanh
                 │
        Linear 96→96 + tanh
                 │
        Linear 96→64 + tanh
                 │
        Linear 64→2
                 │
   [log(光束倍率), log(发散角比)]
```

输出取对数后再标准化，因为失焦设计的发散角可能比目标大很多，直接回归原始数值会让训练被极值主导。输入中的焦距比和相对失焦量则让网络更容易学习扩束器的基本规律。

逆向搜索没有被训练成一个黑盒映射：同一目标倍率可以对应多组焦距和间距。这里用代理模型评价大量候选，再用精确引擎确认最优候选，因此同时保留了“快速筛选”和“物理可信”。

## 复现默认结果

示例由 [@boysye 在 #229 中贡献](https://github.com/JunLin615/os-optics/pull/229)。在仓库根目录安装锁定版本后运行：

```sh
uv sync --locked
OPENBLAS_NUM_THREADS=1 uv run --no-sync python examples/simple_optical_design_model/train_beam_expander.py
```

默认随机种子为 2026。报告记录 NumPy 和 SciPy 版本。不同 BLAS 实现和并行归约顺序可能改变搜索路径和最终焦距。
复核时请查看 `final_design.engine_metrics`，将输出面（第二片透镜后 500 mm）光束半径比与 2 比较，将远场半发散角比与 0.5 比较。默认示例两项相对误差都应小于 0.1%。这一标准仅用于默认教学案例。
`--quick` 默认写入 `output_quick/`，显式指定的 `--output-dir` 优先。
