## Context

`Tracer.run → _drain → _trace → _interact` 决定哪个光包在何时到达哪个表面。采样、成像和鬼像追迹复用同一循环，并覆写其中一些决定。移动一次队列预留、观察回调或功率记账，就可能改变预算截断时的结果。

## Decisions

- `packet.py` 拥有光包的可变状态和分叉复制语义。`records.py` 拥有输入、到达、功率流、输出记录和观察者契约。
- `propagation/straight.py` 拥有直线段与遮挡视图。`propagation/grin.py` 拥有进入梯度介质后的完整传播步骤，调用已有的 `gradient.py` 数学模型。
- `footprint/{bounds,clipping,obstruction,pupil_cells}.py` 分别处理足迹范围、裁光、中心遮挡和瞳面采样单元。`observations.py` 采样虚拟平面并构造到达记录。
- `interactions/{interfaces,thin_elements,transmission,crystal,second_harmonic,grating,modulator}.py` 分别拥有各类元件的光包状态更新。光栅交互使用同一份额来创建子光包并生成报告。调制器交互根据 LCOS 的相位图案或 DMD 的微镜状态生成反射光束，复用 `optics/modulator.py` 的器件运算。相位匹配和传播数学继续使用原物理模型。
- 可独立计算的函数接收所需数值和配置。需要运行状态的组件共享相应的物理数据，通过显式操作申请子光包、入队、结算和发出事件。创建各领域组件时绑定现有子类的覆写。光栅的每个子包仍依次申请、更新、入队，GRIN 到达端面时立即进入同一套交互分派。
- 核心文件预期约 1,100–1,500 行、45–55 个方法。在 PR 中记录实测值，以及分别修改光栅和 GRIN 时的入口。

## Verification

对照同一环境里最新基线和分支的全部固定请求、原始有序事件、追迹哈希与功率账本。运行原生测试、真实 Pyodide 及维护者的算术和功率范围检查。跨源码比较只归一化构建身份和引用它的文件摘要。更新针对实际实现位置的插桩和文档索引。
