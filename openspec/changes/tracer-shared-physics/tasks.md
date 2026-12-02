# Tasks

## 1. 基线证据

- [x] 1.1 固定 base SHA、测试依赖、catalog 和 #64 harness SHA。先跑 base 的 fixtures、契约冻结、完整运行和 Pyodide 回归，保存同输入的科学文件、哈希与完整性结果。对照 design 的调用点表留存 base 公式搜索结果。

## 2. 直线段传播

- [x] 2.1 提取有类型的纯计算并迁移 `_trace`、`_sample`、`_cursor`、`_to_cursor`、`_obstruct` 等表内调用。通过位级单测验证单行、多行、形状、掩码、零长、Gaussian 及吸收。把 GRIN 原有弧长的体损接到相同消光计算，并跑现有 GRIN 回归。
- [x] 2.2 验证独立采样、同位采样、含吸收的终止、返回、预算收尾和中心遮挡。按用例确认恢复状态、`leg_t`、记录顺序、体损次数与 base 一致。用 `git grep` 和实际入口测试确认表内适用调用都收敛。

## 3. 各向同性界面

- [x] 3.1 在追迹与名义路由间共用 Snell/TIR、Fresnel、镀膜幅相和 Jones 计算。用单测验证标量/逐行索引、shape/dtype、临界值和两侧、混合 TIR 与裸/镀膜；用近临界告警、镀膜适用性、GRIN 端面、晶体和路由测试验证调用策略。
- [x] 3.2 让跟随、chief 记账和 probe 延后求值都用同一反射候选计算。验证 chief 精确功率、未用 pupil 不展开、ghost/分支预算及谱系结果。按 design 的搜索核销重复组合及保留的特殊模型。

## 4. 跨运行验收

- [x] 4.1 运行完整 native、install 和真实 Pyodide 套件。比对 base/head 的科学字节、`trace_hash` 和 `result_hash`，逐项验证构建身份和已知派生摘要。保留已提交 fixtures 与契约冻结内容。
- [x] 4.2 按 design 的固定 harness 命令生成同机 base/head JSON 和 Markdown。逐行验证四个 fixture 的 `complete` 和 `readings` 均满足 #62 的 +2% 判据，保存三个提交 SHA、环境、原始测量及八行 gate 结果。

## 5. 直线段候选距离复用

- [x] 5.1 复用同一直线段的原始候选距离。核对斜面采样、步数限额、反射后重新求交和自由曲面收敛统计。
- [x] 5.2 对照 `main` 的 `0dd897b` 与包含公式复用和交点缓存的 `2d1dde3`，核对 CPython/Pyodide 科学产物并通过八项 +2% 性能门槛。
