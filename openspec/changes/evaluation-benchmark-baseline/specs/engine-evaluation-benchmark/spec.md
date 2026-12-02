# Engine 评估 benchmark 规格增量

## Purpose

让 Engine 维护者能在同一台机器上复现版本间的性能差异，验证完整评估的停止响应，并按提交查阅 main 的历史测速报告。

## ADDED Requirements

### Requirement: 同条件下交错测量两个 Engine 版本

`--compare BASE_PYTHON` SHALL 使用当前命令的 Python 和指定的基线 Python，在同机上串行执行三对独立子进程。两边 SHALL 使用同一 harness、同一批样例、相同评估参数、会话生命周期及计时边界，并校验运行环境与求解预算可比性。

#### Scenario: 使用同一批样例对照两个版本
- **WHEN** 维护者准备两个安装了指定 Engine 的独立环境并运行对照
- **THEN** benchmark 按 base/head、head/base、base/head 顺序启动六个新进程
- **AND** 报告记录进程顺序、两边实际加载的 Engine build、Python 和依赖、样例摘要、评估参数、每对结果及可比性

#### Scenario: 对照条件不一致或测量不完整
- **WHEN** 进程失败或超时、受检行缺失、时长无效、依赖版本或有效预算不一致，或受检行的执行结果或预算耗尽阶段不一致
- **THEN** 命令以非零状态结束并给出无效原因
- **AND** 无效的对照不产生性能通过结论

### Requirement: 按单个受检项判定性能回归

对照报告 SHALL 将每个样例的 `complete` 和 `readings` 分别标为受检项。每对以该行重复测量的中位数计算 head／base。任何同一受检项三对中至少两对的原始比值严格大于 1.10 时，命令 SHALL 输出报告并以非零状态结束。

#### Scenario: 两次超出门槛
- **WHEN** 同一行三对得到 1.12、1.01、1.11，其他行均通过
- **THEN** 该行判为回归且命令退出非零
- **AND** 若指定 `--json` 或 `--markdown`，相应报告已经写出

#### Scenario: 单次抖动、不同受检项和临界值
- **WHEN** 同一行的比值为 1.18、1.10、1.02 且其他行各自最多超线一次
- **THEN** 命令在对照有效时退出 0
- **AND** 报告列出每项三对原始耗时及比值，允许 #62 独立应用 +2% 验收标准

#### Scenario: 输出阶段和诊断行
- **WHEN** 对照结果包含两版评估阶段时长或 `run_optical_project` 耗时
- **THEN** 报告列出阶段的 head/base 时长和差值，并标明单侧缺席的阶段
- **AND** `run_optical_project` 和阶段行均标为诊断项，允许它们的耗时比超出 1.10

### Requirement: 完整评估的逐阶段停止延迟

`--exercise-stops` SHALL 用完整的 Engine 本地 JSON API 评估覆盖所有登记阶段。每次评估只请求一次停止，报告从请求发出到收到 `RUN_STOPPED` 的单调时钟耗时，以及样例、请求阶段、触发位置和实际停止阶段。阶段内检查点和阶段入口 SHALL 采用可辨识的标记。

#### Scenario: 有效的调用方停止
- **WHEN** benchmark 针对一个阶段发出停止请求并收到 API 响应
- **THEN** 仅在错误码为 `RUN_STOPPED`、原因是 `CALLER` 且执行结果为 `CANCELLED` 时记录该次停止延迟
- **AND** 响应不包含已完成的 run 文件，报告记录实际停止阶段以显示请求被接收的位置

#### Scenario: 短阶段的入口停止
- **WHEN** 样例在目标阶段没有阶段内检查点
- **THEN** 在该阶段入口的真实取消检查前发出请求
- **AND** 报告标为入口测量，避免将该延迟解释为执行期间的响应时间

#### Scenario: 缺失覆盖或未收到停止
- **WHEN** 所有停止样例均未触及某个登记阶段，或尝试完成、超时、得到其他错误或由资源限制停止
- **THEN** 报告标出未测到的阶段和原因，命令以非零状态结束

### Requirement: 按实际提交保存定时完整测速

独立的 GitHub Actions workflow SHALL 仅由定时事件启动完整测速，在 job 开始时选取并固定当时的 main，按实际 checkout 的完整 SHA 上传 JSON。报告 SHALL 包含 Engine 标识、环境和样例信息、完整 benchmark 各组结果及逐阶段停止结果。

#### Scenario: 取得首份基线和后续报告
- **WHEN** workflow 合入 main 后首次定时测速成功
- **THEN** 维护者可通过 Actions 下载并核对首份基线的 run ID、完整提交 SHA 和 JSON
- **AND** 后续成功定时运行也可按实测 SHA 找到对应报告

#### Scenario: 排队期间 main 前进
- **WHEN** 定时事件产生后 main 移动到新提交，随后测速 job 开始
- **THEN** 报告内容、JSON 文件名和 artifact 名与实际测量的 checkout SHA 一致

#### Scenario: 日常 CI 和性能 PR
- **WHEN** 开启或更新 PR，或提交推送到 main
- **THEN** 完整测速保持由定时事件触发，正常 CI 可以继续跑小样例功能测试
- **AND** 性能 PR 作者可手动对当前提交和所选基线提交运行 `--compare`

### Requirement: 每个 PR 的合并前性能检查

CI SHALL 对每个 PR 在同一 runner 比较 GitHub 试合并提交和它的基准提交。必过检查 SHALL 展示两个实测 SHA、分项耗时、变化比例及阶段差异，性能回归或无效对照 SHALL 使检查失败。

#### Scenario: 在合并前查看性能影响
- **WHEN** PR 打开、重新打开或更新提交
- **THEN** CI 运行轻量对照，将实际基线和试合并 SHA、受检标记与耗时变化写入可从 PR Checks 打开的运行摘要

#### Scenario: 性能超线或对照无效
- **WHEN** 对照达到同一行三对中至少两对慢超 +10% 的条件，或对照无效
- **THEN** CI 保留已生成的报告和原因，并将非零结果传递给 main 的必过检查

#### Scenario: PR 变更依赖
- **WHEN** base 和试合并提交使用不同的依赖锁
- **THEN** CI 先验证每个 wheel 在自身锁下安装并通过依赖检查
- **AND** 仅在其中一份锁能同时满足两个 wheel 时计时，并在 Summary 标识所用的锁
- **AND** Summary 区分 wheel 安装失败、两份锁均不可共用和实测回归
