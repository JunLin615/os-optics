# Engine 评估 benchmark 设计

## Context

审阅依据是 GitHub `main` 的 `0e00a687db23ede56b8b0310630dad7a1bd3880a`。以下是该提交的行为和 #64 的缺口。

| 位置 | 已有能力 | #64 补齐 |
| --- | --- | --- |
| `benchmarks/bench_evaluation.py` | 四个自带材料的样例。对新会话的 `complete`、`readings` 和 `run_optical_project` 记录耗时。已有阶段时长、能力执行次数、执行结果与预算耗尽、Python 分配峰值、文件写入和延伸评估。另有 pose/prescription 单进程候选循环、共享/逐个配置评估、可选 imaging/ghosts/field，以及 CLI 冷启动。 | 冷启动的子进程使用同一个解释器。`--before` 只展示既有 analysis 耗时。缺少同条件 head/base 对照与回归判定。 |
| `tests/test_bench_evaluation.py` | 用 branching、两候选的小循环、配置和 coherent_field 跑一轮并断言报告内容。另验 `--version` 子进程、意外退出、样例和选择性评估保留内容。benchmark 自身还比较延伸/完整结果和文件，以及候选与配置结果。 | 增加对照顺序与门槛、不可比输入、停止延迟报告的测试。真实 CLI run/evaluate 冷启动和完整分析仍由实际测速覆盖。 |
| `run_control.py`、`run_monitor.py`、`local/json_api.py` | `RunMonitor.cancel()` 置位，阶段入口与工作检查点接收请求。`RunStopped` 由本地 JSON API 返回为 `RUN_STOPPED`，含停止位置和 `CANCELLED` 记录。`tests/test_run_control.py` 已测多个阶段、资源限制、Ctrl-C、reply 和写入行为。 | 测量从请求到调用方收到响应的耗时，逐阶段报告触发点和实际停止位置。 |
| `.github/workflows/` | `ci.yml` 在 PR、main push 和手动运行时做分片测试、Pyodide 等检查，benchmark 测试属于普通分片。`docs.yml` 有定时文档检查，另有发布 workflow。`engine-baseline.json` 记录文档/quickstart 使用的发版版本。 | 增加独立的定时测速和按 SHA 检索 JSON 的入口。 |

[审阅的 main 提交](https://github.com/JunLin615/os-optics/tree/0e00a687db23ede56b8b0310630dad7a1bd3880a)

## Goals / Non-Goals

- 保持现有测量入口和报告字段可用。新增对照以 fixture 级评估延迟为核心，接入每个 PR 的必过检查。完整定时报告继续跑现有候选、配置、分析和冷启动。
- 复用 Engine 的阶段与取消协议，把新增测量逻辑留在 benchmark。候选批次调度和其他 issue 的实现边界见 proposal。

## Decisions

### 同一份 harness 运行两套 Engine

比较命令的父进程建立一次 workload 清单，包含所选样例的内容、哈希、顺序、评估 scope、重复次数和设置。默认使用现有四个 fixtures，支持已有 `--fixtures`、`--repeats`、`--json`、`--markdown`。两边使用同一份当前 checkout 的脚本和样例，基线 checkout 只用于构建 Engine。运行顺序为 `base → head | head → base | base → head`，始终等一个子进程退出后再启动下一个，每对各开新进程。

维护者在同机用同一 CPython 和共同的锁定依赖建两个独立 venv，各装目标 SHA 的 Engine wheel，安装各 wheel 时保留共同的依赖环境。父进程使用 `sys.executable` 与解析后的 `BASE_PYTHON`。子进程以绝对路径运行同一份脚本，用隔离模式和中立临时工作目录，统一数值库线程设置和预热边界。报告每侧解释器、依赖版本、包来源及 build ID，校验实际导入的包来自各自环境。版本依赖同源安装，样例使用声明材料并离线执行。Python、数值依赖或运行参数不同的对照应明确报错。

单个 worker 使用相同监控设置和样例顺序，每次评估用新 session。两边在计时前预先读取 Engine build ID，沿用常规 benchmark 在阶段计时前已缓存该 ID 的条件。计时包括评估本身，子进程启动、导入、报告格式化以及停止探测在计时边界之外。

从每次评估的执行记录读取有效预算 `limits`、`outcome`、`termination` 与 `exhausted_by_phase`，并核对实际请求的数值设置，包括预算记录之外的瞳孔射线采样。比较同一行的六个样本组，避免把少做的工作算作提速。尤其是双高斯两条完整行可能保持 `COMPLETED`，同时在 `untraced_light` 耗尽 `max_trace_steps`。两边条件一致时这些行可参与判定。基线不兼容、时长无效、执行记录不一致等情况输出无效原因和已采集数据并退出非零。现有正确性检查继续由完整 benchmark 和 Engine 测试覆盖。

### 只给稳定的评估主路径设门槛

| 行 | 取样 | 判定 |
| --- | --- | --- |
| 每个 fixture 的 `complete` 和 `readings` | 各对分别取 head 和 base 的重复耗时中位数 | 每个 fixture × scope 独立受检，默认四个 fixture 共八行 |
| 每个 fixture 的 `run_optical_project` | 同样输出三对耗时比 | 诊断 |
| `complete`、`readings` 的命名阶段 | 两边分别聚合该阶段样本，输出 head/base 秒数及 head − base 秒数 | 诊断 |

阶段使用监控的原始秒数，报告嵌套阶段的 inclusive 耗时并保留阶段的出现次数。单侧未进入的阶段显示缺席，同时出现且分母有效时才计算阶段比值。总行的三对原始耗时和比值保留在 JSON，显示值可舍入。至少两对严格大于 1.10 才判为回归。三对取单一全局中位数会丢失配对证据，跨行累计也会混淆偶发抖动。候选、配置、分析、冷启动、分配及文件写入继续在定时完整报告提供诊断数据。#62 可使用原始 complete/readings 数据按自己的 +2% 口径验收。

### 在 PR 的必过检查展示合并前对照

复用 CI 中已是 `main` 必过检查的 `candidate (build, check, clean install, quickstart)` job。每个 PR 的 job 已构建 GitHub 试合并提交的 wheel。取这个提交的第一父提交作为基线，用同一构建工具和解释器构建基线 wheel。同一 runner 上调用 `--compare` 跑四个样例。

先用各自的锁安装并验证两个 wheel。计时优先用试合并提交的锁构建相同依赖环境。若 base wheel 在该环境缺依赖或版本不符，尝试共用 base 的锁。两份现有锁都无法满足两版时，报告依赖环境不可比并中止计时。安装失败、依赖环境不可比和实测回归分别在 Summary 可见。

把实测两个 SHA、三对耗时和百分比变化、阶段差异写入该次 CI 的 Summary。从 PR 的 Checks 可打开运行详情。将对照命令的退出状态传回现有必过 job，退出非零时仍保留已生成的 Markdown 表。完整测速继续在 main 定时运行，现有 candidate 产物照常上传。

### 在完整本地 JSON API 调用上测停止

使用 `json_api.run_project` 和调用方安装的 `RunMonitor`，采用内存文件模式，覆盖实际文件序列化的 `write` 与 JSON 响应的 `reply`。阶段入口检查先于 `phase_started` 事件。收到该事件后调用 `cancel()`，标志会在后续真实检查点或下一个阶段入口被接收。沿用调用方取消的正常路径，计时包含异常展开、停止记录和 API 响应构造。

先用完整未取消的 API 评估记录阶段和阶段内检查点。复用 branching、emitter 和带离轴光源的 double_gauss_field，优先选能在阶段内部触发检查点的样例。以 `RUN_PHASES` 检查默认集合覆盖，按阶段名至少一次。重复出现的阶段选用第一次出现，报告其序号及 `preflight` 是哪次估计。每个目标阶段用新 monitor 和新完整评估，停止样例独立于普通测速的 `--fixtures` 子集。

当前登记的 18 个阶段为 `preflight`、`lower`、`trace`、`emitters`、`observation_results`、`untraced_light`、`return_analysis`、`bounds`、`exposures`、`interference`、`targets`、`result`、`ray_paths`、`model_scope`、`record`、`scene`、`write`、`reply`。实际执行顺序和嵌套关系由监控事件记录。

- 对存在阶段内工作检查点的目标出现位置，在其 `phase_started` 事件发出请求，记录引擎在哪个检查点接收。若实际落在后续阶段入口，保留两个阶段及实际接收类型。
- 对没有内部检查点的短阶段，通过 benchmark 自用的 monitor 包装，在调用正常 `enter` 前发出请求，让真实入口检查完成停止。报告明确标识入口触发，例如 `reply`。入口样本反映停止处理耗时。
- 在 `cancel()` 前和 API 返回后立即读单调时钟。每个阶段记录样例、阶段栈、出现序号、触发/接收位置、延迟、原因和结果。缺阶段、请求未触发、响应非 `RUN_STOPPED` 或超时都写入失败信息。延迟用于观测，#64 未指定毫秒级通过阈值。

### 由定时任务保存 main 快照

提议新增 `evaluation-benchmark.yml`，每天 03:23 UTC（北京时间 11:23）运行一次。job 开始时 checkout `refs/heads/main`，用 `git rev-parse HEAD` 固定实测提交，后续安装和测量用这份 checkout。记录事件 SHA 与实测 SHA，artifact 索引取实测 SHA，队列等待期间的合并可以在报告里追溯。沿用现有 CI 的只读仓库权限、actions SHA pin 和锁定依赖，固定 Ubuntu runner 系列和 3.14 解释器版本，记录实际 runner image、Python patch 版本、依赖和输入摘要。

以完整默认样例、候选、配置和冷启动加 `--analyses --exercise-stops` 跑一份完整报告。成功后上传 `evaluation-benchmark-<SHA>.json` 到 `evaluation-benchmark-<SHA>` artifact，在 job summary 写实测 SHA、artifact 名和 run ID。重复测到同一 SHA 可按不同 run ID 独立下载。一次定时运行记录一个 main 快照，间隔内可能有多个提交。常规 CI 仍跑 pytest 小样例，性能 PR 可在本机用 PR 构建与 merge-base 构建执行对照。

合并后在 Actions 找到首个成功的定时运行，核对 summary 与 JSON 的 SHA 和运行环境，保存 run URL、SHA 及下载的 JSON，作为 #64 首份基线的交付证据。后续按 SHA 找 artifact，可用 `gh run download RUN_ID -n evaluation-benchmark-SHA` 下载。保留期采用仓库允许的上限，提议请求 90 天，并在到期前取走首份基线。有持久化需求时，以下载的文件归档。

[GitHub 定时事件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) · [下载 Actions artifacts](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts) · [仓库 artifact 保留期](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository#configuring-the-retention-period-for-checks-workflow-runs-logs-and-artifacts)

## Risks / Trade-offs

- 同机配对和三对判定减少漂移，主机繁忙仍可能导致噪声。报告原始样本，实施时用同构建 A/A 检查流程和方差。严格门槛测试用构造数据。
- Hosted runner 镜像和硬件有变化。历史报告用环境元数据辅助趋势判断，PR 用同机配对数字验收。
- 部分阶段由样例内容决定。实施时用完整调用验证覆盖，新增阶段或样例失去覆盖时，定时任务应提供明确的失败原因。

## 评审确认的设计决定

- 默认八条受检行，`run_optical_project` 作为诊断行。
- 短阶段测入口停止，其余阶段观察后续真实检查点。
- 每天一次，Actions artifact 最长 90 天，首份报告手动留档。
