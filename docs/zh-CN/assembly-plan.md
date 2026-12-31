# 本地装配方案

[用户指南](README.md) · [English](../en/assembly-plan.md) · 简体中文

本地装配方案说明你的 Project 如何搭建在面包板上：每个光学元件装在哪个镜架里、立在哪根立杆上、插在哪个杆座里、固定在哪个面包板孔上，每个零件由谁提供，以及你要购买什么。`os-optics assembly plan` 在你的电脑上推导、编辑、检查并绘制方案，不需要 OpenSci 账户令牌，也不建立任何网络连接。它的输入是 Project、[公开光学目录](catalog.md)和[公开机械目录](mechanical-catalog.md)。

方案每次改变都会重新检查。每个修订版都会保留，因此你可以重新打开、比较并回到任何一个修订版。方案就绪后，它写出的采购 BOM 正是 `os-optics order quote` 发送的文件（见[继续到硬件](hardware.md)）。

分体固定时，杆座和压板分别落在面包板上。压板（`clp-1`）绕筒旋转并占用固定孔。用 `set_fixation` 换孔时填写压板 ID。一体叉座则填写杆座 ID（`hld-1`）。两种结构可在同一块板上混用。设计 BOM 在压板行记录随附螺钉（如 M6），采购 BOM 只计一次压板。`READY` 表示方案通过检查，报价还需确认价格。

旋转座采用估算的轴向止挡时，自动选型和手动检查只接受两面平行的裸圆片，包括尺寸适配的波片、窗口片、滤光片、线偏振片和分光平片。方案会检查后表面是否贴合止挡，并提示 `ROTATION_SEAT_PREVIEW_ASSUMPTION`。实装前还需确认压圈行程、螺纹啮合量和锁紧条件。

部分镜架在 `os-optics catalog mechanical list` 中列出 `compatible_post_skus`。这种镜架只能搭配同一版目录中列出的支杆，即使其他支杆的螺纹规格相同。自动求解、型号锁定和手动换件检查都会核对这份清单。实装前仍需单独确认有效牙深。

## 推导方案

```bash
os-optics catalog mechanical list       # 或：os-optics catalog import FILE（光学与机械目录版本）
os-optics project example --kind focus > project.json
os-optics assembly plan derive project.json --out plan
```

`derive` 在设计高度为每个目录光学元件选择镜架、立杆和杆座，并把一体叉座或独立压板转向能容纳整个布局的最小面包板上最近的空闲孔。你自备的部件保留设计位置。对于已知外形的光学元件，方案会预留空间。没有合适的硬件时仍会写出方案，并在发现项中说明原因。

如果已装架的光学元件或自备部件的原点落在板外，`derive` 会沿用同一套支架，把光源以外所有元件的原点都计入占地范围，重新尝试选孔和选板。它可以改用其他固定孔或更大的允许面包板。光源可以留在板外。若在你的约束和搜索预算内仍无法放下这些部件，方案会保留原布局，并对每个仍在板外的自备光学元件报告 `PLACEMENT_OUTSIDE_BOARD` 警告。

选项：`--max-board-size-mm X Y` 限制面包板尺寸，`--beam-height-mm H` 设定设计平面的高度，`--customer-table X Y` 把方案放到你自己的光学平台上，`--customer-owned INSTANCE_ID` 标记你已有的光学元件，`--run RUN_DIR` 绑定一次光学运行，`--from PLAN` 从已有方案重新推导，保留其条目 ID、供应方、采购选择和已固定的硬件。它还会沿用基础方案记录的设置（客户光学平台、光束高度、面包板尺寸上限、时间上限和客户自有的光学元件），并在标准错误输出中说明沿用了哪些：给出某个选项即可改变对应设置，`--no-inherit` 只按你给出的选项推导。`--mechanical FILE`（可重复）或 `OS_OPTICS_MECHANICAL_CATALOG` 使用你指定的机械文档，包括你自己的 `USER-MECH-*` 硬件。与 `--from` 一起使用时，它们只替换基础方案中同一发布方的文档：只指定 USER 文档时，保留方案绑定的 OPENSCI 版本。

对于尺寸为 600 × 450 mm、孔距为一英寸、螺纹为 1/4-20 的光学平台，可以用毫米指定实际厚度。

```bash
os-optics assembly plan derive project.json --out plan --customer-table 600 450 --table-pitch-mm 25.4 --table-edge-offset-mm 12.7 --table-thread 1/4-20 --table-thickness-mm 31.75
```

`derive_plan(..., options=...)` 和 `set_board` 编辑都使用同样的 `customer_table` 对象。

平台每边最长 32000 mm；更大的平台会被拒绝（`PROJECT_REJECTED`，编辑中为 `OP_MALFORMED`，退出码 65）。孔数不超过 1024 的平台，预览会标出每个孔。更大的平台只标出方案零件周围的孔，数据包中的孔网格仍然描述整个平台。

```json
{"op":"set_board","customer_table":{"size_x_mm":600,"size_y_mm":450,"pitch_mm":25.4,"edge_offset_mm":12.7,"thread":"1/4-20","thickness_mm":31.75}}
```

安装面始终位于实验室坐标 z = 0。校验和预览中的平台从安装面向下延伸，厚度 `thickness_mm` 必须为正数，最大为 31,999.95 mm，以保证预览中孔位标记的精度。省略时采用 12.7 mm，旧版方案也使用这个默认值。方案和恢复命令保留输入的螺纹写法。孔阵列标识为 `1-4-20`，杆座与平台的接口标识为 `1-4-20-GRID25.4`。旧写法 `1-4-20` 也可继续使用。若固定螺钉为 M6，方案仍会按 `BOARD_THREAD` 规则报告 `INTERFACE_MISMATCH`。

螺纹允许使用 ASCII 字母、数字、英文句点、连字符和斜杠。含孔距的完整接口标识最长为 40 个字符。螺纹无效时，推导返回 `PROJECT_REJECTED`，编辑返回 `PLAN_OP_INVALID`，都不会写入修订版。

部分没有支撑链的旧方案使用了较长的螺纹标识，单独用于孔阵列时符合长度限制。这些修订版仍能打开、校验和预览，已记录的编辑也能重放。添加支撑链或重新推导前，请先用 `set_board` 指定较短的有效螺纹标识。

没有需要 OpenSci 安装的光学元件时，`--beam-height-mm` 必须在机械目录规定的范围内，两个端点均可取。超出范围时，`derive` 返回 `PROJECT_REJECTED` 并列出允许的高度范围，不写入新修订。

方案把 Project 的设计 +Z 轴放在实验室高度方向。设计 z = 0 位于面包板顶面以上 `--beam-height-mm` 处。没有可由 OpenSci 安装的光学元件时，`derive` 保持所有零件的相对位置，并将光源以外所有零件原点的 XY 范围居中放在面包板上。若只有光源，则使用全部光源的原点。在 `--max-board-size-mm` 允许的尺寸内，`derive` 选择能容纳该范围并留足两侧边距的最小面包板。如果都容纳不下，则使用允许的最小面包板，并报告越界的非光源零件。

若尺寸上限排除了所有可用面包板，这条推导路径会重新考虑全部可用面包板。请在采购前核对所选尺寸。对只有锚点的方案，`set_board` 的 `recentre: true` 也按非光源零件的原点居中，只有光源时才使用全部原点。若安装失败且没有支架落位，候选方案也按同样的原点范围选板，并保留安装错误。

你自己放置的零件会与面包板比对：

- `PLACEMENT_BELOW_BOARD`（错误）：零件本体低于面包板顶面。本体取目录产品的设计几何，或 Project 为该零件声明的几何（`optical_models`）。放在面包板旁边的零件最低可以到面包板底面。`details.below_by_mm` 从本体最低点算起，`details.body_z_mm` 给出本体的高度范围。几何未知的零件按原点判断（`details.judged_by` 为 `BODY` 或 `ORIGIN`）。
- `PLACEMENT_OUTSIDE_BOARD`（警告）：零件原点在面包板之外。光源可以放在面包板旁边。
- `PLACEMENT_ABOVE_HEIGHT_RANGE`（警告）：零件原点高于面包板硬件能达到的最高光束高度。
- `OPTICAL_AXIS_VERTICAL`（信息；不改变状态）：`details.items` 中零件的光轴（局部 +Z）在机械策略的水平容差内竖直，例如沿 +Z 导入的处方。`details.items` 列出其中前 16 个及其 `optical_axis_lab`，`details.items_total` 给出总数。这类零件仍按其所在位置检查，因此在高度范围内直立的透镜组为 `READY`。`details.turn_axis`、`details.turn_angle_deg`、`details.turn_pivot_mm` 和 `details.translation_mm` 是下文 `PROJECT_POSE` 做法针对你的 Project 的数值。整个设计沿该轴排列时再使用它们。`details.left_behind` 列出这次转动不会移动的内容：`system_aperture_addresses` 为 Project 声明的每个系统孔径（`system_aperture`、`configurations/<id>/system_aperture`），`configuration_ids` 为自行给出位姿的配置；每个列表最多列出前 8 项，`system_apertures_total` 和 `configurations_total` 给出总数。摘要不列出信息类发现项：用 `os-optics assembly plan show plan --json` 查看。

`details.changes` 列出能消除各发现项的改动：

- `PROJECT_POSE`：在 Project 中转动或移动设计，然后重新推导。对于沿 +Z 排列的设计（例如导入的处方），先转动四分之一圈使光轴水平，再向下移动，使光轴位于设计 z = 0（方案把它放在面包板以上 `--beam-height-mm` 处）。`OPTICAL_AXIS_VERTICAL` 给出你的 Project 所需的数值。运行 `os-optics project update project.json --ops turn.json -o project.json`，其中 `turn.json` 为 `[{"op": "transform", "selector": {"ids": ["SRC1", "SRC2", "M1", "M2", "image"]}, "rotation": {"axis": [1, 0, 0], "angle_deg": 90}, "pivot": {"point_mm": [XC, YC, H]}}, {"op": "transform", "selector": {"ids": ["SRC1", "SRC2", "M1", "M2", "image"]}, "translation_mm": [0, 0, -H]}]`，然后运行 `os-optics assembly plan derive project.json --from plan`。列出所有部件以及所有未附着在部件上的观察面（这里是像面 `image`），这样它们之间的相对位置不变。转动不会移动其他内容。系统孔径总是把入瞳放在垂直于设计 Z 的平面上，因此任何转动都无法带上它：当 `details.left_behind.system_aperture_addresses` 不为空时，在同一个 `turn.json` 中为每个地址加入 `{"op": "set_value", "address": ADDRESS, "value": null}`，并保留直立的 Project 用于 `os-optics project pupil`、冷光阑、处方导出和热扫描。如果转动后的 Project 仍保留系统孔径，`os-optics project check` 会给出警告 `SYSTEM_APERTURE_AXIS_MISMATCH`，这些分析会拒绝它或不能描述它。`details.left_behind.configuration_ids` 中各配置自行给出的位姿也保持不动：按同样的运动转动它们（在 `configurations/<id>/component_poses/<instance_id>/nominal_pose` 处 `set_value`），或者对直立的 Project 制定方案。绕零件分布所沿的水平轴转动（`details.turn_axis`：光源沿 X 偏开的望远镜取 `[1, 0, 0]`），这样分布仍保持水平。转动中心 `[XC, YC, H]` 是各零件原点的平均值（`details.turn_pivot_mm`）。随后移动 `[0, 0, -H]`（`details.translation_mm`），使它们的平均高度位于设计 z = 0。如果零件本体在光轴以下的部分超过光束高度，它仍会低于面包板顶面；
- `BEAM_HEIGHT`（仅当单独改变光束高度就能消除该发现项、且不会引起相反的发现项时列出）：`os-optics assembly plan derive project.json --from plan --beam-height-mm H`；
- `BOARD`（仅当某块目录面包板重新居中后能容纳方案的硬件和你所放置零件的原点（光源除外）并留足边距时列出；该面包板可以大于 `--max-board-size-mm`）：`os-optics assembly plan edit plan --op '{"op": "set_board", "opensci_sku": "SKU", "recentre": true}'`；
- `CUSTOMER_TABLE`（仅当每边不超过 32000 mm 的平台能容纳它们时列出；`details.customer_table_min_size_mm` 给出能容纳它们的尺寸，其中留有让安装硬件对准平台孔位的余量）：`os-optics assembly plan derive project.json --from plan --customer-table X Y`。

原点在板上的零件可以伸出面包板边缘。这项检查用声明的几何与面包板比对，不是 CAD 碰撞检查：它不知道你自备零件所用的支架，靠近板边的圆形本体即使刚好避开，也可能被报告。它不会替你转动任何零件。有错误的方案仍会写出，你可以修改后用 `--from` 重新推导。

命令打印摘要：方案 ID、修订版号、其 `content_digest`、状态、需要处理的发现项以及接下来要运行的命令。

### 包含配置的 Project

声明了配置的 Project（例如变焦镜头）按其基础几何推导方案，即 Project 本身的元件位姿。方案以警告 `CONFIGURATION_NOT_SELECTED` 说明这一点，其 `details.geometry_matches` 列出元件位姿与基础几何相同的配置；`run-optics` 拒绝这样的方案（退出码 65，`CONFIGURATION_NOT_SELECTED`），因为每个配置的运行都是另一种几何的运行。要为某一配置推导方案，先把所有配置运行一次，再用每个配置自己的 Project 和运行各推导一个方案；`derive` 和该拒绝会打印这些命令：

```bash
os-optics project run plan/projects/HASH.json --out-dir RUN_DIR
os-optics assembly plan derive RUN_DIR/configurations/config-1/project.json --run RUN_DIR/configurations/config-1 --from plan --out NEW_PLAN_DIR_config-1
```

用 `--from` 推导的方案保留基础方案的 `plan_id` 和条目 ID，其 `content_digest` 不同。配置运行把每个配置的运行放在 `RUN_DIR/configurations/<id>`，旁边是它运行的 `project.json`：把该目录作为 `--run`。整个运行目录作为方案的运行会被拒绝（`RUN_HAS_CONFIGURATIONS`，退出码 65），其 `error.details.next` 给出每个配置的目录，并重复被拒绝命令的设置、`--plan-id`、`--tolerance`、`--catalog` 和 `--mechanical`。

也可以直接为某一配置推导方案：`derive project.json --configuration config-1` 按该配置的几何（其元件位姿，与 `project run --configuration config-1` 运行的相同）推导方案；此时 `--run` 可以是整个 `RUN_DIR`（绑定其中 `configurations/config-1` 的运行），也可以是该配置自己的运行。Project 未声明的配置 ID，或对不含配置的 Project 使用 `--configuration`，会被拒绝（`CONFIGURATION_UNKNOWN`，退出码 65）；`RUN_DIR` 中没有该配置已完成的运行时，以 `RUN_HAS_CONFIGURATIONS` 拒绝。

```bash
os-optics assembly plan derive project.json --configuration config-1 --run RUN_DIR --from plan --out plan-config-1
```

某一配置的方案在每个修订版中记录该配置（`bindings.project.configuration_id`）；用上面打印的命令，从 `RUN_DIR/configurations/<id>/project.json` 加 `--run RUN_DIR/configurations/<id>` 推导的方案也会记录。用 `--from` 从绑定同一 Project 的方案推导时保留其配置，编辑和 `run-optics` 也保留。`derive`、`show`、`check` 和 `edit` 的摘要、`check --json` 的 `plan`、每条 `history` 记录、设计 BOM 的 `plan` 以及采购 BOM 报告的 `source` 都以 `configuration_id` 给出该配置；采购 BOM 本身（`order quote` 发送的请求体）不含它。独立 Project 的方案、基础几何的方案以及在此字段之前写入的方案没有 `configuration_id`，重新打开时不变，digest 也相同。

方案被拒绝时，请在 `error.details` 中读取后续命令。例如 `draw` 无尺寸可标注时，命令参数列表在 `error.details.next_argv`。JSON API 返回相同的命令模板，其中 `PLAN` 代表头版本与所给修订版一致的本地方案目录。请传入相同的光学和机械目录文件。遇到 `RUN_HAS_CONFIGURATIONS` 时，JSON API 在 `error.details.configuration_prefixes` 中提供文件名前缀，例如 `configurations/config-1/`。从匹配的文件键中去掉此前缀即可使用该配置的文件。

重新打开方案后若出现 `CONFIGURATION_NOT_SELECTED`，`show` 和 `check` 的摘要会在 `next_argv` 中给出 `derive --configuration ID` 命令。每条命令均使用已保存的 Project 和新的输出目录。头版本使用 `--from PLAN` 保留设置，历史修订版则省略该选项，以免继承当前头版本的设置。`show --json` 仍返回已保存的修订版本身。

打印的命令有三种形式：`next`（你的默认 shell 的文本）、`next_argv`（参数列表，供不经 shell 运行的 Agent 使用）和 `next_commands`（每个 shell 一组文本：`posix`，在 Windows 上还有 `powershell`；`next_shells` 说明 `next` 的文本适用于哪些 shell）。只需把 `RUN_DIR`、`NEW_PLAN_DIR_<id>`、`NEW_PLAN_DIR` 和 `DRAWING_DIR` 换成你自己的目录。在 `next` 或 `next_commands` 的文本中，使用不含空格和引号的名称或相对路径，例如 `run1` 或 `runs/zoom`：占位符可能是更长参数的开头（`RUN_DIR/configurations/config-1`），在那里加引号的路径在 Windows PowerShell 中不会保持为一个参数。目录路径含空格时，在 `next_argv` 的参数中替换占位符，并不经 shell 运行该列表；`preview.zip` 和 `BOM.json` 写在当前目录。这些命令带上你给出的 `--catalog` 和 `--mechanical` 文件，并重复方案记录的设置：客户光学平台（尺寸、孔距、边距、螺纹和指定的厚度）、光束高度、面包板尺寸上限、时间限制，以及仍归你所有的光学元件（`--customer-owned`；之后改为 OpenSci 供货的不会重复）。如果记录的设置无效，`next_note` 会指出该设置，并省略依赖它的命令。`os-optics view PLAN --catalog FILE` 只为这次查看读取同一个光学目录文件，不会导入它，也不会改变本设备的当前版本，因此打印的 `view` 带上你给出的 `--catalog`。含 `"` 的参数（JSON `--op`）的 PowerShell 文本按 PowerShell 版本和 `$PSNativeCommandArgumentPassing` 选择引号写法，因此在 Windows PowerShell 5.1 和 PowerShell 7 中都能运行；以 `\` 结尾且含空格的参数也是如此。没有 PowerShell 文本时（这样的参数含换行），所有文本只适用于 `posix`，`next_note` 会说明。

### 静态装配的简化碰撞检查

同步并启用 `1.3` 版 OpenSci 机械目录后，求解器自动使用目录内的碰撞几何。

```bash
os-optics assembly plan derive project.json --out plan
os-optics assembly plan check plan --json
```

方案将整份机械目录的 SHA-256 记为 `collision_sha256`。保留本地目录即可离线重开方案。缺少目录时，可[恢复方案绑定的版本](mechanical-catalog.md)。引擎拒绝用外部碰撞文件覆盖 `1.3` 目录，也不允许已绑定该版本的方案退回名义几何。

求解器在选孔时检查支撑链之间的间距、板边界和名义光路，发生冲突时可尝试其他孔位。
只有标为 `solid` 的型号参与普通求解。面包板提供可用范围和孔位。仅供初筛的型号、未验证型号及运动台不参与此模式。
推导基准保留为预览假设。正常配合沿用支撑接口检查。结论只描述简化几何在给定姿态下的情况，
公差、运动、锁紧和工具空间需要单独验证。

#### 旧版机械目录

普通静态支撑链可以同时指定碰撞文件和独立校验提供的 SHA-256。请使用已审核的校验值。
如果直接从待检查文件重新计算校验值，就无法识别文件被替换的情况。

```bash
os-optics assembly plan derive project.json --out plan --mechanical mechanical.json --collision collision.json --collision-sha256 "$VERIFIED_SHA256"
os-optics assembly plan check plan --mechanical mechanical.json --json
```

碰撞文件必须匹配一份机械目录。摘要和修订记录保存 `collision_sha256`。
重新打开、编辑、检查及使用 `--from` 重新推导时会复用随方案保存的几何。
更新几何时，在推导命令中同时传入新文件和审核值。证据缺失或改变会阻止重放。
用 `1.0` 至 `1.2` 目录新建方案时，两项均不传则沿用内置名义几何。即使预览布局通过，仍需查看方案总状态和 `SUPPORTS_COLLIDE` 等发现项。

## 方案目录

| 条目 | 内容 |
| --- | --- |
| `revisions/r0001.json` ... | 每个修订版，写入后不再改变 |
| `plan.json` | 最新修订版（头版本）的副本 |
| `projects/<hash>.json` | 修订版所绑定的每个 Project |
| `mechanical/<sha256>.json` | 你自己的机械文档的副本，使方案可离线重新打开 |
| `collision/<sha256>.json` | 只在旧版目录单独传入碰撞文件时保存的副本 |
| `runs/<hash>.json` | 每次绑定的光学运行的本地验证记录 |
| `history.jsonl` | 日志：每次推导、编辑或重新绑定一行，带操作 ID |

`os-optics assembly plan show PLAN` 先检查整个目录。`--items` 列出每个条目的供应方、采购、链、面包板孔和调整范围。`--revision N` 显示较早的修订版，`--json` 打印修订版文档。`history PLAN` 打印日志。

写入中断可能导致 `plan.json` 缺失或落后于日志。如果仅此副本不符，打开方案时会在写锁下再次核验目录，恢复副本并在标准错误流中报告恢复的修订号。
如果进程突然退出后留下 `plan.lock`，先等待使用该方案的命令结束。确认没有进程使用该方案后，才可移除遗留的锁文件，再运行 `os-optics assembly plan show PLAN`。
若副本无法写入，命令以 66 退出并给出恢复说明。确认所有写入进程均已停止后，将日志最后一条记录指定的修订文件（例如 `revisions/r0002.json`）复制到 `plan.json`。
若日志、修订文件或绑定的 Project 校验失败，命令以 66 退出，不会尝试上述修复。

每个条目都有稳定的 ID（`opt-1`、`mnt-1`、`pst-1`、`hld-1`、`clp-1`、`brd-1`、`cmp-1`、`env-1`）。ID 不会被重复使用：替换零件的编辑保留其 ID，移除的零件的 ID 被注销。

## 检查方案

每个修订版都记录写入时所做的检查。`os-optics assembly plan check PLAN` 用当前的 Engine 和你现有的目录重新检查，保持各修订版不变。用 `--out FILE` 保存检查结果。检查包括：

- 逐条检查镜片的形状、尺寸、厚度和通光孔径。按选型时的光束入射角和偏移复核镜架内孔。遮挡光束时报告 `BEAM_CLIPPED_AT_INCIDENCE`，依赖假定孔径才能通过时报告 `OBLIQUE_CLEARANCE_UNVERIFIED`。对于透射光束，若镜架通光孔径缺失或标为 `PREVIEW_ASSUMPTION`，即使正入射也会报告此项。核实孔径足够之前，方案仍不完整。
- 核对镜架与立杆螺纹、立杆与杆座直径、插入深度和对应高度，以及固定螺钉与面包板螺纹。
- 固定孔须在相应叉槽内，孔不共用，声明的包络内没有零件。用 `KEEP_HOLE` 移动后，孔仍在槽中心线上但超出行程时，报告 `RANGE_EXCEEDED` 并给出光学元件叉槽行程的 `range_id`。用 `set_fixation` 选择超出叉槽行程的孔时，在杆座或叉夹上报告 `FIXATION_HOLE_INVALID`，原因为 `BEYOND_SLOT_TRAVEL`。
- 放置：你自己放置的每个零件：本体（几何未知时为原点）低于面包板顶面（错误）；原点超出面包板（警告；光源可以放在其旁边）或高于硬件能达到的最高光束高度（警告）；
- 方案预览包的布局与碰撞检查：零件之间的干涉、零件超出面包板、光束轴被硬件遮挡；
- 供应与目录：无人提供的零件、OpenSci 不带镜架提供的光学元件、当前目录中缺失的标识；
- 调整：Project 保留而硬件未提供的每个自由度（`DOF_NOT_DELIVERED`，警告），`details.reason` 为 `NO_COMPATIBLE_HARDWARE`、`HARDWARE_DID_NOT_FIT`、`SLOT_NOT_ALONG_AXIS`，或 `NOT_COMBINABLE_WITH_OTHER_DOFS`（有兼容的镜架提供该自由度，但没有镜架能同时提供它和该光学元件保留的其他自由度）；
- 光学：绑定到方案的光学运行对其 Project 是否仍然有效，方案是否安装的是包含配置的 Project 的基础几何，以及你自己的零件中声明的光学模型（`optical_models`）没有说明光束从何处离开的每一个（`DECLARED_OPTIC_BEAM_PATH_UNDEFINED`，未知；`details.reason` 为 `FRAME_REQUIRED` 或 `PORTS_REQUIRED`，`details.fields` 给出需要声明的模型字段）。推导和检查时，标称光路在进入该零件的包围圆柱体处终止，即使零件只有一个平面也是如此。请声明模型的 `frame`（组合单元则声明 `ports`），再用 `--from` 重新推导。

发现项指明它涉及的零件或零件对、涉及的接口、发现它的检查及其依据。严重程度决定状态：

| 状态 | 含义 | 退出码 |
| --- | --- | --- |
| `READY` | 除信息外没有发现项 | 0 |
| `READY_WITH_WARNINGS` | 只有警告 | 0 |
| `INCOMPLETE` | 某项检查无法评估（`UNKNOWN`），例如缺少参数，或预览无法显示你自己的硬件 | 2 |
| `HAS_ERRORS` | 至少一个错误 | 1 |

如果发现项涉及的零件依据机械目录中的保守配置，其依据为 `CONSERVATIVE_PROFILE`：实际零件可能比配置所示更合适。

## 编辑方案

`os-optics assembly plan edit PLAN --op JSON`（可重复）或 `--ops OPS.json` 把操作作为一个新修订版应用：要么全部应用，要么全不应用。

| 操作 | 作用 |
| --- | --- |
| `move_optic` | 在 Project 中移动光学元件（`delta_design_mm` 或 `position_design_mm`，可选 `quaternion_wxyz`）；其链随之移动，叉槽够不到原孔时杆座重新固定（`refix` 为 `NEAREST_HOLE`，默认；`KEEP_HOLE` 保留原孔，由检查报告 `RANGE_EXCEEDED`） |
| `adjust` | 在声明的某个范围内移动光学元件（`range_id`、`delta`） |
| `set_hardware` | 替换镜架、立杆、杆座或压板（`opensci_sku`，OS-MECH 或 USER-MECH） |
| `set_fixation` | 将一体叉座或独立压板固定到另一个面包板孔（`hole: [i, j]`） |
| `set_insertion` | 设置条目或组合单元成员的插入路径，或更改成员顺序。 |
| `set_frame` | 用绝对平移 `translation_mm`、偏航角 `yaw_deg` 重排整板。避开 `occupied` 孔，保持 `keep_fixations` 中固定件的孔位。 |
| `set_board` | 替换面包板（`opensci_sku` 或 `customer_table`），`recentre` 使布局居中 |
| `set_supply` | 条目的供应方：`OPENSCI` 或 `CUSTOMER_OWNED` |
| `set_purchase` | 是否购买条目、数量及备件数 |
| `set_mounting` | `ANCHOR`（你自己安装光学元件）或 `CHAIN`（OpenSci 硬件） |
| `rederive_chain` | 为光学元件重新选择硬件（`keep` 指定保留的硬件） |
| `pin` | 重新推导方案时保留条目的硬件 |
| `declare_envelope` / `remove_envelope` | 为只知道尺寸的自有零件预留（或释放）空间：实验室坐标中的 `BOX` 或 `CYLINDER` |
| `rebind_catalogs` | 把方案绑定到当前使用的目录 |
| `revert_to` | 把较早修订版的决定作为新的头版本 |

```bash
os-optics assembly plan edit plan --op '{"op": "set_hardware", "item_id": "mnt-2", "opensci_sku": "OS-MECH-..."}'
os-optics assembly plan edit plan --op '{"op": "move_optic", "item_id": "opt-2", "delta_design_mm": [-25, 0, 0]}' --write-project moved.json
```

`--require-check` 拒绝会新增错误或未知发现项的编辑。`--op-id ID` 为编辑命名：用同一 ID 再次发送相同操作时直接从日志返回，不写入任何内容；同一 ID 配不同操作则被拒绝。`--expect-base DIGEST` 在头版本已不是你读到的修订版时拒绝编辑。被拒绝的编辑不写入任何内容，以 65 退出。

推导得到的发现项（例如 `MOUNT_NOT_FOUND`）会一直保留在其部件上，直到某个操作改变该部件的放置、夹持或供应方式：`set_purchase` 和 `pin` 会保留它们。`revert_to` 会连同目标修订版的决定一起恢复该修订版记录的发现项。`rebind_catalogs` 会按新绑定的目录重新检查 `MOUNT_NOT_FOUND` 和不受支持的朝向：仍然成立的发现项保留；新目录中有能夹持该元件的安装座时则移除该发现项，之后可用 `CHAIN` 执行 `set_mounting` 安装该元件。要清除这类发现项，请安装能夹持该部件的硬件，或用 `--from` 重新推导方案。

移动光学元件会改变 Project，因此绑定到方案的光学结果失效。编辑报告 `project_changed` 和 `run_freshness`，状态显示 `optics_results: STALE`。`os-optics assembly plan run-optics PLAN --out RUN_DIR` 在你的电脑上运行 Project 并绑定新的运行，结果重新变为 `CURRENT`。方案不保存调制器的图案文件（`.npy`）：用 `--pattern-dir DIR` 指定其所在目录。

在 `derive --json` 或已保存的修订版中读取 `placement.insertion`，按 `assembly_order` 执行。每条 `path` 都以放置位姿为终点。终点位置减去单位向量 `direction_lab` 乘以 `travel_mm` 即为起点。平移和旋转同步进行。`rotation_deg` 为绕经过移动原点、沿该方向的轴按右手定则旋转的有符号角度，包含整圈。

默认路径的依据是 `PREVIEW_ASSUMPTION`。面包板保持原位。其他条目向下移动面包板长边的长度，目录光学元件沿自身 +Z 移动。默认不旋转。放置 `COMPOUND` 组合单元后按 `member_steps` 装入成员。默认从最深处开始，沿单元 +Z 移动包络的轴向长度。成员的 `pose_in_unit` 相对于单元。指定 `member_id` 可更改其路径，提供完整的 `member_order` 列表可更改顺序。用户指定的路径在编辑后保留实验室坐标中的方向，移动后请复核。早期方案可能没有路径。检查不验证扫掠间隙、螺纹配合或镜筒可达性。

以下示例沿倾斜轴移动 2 mm 并旋转两圈。请使用实际测得的运动参数。

```bash
os-optics assembly plan edit plan --op '{"op":"set_insertion","item_id":"mnt-1","path":{"direction_lab":[0.6,0,-0.8],"travel_mm":2,"rotation_deg":720}}'
```

## 预览、查看与绘图

```bash
os-optics assembly plan preview plan --out preview.zip      # 方案的装配预览包
os-optics view plan                                         # 在浏览器中按检查结果着色的 3D 装配
os-optics view plan --finding f-1a2b3c4d5e6f                # 聚焦某个发现项的零件
os-optics assembly plan draw plan --out drawing             # 你的设计的装配图（SVG 和 PDF）
```

使用 `--finding ID` 聚焦发现项涉及的一个或两个零件。浏览器和 `--snapshot` 图像中的黄色轮廓线可穿透其他零件。即使在浏览器中关闭普通轮廓线，这些线也仍然可见。

运行 `os-optics assembly verify-drawing drawing` 校验四个图纸文件。对于本地方案，该命令识别并跳过同目录下的输入文件 `preview.zip` 和 `assembly-detail.json`，不会发出警告，也不会校验这两项输入。

清单中的 `LOCAL_PLAN` 使用条款属于提示性声明。Viewer 根据该声明允许本地方案包使用 `--write-html`。包哈希值只校验内部一致性，无法认证包的创建者或授予再分发权。显示资产另有导出权限。

预览包（清单 `3.1`、场景 `3.2`）绑定到方案修订版及其设计 BOM。布局检查涵盖你自己的 `USER-MECH-*` 硬件。配合关系保留已提供的直径和深度。声明的长方体保留局部坐标的两个对角点及 `USER_DECLARED` 依据。

图纸 `4.3` 在 `validation.plan_findings` 中按条目或条目对记录方案发现项。布局检查的独立结果保存在 `validation.status` 中。方案有阻断项时，常规绘图会拒绝执行（`PLAN_HAS_FINDINGS`）。使用 `draw --diagnostic` 查看含错误或未知项的诊断图（退出码 2）。两种模式都需要能标注尺寸的几何体。

查看 `derive` 摘要或 `check` 输出（含 `--json` 和 `--out`）中的 `drawable`，即可知道能否出图。状态为 `READY` 的方案也可能没有可标注的尺寸。例如，在 focus 示例中自行提供 L1 时，`drawable` 为 false，`remedy` 为 `SET_SUPPLY_OPENSCI`。只有能出图的方案才会在推导摘要中列出 `draw` 命令。`derive --json` 仍原样返回保存的修订版。

`drawable` 为 false 时，`drawing_refusal` 给出常规绘图的拒绝码。阻止绘图的方案发现项优先。缺少可标注尺寸时，`drawing_reason` 和 `remedy` 与下文的绘图错误详情一致。如果方案或布局发现项阻止绘图且诊断图能排入图纸，`diagnostic_available` 为 true，可用 `draw --diagnostic` 生成诊断图。

两项判断都采用投影得到的零件几何和默认绘图语言，在内存中排布视图、尺寸、零件编号和说明，不生成图纸文件。指定公差的 `check` 按所给公差判断。要和 `draw` 使用相同的公差，请使用默认值。

没有可标注的尺寸时，`draw` 返回 `DRAWING_NOTHING_TO_DIMENSION`，退出码为 65。`error.details` 中的 `code` 为 `DETAIL_NOTHING_TO_DIMENSION`，`reason` 说明原因。`NO_MOUNTED_PART` 表示场景里只有面包板，`NO_DIMENSIONABLE_FEATURE` 表示场景里还有其他零件，但没有特征符合尺寸标注规则。

`board_item_id` 指明面包板，`scene_parts` 列出场景内的零件 ID。`anchor_items` 按项目 ID 排序，最多列出 64 个未作为场景零件的项目。每项包含 `item_id`、`role`、`design_instance_id`、`supply` 和 `supply_reason`。`anchor_items_total` 给出总数。

`mountable` 列出 OpenSci 提供安装服务且当前机械目录能按设计朝向安装的光学元件。每项包含 `item_id` 和变更供货方所需的操作 `ops`。对于只供货、不提供安装的产品，即使你自备该元件或在方案中修改了安装方式，它也不会列入其中。`mountable` 和 `remedy` 的判断覆盖全部项目，包括排在前 64 个之后的项目。

| `error.details.remedy` | 可以采取的操作 |
| --- | --- |
| `SET_SUPPLY_OPENSCI` | 至少有一个可安装的光学元件由你自备。安装前，用 `mountable` 中的 `set_supply` 操作将这些元件改为由 OpenSci 供货。 |
| `REDERIVE` | 可安装的光学元件均已由 OpenSci 供货。用当前机械目录重新推导方案即可安装，无需更改供货方。 |
| `REPLACE_WITH_CATALOG_OPTIC` | 当前机械目录无法安装已有的光学元件。如果设计允许，可以把 Project 中的非目录组件换成可安装的目录光学元件，重新推导方案，并在使用前检查新的光学设计。 |
| `null` | 根据当前项目和机械目录，暂时没有可推荐的操作。 |

如果 `mountable` 列出了光学元件，命令行工具会先在内存中检查编辑方案是否可行。可行时，输出会依次给出 `edit` 和 `draw` 命令。编辑时，`set_supply` 按需修改供货方，`set_mounting` 用 `CHAIN` 将元件安装在原位。如果方案绑定的目录与 `draw` 使用的目录不同，编辑会先执行 `rebind_catalogs`，使方案绑定到新硬件所来自的目录。面包板、客户光学平台、记录的推导设置和绑定的光学运行都保持不变。`--require-check` 检查编辑结果，`--expect-base` 把编辑绑定到所绘的修订版。如果方案此后有变化，编辑会以 `BASE_CHANGED` 停止，不写入任何内容。重新运行 `draw` 即可得到当前的命令。

如果无法应用编辑，输出的命令会用原有设置把所绘的 Project 推导到单独的方案 `NEW_PLAN_DIR`，保留原方案。绘制较早的修订版（`--revision N`）时，只打印针对修订版 N 的只读命令和绘制最新修订版的命令。找不到匹配的安装座（`MOUNT_NOT_FOUND`）或朝向不受支持的光学元件不会得到安装命令。`preview`、`view` 和 `bom --design` 仍然可以展示该方案。图纸从不上传。`--locale zh-CN` 以简体中文绘图。

### 可选显示几何

正式查看和内部试用都请求 V2 展示索引。对组合目录新增的料号，Viewer 还会核对展示索引中的组合目录 SHA-256，离线查看时同样校验。本地和服务端都没有匹配索引时，该件保留简模，不请求其模型。原机械目录的零件仍可正常加载。运行 `os-optics catalog sync` 可刷新目录。

先用 `os-optics catalog mechanical list` 找到料号。运行 `os-optics view --part SKU` 可单独查看该件的参考位姿，普通件和同步的组合件共用这个入口。此时没有安装或配合结论。多刚体模型缺少任意必需刚体时，整件回退到目录简模。只有碰撞边界时，页面注明仅显示包围盒。写实模式按料号分别统计 CAD 模型和参数化预览，点选零件可查看来源和保真度。

```bash
os-optics view preview.zip
os-optics view plan
os-optics view plan --composition support.json
os-optics view stage-plan --mechanical mechanical.json --catalog optical.json --fetch-display
os-optics view plan --fetch-display --write-html assembly.html
```

在装配页面的「渲染」菜单中选择「工程」或「写实」。默认工程模式保留检查配色。写实模式使用按部件匹配的 GLB 材质、环境反射与接触阴影，缺少精模时保留简模。外观仅为预览估计。首次切换到写实时隐藏标签和轮廓线，高亮未指定波长的单色设计光轴。高亮颜色仅用于辨认。两种模式分别记住这些开关。用页面的「保存 PNG」保留写实画面。`--snapshot` 使用软件渲染。以上设置不参与光学追迹、安装定位或干涉检查。

`--composition` 读取 `compose solve` 保存的组合快照。绑定了基础方案时，传入同一方案目录及原目录数据。独立组合省略方案目录。Viewer 先按当前修订重新求解并核对快照，再按需获取基础件和新增件的显示资产。快照与目录或方案不一致时停止。可动件使用解算后的刚体位姿。压圈位置、夹爪位移、光阑开口等外观随已知配置更新，缺少定位依据时保留简模和回退原因。直接用 `compose solve --html` 保存的独立视图不请求精模。

内部试验可用 `OPENSCI_CAD_APPEARANCE` 指定本机外观映射文件。仅在原件与网格摘要匹配时应用。缺少有效映射时，直接加载的 CAD 使用中性外观。默认导出不包含私有分段映射。

装配预览包使用包内网格离线打开。普通查看时，Python 客户端会在到期时检查绑定的索引，按需下载已获授权且本地缺失的 GLB，并核对 OpenSci 机械版本和文档 SHA-256。设置 `OPENSCI_CATALOG_CHECK_INTERVAL=0` 可仅使用缓存，传入 `--fetch-display` 可立即重新校验。位移台方案还须显式传入本地 `--mechanical` 文件。

索引移除零件或服务拒绝请求后，Viewer 仍可显示本机已保存、与该料号及目录绑定匹配的完整模型。重开方案时会重新校验文件。存在通过校验的新模型时优先使用新模型。收到 `no-store` 响应时，新数据不写盘，已保存的文件不受影响。

普通查看使用客户缓存权限。只有符合缓存许可及服务缓存策略的 GLB 才可写盘。磁盘缓存按服务来源、用途、机械版本和文档摘要隔离。`--write-html` 会将网格嵌入 HTML，因此使用导出权限。此前按导出权限保存在本机的模型，在目录绑定一致时仍可用于导出。仅获准查看的模型不能用于导出。获授权的内部试验需要 `OPENSCI_DISPLAY_TRIAL_TOKEN`、`--fetch-display` 和配置的回环服务。试验索引用于交互查看或 `--snapshot` 截图，客户端将试验索引、资产字节和 CAD 网格留在内存中。GLB 单文件上限为 32 MiB，内部试验的目录 CAD 单文件上限为 256 MiB，支持由可选 worker 读取的 STEP 或 IGS。

位移台需要覆盖完整的有序体链，即 `base` 加机械目录中的各轴键。Viewer 优先尝试获准且分组匹配的内部试验 CAD，再尝试同一 LOD、同一保真级别的整套 GLB。两种方式都无法通过授权、完整性或几何校验时，整台回退为原生简模并报告原因。各体网格共用台件参考系。Viewer 先应用保存的底座位姿，再对各体施加一次累计世界坐标偏移，其中已包含父层位移和底座转角的影响。虚拟载荷板和观察标记直接使用已解算的位置。场景注记和点选详情将随动标为预览估计。保持架、弹簧和测微头沿指定刚体移动，独立运动及变形未经实测。

原生位移台视图仅展示台组件，包括面包板、虚拟载荷、观察点和已指定的障碍。点选某层会高亮该体，详情中可看到所属位移台实例及可用的设计 BOM 行。静态件换用显示网格后仍对应原装配实例。点击空白处可清除选中。台件视图继续显示放置告警及预览假设，包括虚拟载荷、假设的行程参考点和移动正向。资产几何仅用于查看。计划状态、光学结果、布局及干涉检查、BOM、预览包生成和采购资格均按原有工程输入和规则处理。

### 打开本地 CAD 文件

```bash
os-optics view model.step
os-optics view model.igs --write-html model.html
```

Viewer 支持本地 STEP/STP 和 IGS/IGES 文件。将 `OPENSCI_CAD_PYTHON` 设为独立环境中的 Python 可执行文件，并在该环境安装 `opensci-display-geometry-tool`。worker 依赖 Python 3.12 或 3.13、`cadquery-ocp==7.9.3.1.1`、NumPy 和 Pydantic。worker 还需能导入同版本的 `opensci_data.geometry.body_bindings` 和 `shared_contracts.display_geometry`。开发环境可将这两个包的源码目录加入 worker 的 Python 搜索路径。它在源坐标系内对模型三角剖分，返回以毫米为单位、采用中性外观的网格。设置 `OPENSCI_CAD_CACHE_DIR` 可启用本地文件的私有网格缓存。目录 CAD 走独立的内存读取流程，其中目录 IGES 在 macOS 上使用匿名管道，在支持 memfd 的 Linux 上使用内存文件。本地 IGES 文件使用 worker 的文件读取器。

## 物料清单

```bash
os-optics assembly plan bom plan --design                         # 方案的每个条目
os-optics assembly plan bom plan --purchase --out bom.json        # 你要购买的内容
os-optics order quote bom.json
```

设计 BOM 按行 `D1`、`D2`……列出每个条目：先是 OpenSci 光学元件，然后按角色列出 OpenSci 硬件，再是你自己的硬件、你的光学平台和你自己的部件，并注明每项的供应方。采购 BOM 正是报价请求的正文：每个购买的料号一行 `PLAN`，每个有备件的料号一行 `SPARE`。你自有或未选择的条目不计入，并列在报告中（`--report FILE`）。`--schema-version 1` 为只读取版本 1 的服务写出较早的正文（备件计入数量）。不购买任何东西的方案没有采购 BOM（退出码 65，`PURCHASE_BOM_EMPTY`）。采购 BOM 是辅助，而不是关卡：无论方案处于什么状态都会写出。其报告给出 `plan_status` 以及该修订版的 ERROR 和 UNKNOWN `findings`；方案有错误时，报告和标准错误输出中会有一条警告，由你或你的 Agent 决定是否使用它。

## 退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 完成；方案为 `READY` 或 `READY_WITH_WARNINGS`（`draw`：详细装配图） |
| 1 | 完成；方案 `HAS_ERRORS`（修订版或输出已写入；`derive` 仍会写出方案） |
| 2 | 完成；方案 `INCOMPLETE`（`draw`：诊断图） |
| 64 | 用法错误，或文件无法读取或写入 |
| 65 | 命令因无效的 Project 或操作、缺少机械目录、`run-optics` 遇到 `CONFIGURATION_NOT_SELECTED`、`--run` 遇到 `RUN_HAS_CONFIGURATIONS`、`derive --configuration` 遇到 `CONFIGURATION_UNKNOWN` 或绘图被拒绝而停止。绘图拒绝包括 `PLAN_HAS_FINDINGS`、`DRAWING_NOTHING_TO_DIMENSION` 和未加 `--diagnostic` 时布局检查未通过。不会写入新修订版或图纸。打开方案时可能恢复 `plan.json`。 |
| 66 | 方案目录不一致 |
| 70 | os-optics 内部错误 |

## Python 与 JSON

```python
from os_optics import assembly_plan as ap

result = ap.derive_plan("project.json", out_dir="plan")
plan = ap.open_plan("plan")
plan.edit([{"op": "set_purchase", "item_id": "pst-1", "selected": True, "spare_units": 1}])
body, report = ap.purchase_bom(plan)
```

`ap.check_plan`、`ap.plan_preview`、`ap.plan_drawing` 和 `ap.design_bom` 接受方案目录或已打开的方案；`ap.apply_plan_ops` 在内存中编辑修订版。非 Python 程序的宿主使用 JSON API 方法 `derive_assembly_plan`、`check_assembly_plan`、`apply_assembly_plan_ops`、`assembly_plan_preview`、`assembly_plan_drawing`、`assembly_plan_bom` 和 `mechanical_catalog`。`os-optics schema assembly-plan`（以及 `assembly-plan-ops`、`design-bom`、`purchase-bom`、`bom-review`、`public-mechanical-catalog`）打印每种文档的 JSON Schema。

## 水平透镜套筒试装

`assembly plan tube` 用于一片镜片、一支套筒和一个安装夹，通过拆柱支杆、台阶接杆筒和独立压板支撑。显式选择此路径后输出一个 1.1 版 JSON 文件。原有计划目录、自动镜架选型和采购流程保持原样。

```sh
os-optics assembly plan tube --catalog optics.json --mechanical mechanical.json --project project.json --instance L --request support.json --out trial.json --viewer trial.html
os-optics assembly plan tube --catalog optics.json --mechanical mechanical.json --project project.json --instance L --reopen trial.json --edit changes.json --out revised.json --viewer section.html --section
```

请使用实际的实例 ID 和目录编号。在 `support.json` 中填写 `tube_sku`、`clamp_sku`、`fork_sku` 和 `board_sku`。Project 提供镜片型号和姿态。独立试摆时可省略两个项目参数，直接给 `optical_sku`、`origin_mm` 和水平单位向量 `axis`。先绕 +Z 旋转 `rotation_deg`，再按 `translation_mm` 整体移到板坐标。可选定 `post_sku`、`holder_sku`、`post_xy_mm`、`center_mm` 和从 0 起算的板孔 `hole`。压圈接触面 `a_mm` 和夹位 `center_mm` 均从筒负端量起。编辑文件只写要替换的输入字段。重开时重新校验目录、处方、姿态、配合和 BOM。

默认假设已拆下杆顶螺柱，M4 穿钉头径 7 mm、头高 4 mm、头下长 8 mm，两只压圈可移动。第二只压圈可能需要增配。查看 `assumptions` 和 `unverified` 了解试装条件。实际啮合、工具可达性、夹紧力和整机干涉待核。本试装不生成采购行。

## 双环激光头夹试装

使用 1.2 或 1.3 机械目录、已有的 Project 光源实例及外壳请求。

```sh
os-optics assembly plan laser-clamp --mechanical mechanical.json --project project.json --instance SRC --request housing.json --out trial.json
os-optics assembly plan laser-clamp --mechanical mechanical.json --project project.json --instance SRC --reopen trial.json
```

请求填写 `clamp_sku`、`board_sku` 和 `sections`。每段包含 `start_mm`、`end_mm`、`diameter_mm` 和布尔值 `grippable`，从前端零深度向后连续覆盖整个外壳。出光点和水平出光方向取自 Project 光源的标称位置和局部 +Z。正的 `emission_depth_mm` 表示壳体前端在出光点前方。

可选参数包括 `emission_depth_mm`（0）、`spacer_height_mm`（25）、`spacer_diameter_mm`（16）、`holes`（两个有序零基板孔，省略或为 null 时自动选择）、`occupied`（默认空）、`insertion_end`（`FRONT` 或 `REAR`，默认 `FRONT`）、`tilt_deg`（0）和 `ring_spacing_mm`（117）。试装采用水平同轴外壳和固定零俯仰夹具。评估穿入时须注意 Ø60 的零净空警示。

命令打印快照，可选写入新文件。重开时按绑定的 Project、实例和目录复算，拒绝改动过的快照。设计 BOM 引用一次自备光源并记录标称支承需求，采购 BOM 为空。

两个命令都可加 `--html FILE` 生成独立 Viewer 预览。用 `--html FILE --section` 沿光轴和两根隔柱轴剖开。快照和 HTML 分别写入不同的新文件。预览使用复算后的摆位，显示接触简模和隔柱外廓。

## 已复核的组件试装

可以单独摆放专用镜架、换螺柱核算镜座，或试装光阑、激光夹和套筒。
服务提供匹配的构型时，下面的命令会读取已校验的本地缓存。查看 `os-optics catalog mechanical show SKU`
返回的 `assembly.component`，部分零件仅支持组合试装。独立复核时，可用 `--library FILE --library-sha256 DIGEST`
或同时设置 `OS_OPTICS_COMPONENT_LIBRARY` 和 `OS_OPTICS_COMPONENT_SHA256`，并使用复核时的两份目录。
普通支撑的选型范围保持原样。

```sh
os-optics assembly plan component list
os-optics assembly plan component list --kind fixed_lens --match '{"identity":{"holds":{"size_mm":12.7}}}'
os-optics assembly plan component show SKU
os-optics assembly plan component show SKU --case ID --request-out request.json
os-optics assembly plan component solve SKU --case ID --request request.json --out trial.json
os-optics assembly plan component reopen trial.json
```

将 `SKU` 和 `ID` 换成查询返回的料号和该款 `case_ids` 中的一个构型。输出请用新文件。
`--match` 按原件 `identity` 和构型请求 `request` 中指定的字段筛选，数组需要完全一致。
换压圈后还要核对 `result.seat.clear_aperture_mm` 的有效净孔。`show` 列出条件、限制和拒绝原因。
已知光路遮挡、光束越界或超出标称夹径的构型不能选。拒绝时退出码为 65，可查看
`error.details.alternatives` 中的其他构型。换件须符合用户的锁定条件。可选的 `--request` 必须与整份构型请求一致。

有匹配的 `project_target` 时，用 `--project design.json --instance TARGET` 绑定项目，重开时再传
同一份 `--project design.json`。仅带参考项目的构型可用 `--project-out`。可选的 `--request`
须与绑定后的有效请求一致。固定座按实际镜片的曲面重算接触和压圈余量，单件结果中的试板、轴高和孔位仅用于局部验证。
套筒和筒夹读取项目透镜，光阑读取圆形光阑实例。激光夹仍需确认外壳假设。自由观察面允许平移和绕竖轴旋转，
开口镜架还须保持光束和试件的相对位置与参数。观察屏可用 `--place --beam-mm D` 核算水平入射的假设光斑，
可选 `--spot-yz-mm U V` 指定光斑相对屏中心的偏移。端点由观察面确定，未验证探测响应和落板支撑。

`solve` 和 `reopen` 退出码 0 表示计算完成。快照范围为 `COMPONENT_PREVIEW_ONLY`，状态保留 `INCOMPLETE`。
查看 `case.conditions`、`case.exclusions` 和 `result.design_bom` 了解假设、虚拟件和所需配件。
采购清单为空。整束通光、实物配合与范围外的碰撞仍待验证。重开时重新计算并比对整份快照，输入或结果变化会被拒绝。

### 单个接口计算

可用相同命令查询已同步的接口，也可指定单独审核的接口库和独立确认的 SHA-256。先检查返回的 `scope`。
当范围是 `INTERFACE_ONLY`，可以用 `component list --kind stage_pattern` 查台面孔组，或用
`component list --kind jaw_contact --match '{"request":{"diameter_mm":25}}'` 查指定爪位。
先读 `component show SKU`，选取符合约束的构型，再按上文求解和重开。支持目录圆片的接口可读取 Project
中的原始直径和厚度，禁止同时传 `--thickness-mm`。仍须满足审核过的爪位、压圈及接触面条件。

结合构型条件和排除项读取 `result.fit`。例如，台面孔组对齐时，探测端仍可未知。三爪只计算指定开口和
已核厚度。还可核对名义平片落座、原圈位试片、双圈轴向占用、虚拟方块倒角和槽内螺帽间隙。
禁止外推调节范围、擅自换件或补成支撑链。快照保留 `INCOMPLETE`，结果中
`collision_status=NOT_RUN`、`physical_fit=UNVERIFIED`，采购清单为空。

立方体座模型有版本冲突时，仅当已核试装库明确绑定选定文件和试块构型，才可计算该虚拟方块的位置。
请读取 `result.fit.model_version_conflict` 和 `result.fit.reference_sha256`。摆位保留
`MODEL_VERSION_CONFLICT` 警告。这项计算仅适用于指定试块，不能据此认定实物适配或开放普通选型。

#### 有条件的局部试装

运行 `os-optics assembly plan component solve SKU --case ID --place --out local.json`，在指定接口摆放试件。
用 `os-optics assembly plan component reopen local.json` 重算。结果范围为 `LOCAL_PLACEMENT`。
先看 `result.placement.host_sku` 和 `frame`，再读 `bodies[].position_mm` 和 `quaternion_wxyz`。
坐标相对镜架、位移台或可用轴向空间的中点给出。试片和压圈以中心定位，轴向为局部 X。
底槽构型只摆空架。四孔构型把转接板的局部 +Z 对齐台面输出法向。

当 `component show` 返回 `local_placement.thickness_override=true`，可用 `--place --thickness-mm 3.98`
指定平片厚度。引擎在所选平片座、对置双圈或固定爪位下重算轴向余量。直径、爪角、圈数、垫片等条件保持锁定。
传入的 `--request` 必须完整匹配实际 `case.request`。改变厚度时，`case.reference` 保留原始输入和条件。
原接触记录只适用于复核过的厚度。例如爪位上限为 4 mm，未测过的 3.98 mm 试片余 0.02 mm，
会提示 `JAW_CONTACT_UNVERIFIED`。4.01 mm 试片会因 `ARM_INTERFERENCE` 被拒绝。

`ring_stack` 采用两枚假设配备的压圈，工作面相对，以平片中心 `DISC_CENTER` 定位。
主架与压圈的名义螺纹须分别匹配转接环。改变 `--thickness-mm` 可重算所需轴向空间
`result.fit.required_span_mm`。环体实际厚度、随附圈数与螺纹啮合仍待核。

`screen_spot` 可用 `--place --endpoint-mm 100 10 50 --spot-yz-mm 2 -3 --beam-mm 4`。
前三个数是光斑中心在屏板前表面的位置，接着是光斑中心相对屏心的 Y、Z 偏移，末项是圆斑直径。
单位为 mm，未指定的值沿用参考构型。沿 +X 正入射时，本例前表面中心为 (100, 8, 53)，
屏板中心再沿 +X 移半个板厚。圆斑须完整落在矩形内，允许贴边。触及夹具投影包围框时返回
`FRONT_SHADOW_RISK`，提示需要复核。试摆只放屏板，不推断支撑件。

检查 `result.placement.warnings` 和 `case.exclusions`。摆位只覆盖局部尺寸。整机碰撞、通光、锁紧和承载
仍待验证。状态保留 `INCOMPLETE`，采购清单为空。

## 在同一块板上组合试装

需要让专用组件与普通支撑共用板孔和空间时，使用 `os-optics assembly plan compose`。组合试装有独立的修订历史，
原计划只读。用 `list` 查询当前光学、机械目录提供的构型。
独立复核时可加 `--library FILE --library-sha256 DIGEST` 并使用对应的两份目录。各组件和接口库独立校验。

```bash
os-optics assembly plan compose list
os-optics assembly plan compose list --sku SKU
os-optics assembly plan compose solve --request request.json --out first.json --html trial.html
os-optics assembly plan compose edit first.json --expected-base "$FIRST_DIGEST" --request next.json --out second.json
os-optics assembly plan compose reopen second.json
```

已有装配计划时，每条命令都加 `--plan PLAN`，将查询结果的 `bindings.base_digest` 填到每次请求的 `base_digest`。
也可以只选一块目录板。下面的板号、构型名和操作名需换成审核库给出的实际值。只列入用户允许的操作。

普通求解只定位了目录光学件时，先读摘要中的 `support_search.instances`，再按实例检测已有板上的候选。

```bash
os-optics assembly plan compose list --plan PLAN --instance ID
os-optics assembly plan compose solve --plan PLAN --request request.json --out bound.json --html trial.html
os-optics assembly plan compose reopen bound.json --plan PLAN
```

将返回的 `board_sku` 和 `bindings.base_digest` 写入请求。在 `require_board: true` 的组里使用返回的
`choice`，把 `requires` 中确实获准的操作写入 `approve`。无匹配时查 `rejected`。预筛不改计划。
成功的组合会给原实例增加支撑，保留原料号、位姿和已有支撑。省略 `grid` 可搜索压叉可达的孔位，
给定孔位后不得移动。明确允许 `RESELECT_SUPPORT` 才能为镜座和圆片接口改选杆座，或为套筒和光阑改选支杆及杆座。
镜座和圆片接口另用 `RESELECT_POST` 授权换杆。换杆后重新核对螺柱、杆端、插深和碰撞体，在 `post_fit` 复核假设。
套筒和光阑靠近板边时，逐孔核算压叉实际朝向、肩部和已知螺钉头的占地，越界的朝向仍会被拒绝。

可订购但目录未提供装配的裸片，可用 `component solve` 或 `compose list --instance ID` 加
`--geometry-only` 单独核算固定座和适用的平片接口。共板请求须在 `approve` 中列出 `GEOMETRY_ONLY`。
这种几何预演不改变装配服务和采购资格。分别报告名义摆位、几何预演、空架、单件检查与实物验收状态。

裸平片小于旋转座标称直径时，`compose list --plan PLAN --instance ID --geometry-only` 还可返回
`centering_sleeve`。检查 `fit.sleeve`、挡肩、插深、径向压边和通光余量。只有获准时才保留该
`choice` 并批准 `GEOMETRY_ONLY` 和 `ASSUMED_CENTERING_SLEEVE`。自备套单列且无目录料号。
预演按名义零间隙定位，加工、轴向夹持、同步旋转、锁紧和全程净空仍待核验。

新组合快照采用 1.1。重开 1.0 时沿用原搜索顺序和碰撞规则，编辑时保留历史修订。需要跨组合版本
只读复核时，管理员可将 `OPENSCI_ASSEMBLY_ARCHIVE` 设为可信清单的绝对路径。文件为原始
`assembly_catalog` 描述符组成的 JSON 数组，须同时保留与摘要匹配的缓存。只有 `compose reopen`
和 `view --composition` 可按原摘要选择归档。光学与机械文件必须匹配。即使传入 `--fetch-display`，归档预览也保持离线，可使用本机匹配的客户模型。归档 HTML 使用简模。
新求解使用当前组合目录。

```json
{
  "board_sku": "BOARD-SKU",
  "occupied": [[2, 4]],
  "groups": [{
    "id": "source",
    "locked": true,
    "require_board": true,
    "choices": [{"recipe": "clamped-source", "approve": ["TEST_HOUSING", "SUPPORT_SPACER"]}]
  }]
}
```

- 用 `list --sku SKU` 查配件变更、尺寸和限制。夹具绑定指定的 `instance` 或构型自带的光源。可用 `holes` 锁住两根隔柱的孔，出光口位置固定。
- 每组给出一个或多个准许的选择。`occupied` 是从零开始的板孔下标。支撑杆和参考底座可用 `grid` 指定固定孔或中心。
  位移台可指定四孔 `holes`、轴位 `positions_mm` 或锚点 `target_anchor_mm`。在有审核依据的选择坐标系内可用
  `auto_holes` 授权自动选孔。台面另用 `occupied_output_uv_mm` 占孔。实际转接板会替换示意板。
- `obstacles_mm` 每个禁区给六个数，依次为最小和最大 XYZ。`budget` 限制尝试的组合数。先排锁定组，重试前释放上次的孔和空间。预算耗尽时仍有未试的选择。
- 修改时提交完整新请求。锁定组保留已选构型、选项、板及摆位。撤销时重开上一份文件。重开逐次重算历史。失败不会覆盖旧文件。
- 按组读取 `scope`。设 `require_board` 为真时，仅对中、虚拟诊断或仅局部配合会返回缺少的连接输入。空架与参考底座仍有各自限制。
  `design_bom.local_only` 单列未上板件。Viewer 使用名义模型、包络和基准标记。判断前先读 `screening.risks` 和 `screening.unverified`。

同一料号可以另有 `ASSUMED_REFERENCE` 参考构型。先读 `missing`、`reference.warnings` 和
`reference.parameters`。每个参数列出数值、依据类型与来源。类型分别为规格、测量、选定、
推断、假设及推算。`uses_assumptions=true` 表示计算结果依赖假设。

用户允许假设连接时，在 `choices` 中明确选择该参考构型，把 `REFERENCE_ASSEMBLY` 和其余获准操作
写入 `approve`。请求不能改写尺寸或证据。此时 `require_board` 可接受经过假设接口的板侧路径。
结果保留原始缺项，设计清单用 `placement_basis` 标记，Viewer 标出假设连接。要求确认实物配合时
应排除这类构型。原构型仍按原条件求解。

独立屏板试装根据所选板孔和支撑高度计算屏位。指定 `target_endpoint_mm` 可强制要求前表面光斑位置，
若与计算结果冲突则拒绝。此构型只接受独立板，不能移动既有 Project。台上转接环随台面移动，
放置前撤掉原镜架的试片和压圈。

退出码 0 只说明完成试算，状态仍为 `INCOMPLETE`，禁止导出采购清单。静态碰撞、光学性能、螺纹啮合、承载与实物安装分别核实。

### 终面接收件

从确认的 Project 和运行开始。中间透明采样面保持通光。随设备移动的观察面由原设备负责。
自由吸收面按观察面 ID 查询，需有有限孔径和从正面到达终点的入射段。观察面的局部 +Z 沿入射方向。
按有效区中心（含面内偏移）和覆盖孔径的外接圆核对范围。实际光斑尺寸另从光学结果读取。

```sh
os-optics assembly plan compose list --plan PLAN --observation OBS_ID
```

- `target` 给出板坐标目标，`recipes` 为居中试摆的直立屏，`rejected` 记录拒绝原因，
  `adapters` 列出未带探头的台体候选。选定后将组标记为 `require_board: true`，放回整板求解。
  `facing_yaw_deg` 仅列出朝向符合入射方向的角度，空列表表示没有可用朝向。另需检查孔位、行程和空间。
- 水平光路可用屏板候选中的 `observation` 和含 `PROJECT_SCREEN` 的批准项，原独立示例光斑不参与。
  只把获准项写入 `approve`。可用 `spot_yz_mm` 调整屏板位置，保持光学终点不动。
  两个正值分别表示目标位于屏心的局部 +Y 侧及上方。检查夹具阴影、边缘余量、插深和孔位。
  换杆座和换杆分别需要 `RESELECT_SUPPORT` 和 `RESELECT_POST`。
- 先试台体和转接板时，在请求顶层设 `"check_receivers":true`，用 `stage_targets` 把台组对应到观察面。
  从 `screening.detector_offsets` 读 `target_uvn_mm`，即目标相对板外表面沿 U、V、外法向的位移。
  接收件正面朝向光源时，`incident_uvn` 应为 [0, 0, −1]。方向有误时换台型或偏航角。

自备件试装在台体 choice 的原有许可中加入 `ASSUMED_RECEIVER`，在同一 choice 增加 `receiver` 对象。
以下对象示例假设相机受光面位于机身前端，机身深 12 mm，背后另垫 5 mm。

```json
{"kind":"CAMERA","size_mm":[26,26,12],"active_size_mm":[8,8],"offset_uv_mm":[0,0],"spacer_mm":5}
```

自备件类型有 `CAMERA`、`POWER_SENSOR`、`BEAM_PROFILER`、`SCREEN`。指定宽、高、深及居中的矩形感光区，
圆形感光区改填 `active_diameter_mm`。目录屏只填 `kind: SCREEN`、`sku` 和偏置、垫高，不填尺寸，
另需批准 `REPLACE_SCREEN_SUPPORT`，原配支撑从试装中拆下。两种安装均按假设连接处理。
面内偏置和垫高默认均为零。受光面距转接板外表面的距离为垫高加机身深度。
零垫高要求背面与转接板有重合。正垫高增加连接两处接触面的托架包络。

放置接收件会自动启用 `screening.receivers`，显式开启 `check_receivers` 可提前检查尚未安装的终面。
区分未安排 `UNASSIGNED`、空转接板 `ADAPTER_ONLY`、已关联设备 `DEVICE_BOUND` 和接收件预演 `RECEIVER_PREVIEW`。
同时查看各组 `receiver`、整板风险和设计清单。窗口、感光面内缩、整束通光、真实响应、孔位配合、承载和全行程另验。

### 带镜预演和逐件允许偏差

用 `os-optics catalog mechanical show SKU` 查看该料号在当前组合目录中的 `part_settings`。
未配置的预演额度为零。普通镜座按 `holds.size_tolerance_mm` 初筛公称规格。

| 字段 | 组合计算中的用途 |
| --- | --- |
| `entry_diameter_mm` | 所选螺纹版本的推算入口允许差，按直径计算。 |
| `thickness_mm` | 带镜构型的轴向名义上限允许差，仍须有实际接触面。 |
| `envelope_mm` | 单个静态筛查外形的单边偏差，按参与的筛查外形相加。 |
| `neutral_bounds_mm` | 静止旋转座的 CAD 局部外形，供粗包络重叠时复查分离。 |

对未装入镜座的项目实例查询 `compose list --plan PLAN --instance ID`。保留返回的
`choice` 和 `project_seat: true`，逐项确认允许的假设。原来的空架、平片用途仍可单独选择。
反射镜按反射面、实际厚度和假设的前后压环计算。分束光路需绑定运行并启用 `check_openings`，
分别检查进出光路。曲面透镜按处方计算承肩与压环接触点。在 `fit.thread_entries` 中核对
选用版本的 `gap_mm`、`allowance_mm`、`basis` 和判定。超差的版本不可用。

重开后同时看 `screening.risks` 和 `screening.refinements`。容差带内的接触仍需核实。
误差设置不允许错片、缺少搭边、遮挡、抢孔或刚性碰撞。带镜结果限于 `GEOMETRY_ONLY`，
实物过孔、压紧、防脱、锁紧、承载和调节范围需另验。

### 编辑前比较支撑方案

```bash
os-optics catalog mechanical list --optic-diameter 25
os-optics assembly plan alternatives PLAN --instance ID --mount SKU
os-optics assembly plan alternatives PLAN --instance ID --fixations
```

按直径初筛会检查圆片座标称尺寸及公差、自定心架额定范围和参考座直径。接触、厚度与装配资格需另核。
`--holds-size` 仍按 `holds.size_mm` 标称值过滤。换座前用 `catalog mechanical show SKU` 核对该件是否只能用于组合。

对已经用普通链固定的实例，可比较其他可达孔，或重复指定 `--mount` 试换镜架并重配支撑。每个候选都从同一
`base_digest` 独立执行普通编辑检查。核对候选硬件、孔位和 `ranges` 的方向、上下限与调节方式。
保留用户指定的孔和料号。采纳一项时将该项 `ops` 数组存为文件，执行
`assembly plan edit PLAN --ops OPS.json --expect-base DIGEST --require-check`，核对 `result_digest`。
这一步只检查普通方案，随后须重新查组合并复算。

对仅定位的实例，查 `optic_dimensions` 和每个被拒选择的 `diagnosis`。
`base_supports` 将冲突件关联到光学实例及固定孔，计数为各次失败中出现的次数，同一件可能重复。
组间冲突时，可在组合请求中用正整数 `order_budget` 指定最多尝试的排布顺序数，含初始顺序。
受阻组可提前到与其冲突的未锁组之前，找到可行顺序就停止。所有顺序保留原选择、授权和固定孔，
共用显式指定的 `budget`。核对 `search.orders` 和原始失败记录。耗尽预算时仍可能有未试的方案。
省略 `order_budget` 时沿用原单一顺序。

每种顺序下，求解器会穿插试用不同的已授权构型和各组备选。前序相同且已失败时，改变后续零件无法
修复这一处失败。此类组合计入 `skipped`，不再消耗尝试次数。成功看 `search`，失败看 `error.details`。
已开始的顺序满足 `allowed = attempts + skipped + untested`。失败项的 `choice_index` 是该组输入选项
从零开始的序号。指定位置的台体或载荷受阻时，可查看首个阻挡件。`ATTEMPT_LIMIT` 表示实际尝试次数
用尽，`ORDER_LIMIT` 表示排布顺序数用尽，待试顺序另看 `pending_orders`。`EXHAUSTIVE` 只覆盖已试
顺序下给定的选择，`OPTIMAL` 表示评分达到下界。省略 `budget` 时不另设组合次数限制。

有同心圆底座尺寸证据的直立杆座，在方框相交后按底座圆形复核。旋钮、压叉、其他外形及缺证据的
底座仍按各自包络检查。位移台运动仍检查扫过的空间。

若换座被拒，`details.reason` 中的 `NOT_IN_BASE_CATALOG` 表示常规目录无此型号，
可再查组合目录。`COLLISION_PROFILE_NOT_SOLID` 表示常规支撑缺少可用的实体碰撞数据。
启用 `check_openings` 后，自定心架仅在目录提供整架同轴量规证据、直径、厚度、肩位和爪角匹配时
采用实测净孔。偏心与斜入保留风险。未给出依据时仍按外包络检查。轴线通过不代表整束通过或夹持已验证。

### 整板联合优化

先完成普通方案的检查，再用它的摘要绑定组合请求。优化会在新目录保存方案分支。它不继承其他组合快照的锁，
请重新列明要保留的各组、获准动作、孔位和可选构型。假设已有 `request.json`，其中 `source` 组指定了一种
允许使用的夹架构型和光源 `instance`，可运行下列命令。

```bash
jq '{composition: (. + {check_openings:true}), frame_budget:12,
     align_source:{group:"source",radius_mm:8}}' request.json > search.json
os-optics assembly plan compose optimize --plan PLAN --request search.json --out NEW
os-optics assembly plan check NEW/plan
os-optics assembly plan compose reopen NEW/composition.json --plan NEW/plan
os-optics view NEW/plan --composition NEW/composition.json --fetch-display
```

- 省略 `align_source` 时只尝试给定基准。指定后，按两只夹架底脚和夹持范围，在每个基准的给定半径内寻找 XY 平移。
  光源外壳和垫柱假设需单独授权。
- `frames` 默认使用当前基准。也可逐项指定绝对平移 `translation_mm` 和偏航角 `yaw_deg`。单项的
  `clear_fixations` 为组合附件腾出指定孔。外层 `keep_fixations` 用底座的一体叉座或独立压板 ID 保留固定孔。
  此操作暂不移动已绑定的原生位移台、独立保留包络或多孔固定。
- 在 `composition` 里给出位移台组名到观察面 ID 的映射 `stage_targets`，例如 `{"receiver":"image"}`。
  用多个选项列出可用位移台方案。风险相同的组合先比较最远端距离，再比较距离之和。
  `screening.detector_offsets` 返回每块转接板外表面基准到目标的板坐标差。载具和实际探测头仍需单独验收。
- 在组合中启用 `check_openings` 检查已支持的开口。分束光路先用 `derive --run` 或 `run-optics`
  绑定完整运行。所有分支与当前设计一一对应时，`screening.chief_axes` 列出对应路径，组合检查和
  Viewer 都会计入分束板两面的折射。此时开口标记为 `RUN_CHIEF_AXIS_ONLY`。旧计划、单独的验证记录、
  路径不完整、过期或匹配有歧义时仍用 `NOMINAL_AXIS_ONLY`。重新绑定后用新的 `base_digest` 求解，
  旧快照仍配原计划。结合告警阅读 `screening.openings`，余量为正仅说明轴线通过，整束通光仍需验证。
- `NEW/optimization.json` 记录每次尝试、评分或拒绝原因及选中的零基序号。`frame_budget` 限制尝试的基准数，
  `composition.budget` 限制每个基准试用的组合数。检查 `truncated`。结论限于实际搜索的候选，组合保留试装状态。

## 手动位移台试摆

`translation-stage`、`iris`、`laser-clamp` 和 `tube` 可直接使用当前唯一的机械目录。配置了多个来源时，用 `--mechanical FILE` 指定其中一份。`tube` 还可按 Project 或当前版本查找光学目录。重开快照时需要同一份目录。

让规划器自动选择台型和四个板孔时，将 `BOARD_SKU` 替换为目录里的面包板料号，将请求保存为 `select.json`。

```json
{"select":{"board_sku":"BOARD_SKU","payload":"VIRTUAL_PLATE_50X50X8","required_normal":"+Z",
           "local_axes":["X","Y"],"quaternion_wxyz":[1,0,0,0]}}
```

```sh
os-optics assembly plan translation-stage --request select.json --out trial.json --html trial.html
os-optics assembly plan translation-stage --request select.json --reopen trial.json
```

在 `select` 里加入 `stage_sku`、`yaw_deg` 或 `holes` 可分别锁定型号、朝向或板孔。使用 1.3 内嵌几何时，规划器按各层运动路径扫过台体参考外包框，遇到出板或与指定障碍重叠会尝试其他未锁定的方案。外包框偏保守，可能拒绝实物能放下的姿态。结果仅供组件试摆，采购 BOM 为空。普通静态支撑链不会选取这些初筛部件。

纯 Z 升降台用 `local_axes: ["Z"]` 与朝上的工作面选型。通用计划请求显式设置
`assume_reference_at_min: true` 时，参考位作为预览行程下界，正向可移至标称总行程，
并在计划中记录 `PREVIEW_ASSUMPTION`。省略该字段时仅可定位到参考位，计划没有
可调范围。中位工况选项适用于原有位移台。

虚拟载荷板的四个孔都必须在对孔容差内匹配 M6 螺孔。缺孔或对应螺纹不匹配时，
放置返回 `PAYLOAD_PATTERN_MISMATCH`，该工况无法生成 BOM。

以下示例使用本地 1.2 机械目录指定台型和孔位。将请求保存为 `stage.json`。四个零基板孔组成边长 50 mm 的方阵。虚拟载荷板尺寸为 50 × 50 × 8 mm，四个 Ø6.6 mm 通孔组成边长 25 mm 的方阵。

```json
{
  "stage_sku": "STAGE_SKU",
  "board_sku": "BOARD_SKU",
  "holes": [[6,4],[6,6],[8,4],[8,6]],
  "payload": "VIRTUAL_PLATE_50X50X8",
  "reference_from_min_mm": {"lower": 12.5, "upper": 12.5},
  "positions_mm": {"lower": 10, "upper": 10},
  "order": ["upper", "lower"],
  "obstacles": [{"min_mm": [216,112,40], "max_mm": [223,119,59]}]
}
```

```sh
os-optics assembly plan translation-stage --mechanical mechanical.json --request stage.json --out plan.json --html stage.html
os-optics assembly plan translation-stage --mechanical mechanical.json --request stage.json --reopen plan.json
```

`start_positions_mm` 和 `positions_mm` 分别指定起点和目标，单位为 mm，均从 CAD 参考姿态量起。两张表各自省略的轴取零。非零轴位需要显式给出参考姿态距下限的假设值 `reference_from_min_mm`。每轴总行程 25 mm。示例采用中位假设和底座坐标正向。XY 使用下层和上层两个键。`order` 必须列出全部轴且不重复，默认从下层向上层调节。

`yaw_deg` 支持绕板面 +Z 旋转 0、90、180、270 度。`occupied` 列出已占板孔。`required_axes` 按世界轴筛选，`required_normal` 指定带正负号的世界面法向。仅支持手动调节、从上方装入底座螺钉。要求确认锁紧或使用辅助孔时拒绝。

示例先动上层可绕开红色障碍。调换顺序会返回 `PATH_COLLISION`。逐段检查虚拟载荷实心外包框和世界坐标下的固定障碍。`preview_risks` 提示位移台简模可能与邻件干涉或超出板边。紧固、工具空间、承载和整机净空均待核。设计 BOM 只计一台，采购 BOM 为空。

可另加 `--project reference.json --observation P --project-out trial.json`。观察面原点须与 CAD 参考姿态下的载荷外表面中心重合。只平移所选观察面，保持其方向和未绑定对象不变。对新副本重新运行光学计算。重开时仍需提供原始请求、目录及原来绑定的 Project 和观察面编号。输出路径须互异且不存在。

## 在通用计划中选择手动位移台

准备一份本地 1.2 机械目录和一个独立观察面。将以下需求存为 `request.json`。示例 Project 中观察面 P 位于 (187.48799, 137.5, 46) mm，四元数为 (0.5, 0.5, 0.5, 0.5)。局部 X、Z 分别沿世界 Y、X，载荷面法向要求为世界 +Z。

```json
{
  "observation_id": "P", "board_sku": "BOARD_SKU",
  "payload": "VIRTUAL_PLATE_50X50X8", "local_axes": ["X", "Z"],
  "required_normal": "+Z", "assume_midstroke": true
}
```


```sh
os-optics assembly plan derive reference.json --out stage-plan --translation-stage request.json --mechanical mechanical.json --catalog optical.json
os-optics assembly plan show stage-plan --items --mechanical mechanical.json --catalog optical.json
os-optics assembly plan edit stage-plan --op '{"op":"adjust","item_id":"stg-1","range_id":"rng-stg-1-upper","delta":2}' --mechanical mechanical.json --catalog optical.json --write-project moved.json
os-optics assembly plan check stage-plan --mechanical mechanical.json --catalog optical.json
os-optics view stage-plan --mechanical mechanical.json --catalog optical.json --write-html stage.html
```

以上计划命令在写入或查看 `INCOMPLETE` 计划时返回 2。旧版预览包无法表达各层运动，整机布局校验仍为未知。原生视图仅展示台组件，无法通过 `--finding` 定位整机检查项。设计 BOM 包含位移台，采购导出禁用。

显式请求表示接受虚拟载荷板。没有光学支撑链时，设计坐标采用板上坐标，可另加光束高度。已有链时沿用原装配坐标、占孔和链包络。不填 `stage_sku`、`holes` 和 `yaw_deg` 即可搜索。优先选择轴数较少、所需位移较小、底座较靠近板中心的组合。接受中位假设后可按名义 ±12.5 mm 试摆，否则仅支持 CAD 参考位。

按返回的行程编号调节。`adjust` 固定底座，Project 里只移动绑定观察面，光学结果需重算。`set_hardware` 按当前锚点重新匹配新型号。`set_fixation` 指定四孔中索引最小的角孔，可另给整 90° 的转角。重开会回放编辑并复核行程与碰撞，编辑失败时保留上一版。

## 复核装配顺序

先运行 `assembly plan check`，确认光学结果有效、布局检查通过。使用经过复核的本地证据，提供计划标识、修订号、内容与 BOM 摘要、毫米外廓、支撑依赖、运动偏移以及几何组与供货单元的完整映射。附加同版场景可生成离线 Viewer。摘要只用于发现文件变更，几何本身仍需独立核实。

```bash
os-optics assembly plan sequence PLAN --evidence envelopes.json --request request.json --scene scene.json --out trial
```

请求采用 `opensci.sequence_request/1`，绑定计划摘要和证据文件的 SHA-256。entry 为 AUTO 或已提供的方向名，installed_prefix 为按顺序完成的步骤名，measurements 为实测值对象。allow_reorder 必须是布尔值，仅在授权后开启。输出到新目录。退出 0 表示有条件预览，2 表示受阻且无可执行步骤或 Viewer，65 表示证据过期或输入无效。几何变化后重建证据。不得据此确认实装或发起采购。

仅有光学定位点的自备光源可在证据的 `source_anchors` 中逐件声明。只接受未采购的 CUSTOMER_LIGHT_SOURCE。保留 BOM 数量，并通过 `unmodelled_sources` 返回未检查外壳和安装路径的光源。存在外壳时应提供对应几何，不能同时声明为定位点。

每个步骤的 `members` 和 `requires` 均为字符串数组。几何成员与供货单元同名时必须映射到自身。一个套件的多个别名应在同一步装入。计划中有支撑关系的两个零件可以同组安装，分组时必须通过直接或间接的 `requires` 先安装支撑件，以免重排时颠倒顺序。

按设计 BOM 的供货来源和采购数量填报 `units`。OPENSCI 全选时为 `native_selected`，未选时为 `native_unselected`。只有 CUSTOMER_OWNED 且未采购的零件使用 `customer_owned`。来源未定、同一行部分选购或含备件时，顺序命令拒绝预览。
