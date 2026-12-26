# 本地装配方案

[用户指南](README.md) · [English](../en/assembly-plan.md) · 简体中文

本地装配方案说明你的 Project 如何搭建在面包板上：每个光学元件装在哪个镜架里、立在哪根立杆上、插在哪个杆座里、固定在哪个面包板孔上，每个零件由谁提供，以及你要购买什么。`os-optics assembly plan` 在你的电脑上推导、编辑、检查并绘制方案，不需要 OpenSci 账户令牌，也不建立任何网络连接。它的输入是 Project、[公开光学目录](catalog.md)和[公开机械目录](mechanical-catalog.md)。

方案每次改变都会重新检查。每个修订版都会保留，因此你可以重新打开、比较并回到任何一个修订版。方案就绪后，它写出的采购 BOM 正是 `os-optics order quote` 发送的文件（见[继续到硬件](hardware.md)）。

## 推导方案

```bash
os-optics catalog sync                  # 或：os-optics catalog import FILE（光学与机械目录版本）
os-optics project example --kind focus > project.json
os-optics assembly plan derive project.json --out plan
```

`derive` 在设计高度为每个目录光学元件选择镜架、立杆和杆座，并把杆座转向能容纳整个布局的最小面包板上最近的空闲孔。你自备的部件保留设计位置。对于已知外形的光学元件，方案会预留空间。没有合适的硬件时仍会写出方案，并在发现项中说明原因。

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

用 `--from` 推导的方案保留基础方案的 `plan_id` 和条目 ID，其 `content_digest` 不同。配置运行把每个配置的运行放在 `RUN_DIR/configurations/<id>`，旁边是它运行的 `project.json`：把该目录作为 `--run`。整个运行目录作为方案的运行会被拒绝（`RUN_HAS_CONFIGURATIONS`，退出码 65），其 `details.next` 给出每个配置的目录，并重复被拒绝命令的设置、`--plan-id`、`--tolerance`、`--catalog` 和 `--mechanical`。

也可以直接为某一配置推导方案：`derive project.json --configuration config-1` 按该配置的几何（其元件位姿，与 `project run --configuration config-1` 运行的相同）推导方案；此时 `--run` 可以是整个 `RUN_DIR`（绑定其中 `configurations/config-1` 的运行），也可以是该配置自己的运行。Project 未声明的配置 ID，或对不含配置的 Project 使用 `--configuration`，会被拒绝（`CONFIGURATION_UNKNOWN`，退出码 65）；`RUN_DIR` 中没有该配置已完成的运行时，以 `RUN_HAS_CONFIGURATIONS` 拒绝。

```bash
os-optics assembly plan derive project.json --configuration config-1 --run RUN_DIR --from plan --out plan-config-1
```

某一配置的方案在每个修订版中记录该配置（`bindings.project.configuration_id`）；用上面打印的命令，从 `RUN_DIR/configurations/<id>/project.json` 加 `--run RUN_DIR/configurations/<id>` 推导的方案也会记录。用 `--from` 从绑定同一 Project 的方案推导时保留其配置，编辑和 `run-optics` 也保留。`derive`、`show`、`check` 和 `edit` 的摘要、`check --json` 的 `plan`、每条 `history` 记录、设计 BOM 的 `plan` 以及采购 BOM 报告的 `source` 都以 `configuration_id` 给出该配置；采购 BOM 本身（`order quote` 发送的请求体）不含它。独立 Project 的方案、基础几何的方案以及在此字段之前写入的方案没有 `configuration_id`，重新打开时不变，digest 也相同。

打印的命令有三种形式：`next`（你的默认 shell 的文本）、`next_argv`（参数列表，供不经 shell 运行的 Agent 使用）和 `next_commands`（每个 shell 一组文本：`posix`，在 Windows 上还有 `powershell`；`next_shells` 说明 `next` 的文本适用于哪些 shell）。只需把 `RUN_DIR`、`NEW_PLAN_DIR_<id>`、`NEW_PLAN_DIR` 和 `DRAWING_DIR` 换成你自己的目录。在 `next` 或 `next_commands` 的文本中，使用不含空格和引号的名称或相对路径，例如 `run1` 或 `runs/zoom`：占位符可能是更长参数的开头（`RUN_DIR/configurations/config-1`），在那里加引号的路径在 Windows PowerShell 中不会保持为一个参数。目录路径含空格时，在 `next_argv` 的参数中替换占位符，并不经 shell 运行该列表；`preview.zip` 和 `BOM.json` 写在当前目录。这些命令带上你给出的 `--catalog` 和 `--mechanical` 文件，并重复方案记录的设置：客户光学平台（尺寸、孔距、边距、螺纹和指定的厚度）、光束高度、面包板尺寸上限、时间限制，以及仍归你所有的光学元件（`--customer-owned`；之后改为 OpenSci 供货的不会重复）。如果记录的设置无效，`next_note` 会指出该设置，并省略依赖它的命令。`os-optics view PLAN --catalog FILE` 只为这次查看读取同一个光学目录文件，不会导入它，也不会改变本设备的当前版本，因此打印的 `view` 带上你给出的 `--catalog`。含 `"` 的参数（JSON `--op`）的 PowerShell 文本按 PowerShell 版本和 `$PSNativeCommandArgumentPassing` 选择引号写法，因此在 Windows PowerShell 5.1 和 PowerShell 7 中都能运行；以 `\` 结尾且含空格的参数也是如此。没有 PowerShell 文本时（这样的参数含换行），所有文本只适用于 `posix`，`next_note` 会说明。

## 方案目录

| 条目 | 内容 |
| --- | --- |
| `revisions/r0001.json` ... | 每个修订版，写入后不再改变 |
| `plan.json` | 最新修订版（头版本）的副本 |
| `projects/<hash>.json` | 修订版所绑定的每个 Project |
| `mechanical/<sha256>.json` | 你自己的机械文档的副本，使方案可离线重新打开 |
| `runs/<hash>.json` | 每次绑定的光学运行的本地验证记录 |
| `history.jsonl` | 日志：每次推导、编辑或重新绑定一行，带操作 ID |

`os-optics assembly plan show PLAN` 先检查整个目录。`--items` 列出每个条目的供应方、采购、链、面包板孔和调整范围。`--revision N` 显示较早的修订版，`--json` 打印修订版文档。`history PLAN` 打印日志。

写入中断可能导致 `plan.json` 缺失或落后于日志。如果仅此副本不符，打开方案时会在写锁下再次核验目录，恢复副本并在标准错误流中报告恢复的修订号。
如果进程突然退出后留下 `plan.lock`，先等待使用该方案的命令结束。确认没有进程使用该方案后，才可移除遗留的锁文件，再运行 `os-optics assembly plan show PLAN`。
若副本无法写入，命令以 66 退出并给出恢复说明。确认所有写入进程均已停止后，将日志最后一条记录指定的修订文件（例如 `revisions/r0002.json`）复制到 `plan.json`。
若日志、修订文件或绑定的 Project 校验失败，命令以 66 退出，不会尝试上述修复。

每个条目都有稳定的 ID（`opt-1`、`mnt-1`、`pst-1`、`hld-1`、`brd-1`、`cmp-1`、`env-1`）。ID 不会被重复使用：替换零件的编辑保留其 ID，移除的零件的 ID 被注销。

## 检查方案

每个修订版都记录写入时所做的检查。`os-optics assembly plan check PLAN` 用当前的 Engine 和你现有的目录重新检查，保持各修订版不变。用 `--out FILE` 保存检查结果。检查包括：

- 每条链的接口：光学元件在镜架中（形状、尺寸、厚度范围、透射元件的通光孔径）、在 Project 的光束到达该元件的角度和偏移下镜架内孔与光束的间隙（内孔遮挡光束时为 `BEAM_CLIPPED_AT_INCIDENCE`，错误；只有按假定的通光孔径光束才能通过时为 `OBLIQUE_CLEARANCE_UNVERIFIED`，未知；推导按同一规则选择镜架）、镜架螺纹与立杆、立杆直径与杆座、插入深度及其闭合的高度、杆座螺纹与面包板；
- 布局：每个杆座位于其叉槽范围内的面包板孔上，孔不共用，声明的包络内没有任何零件。杆座叉槽朝向其孔但叉槽够不到该孔时（例如 `refix` 为 `KEEP_HOLE` 的 `move_optic` 之后），发现为 `RANGE_EXCEEDED`，并给出光学元件叉槽行程的 `range_id`；
- 放置：你自己放置的每个零件：本体（几何未知时为原点）低于面包板顶面（错误）；原点超出面包板（警告；光源可以放在其旁边）或高于硬件能达到的最高光束高度（警告）；
- 方案预览包的布局与碰撞检查：零件之间的干涉、零件超出面包板、光束轴被硬件遮挡；
- 供应与目录：无人提供的零件、OpenSci 不带镜架提供的光学元件、当前目录中缺失的标识；
- 调整：Project 保留而硬件未提供的每个自由度（`DOF_NOT_DELIVERED`，警告），`details.reason` 为 `NO_COMPATIBLE_HARDWARE`、`HARDWARE_DID_NOT_FIT`、`SLOT_NOT_ALONG_AXIS`，或 `NOT_COMBINABLE_WITH_OTHER_DOFS`（有兼容的镜架提供该自由度，但没有镜架能同时提供它和该光学元件保留的其他自由度）；
- 光学：绑定到方案的光学运行对其 Project 是否仍然有效，方案是否安装的是包含配置的 Project 的基础几何，以及你自己的零件中声明的光学模型（`optical_models`）没有说明光束从何处离开的每一个（`DECLARED_OPTIC_BEAM_PATH_UNDEFINED`，未知；`details.reason` 为 `FRAME_REQUIRED` 或 `PORTS_REQUIRED`，`details.fields` 给出需要声明的模型字段）。方案只保留该零件的位置，不知道光束经过它之后的路径。请声明模型的 `frame`（组合单元则声明 `ports`），再用 `--from` 重新推导。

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
| `set_hardware` | 替换镜架、立杆或杆座（`opensci_sku`，OS-MECH 或 USER-MECH） |
| `set_fixation` | 把杆座固定到另一个面包板孔（`hole: [i, j]`） |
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

## 预览、查看与绘图

```bash
os-optics assembly plan preview plan --out preview.zip      # 方案的装配预览包
os-optics view plan                                         # 在浏览器中按检查结果着色的 3D 装配
os-optics view plan --finding f-1a2b3c4d5e6f                # 聚焦某个发现项的零件
os-optics assembly plan draw plan --out drawing             # 你的设计的装配图（SVG 和 PDF）
```

预览包（清单 `3.1`）绑定到方案修订版及其设计 BOM。包含你自己的 `USER-MECH` 硬件的方案暂时没有预览包，但方案检查仍然运行。布局检查通过时 `draw` 写出详细装配图（schema `4.2`）。方案有方案级错误或未知发现项时拒绝绘图（`PLAN_HAS_FINDINGS`，并列出这些发现项）；加 `--diagnostic` 时对未通过的布局检查写出诊断图（退出码 2）。

查看 `derive` 摘要或 `check` 输出（含 `--json` 和 `--out`）中的 `drawable`，即可知道能否出图。状态为 `READY` 的方案也可能没有可标注的尺寸。例如，在 focus 示例中自行提供 L1 时，`drawable` 为 false，`remedy` 为 `SET_SUPPLY_OPENSCI`。只有能出图的方案才会在推导摘要中列出 `draw` 命令。`derive --json` 仍原样返回保存的修订版。

`drawable` 为 false 时，`drawing_refusal` 给出常规绘图的拒绝码。阻止绘图的方案发现项优先。缺少可标注尺寸时，`drawing_reason` 和 `remedy` 与下文的绘图错误详情一致。如果只有布局检查阻止绘图，`diagnostic_available` 为 true，可用 `draw --diagnostic` 生成诊断图。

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
| 65 | 命令因无效的 Project 或操作、缺少机械目录、`run-optics` 遇到 `CONFIGURATION_NOT_SELECTED`、`--run` 遇到 `RUN_HAS_CONFIGURATIONS`、`derive --configuration` 遇到 `CONFIGURATION_UNKNOWN` 或绘图被拒绝而停止。绘图拒绝包括 `PLAN_HAS_FINDINGS`、`DRAWING_NOTHING_TO_DIMENSION`、`PLAN_USER_HARDWARE_NOT_PROJECTABLE` 和未加 `--diagnostic` 时布局检查未通过。不会写入新修订版或图纸。打开方案时可能恢复 `plan.json`。 |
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
