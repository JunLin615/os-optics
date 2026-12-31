# 公开机械目录

[用户指南](README.md) · [English](../en/mechanical-catalog.md) · 简体中文

本地装配方案由两份公开目录推导。[光学目录](catalog.md)描述光学元件；机械目录描述承载它们的 OpenSci 镜架、立杆、杆座、叉形压板和面包板（`OS-MECH-*` 料号）。它是公开文档 `opensci.public_mechanical_catalog`，支持 `1.0`、`1.1`、`1.2`、`1.3` 和 `1.4`。每个料号列出：

- 种类以及中英文名称；
- 方案推导读取的工程参数，例如立杆的直径、长度和螺纹，镜架的中心高度、所夹持的光学元件和调整行程；
- 每项参数的依据（`DATASHEET`、`REVIEWED_REFERENCE`、`CAD_DERIVED`、`FAMILY_RULE` 或 `PREVIEW_ASSUMPTION`）；
- 供查看器使用的简单形状。

文档包含工程和预览数据，价格另行管理。

`1.0` 支持一体叉座。`1.1` 还支持台阶圆底杆座和独立叉形压板（`FORK_CLAMP`）。固定槽与随附螺钉归压板。引擎联合校验筒径、台阶、槽和面包板螺纹，并根据立杆两端的退让量、夹持接触覆盖深度和通孔深度计算每组杆筒的名义插深范围。标有 `PREVIEW_ASSUMPTION` 的结果仅供试装，不能证明夹持强度。

一个料号对应多个硬件变体时，目录给出一份标记为 `CONSERVATIVE` 的保守参数：外包络取最大，通光孔径和行程取最小，厚度和插入深度范围取最窄。各产品之间不同的参数列在 `profile.conservative_parameters` 中。

轴向止口决定安装位置。`profile.conservative_parameters` 中列有 `seat_stop_x_mm` 时，各变体没有共同的止口位置。自动选型会跳过该镜架（`MOUNT_SEAT_STOP_VARIES`），手动替换会报告同一规则下的 `INTERFACE_MISMATCH`。请为每个有数据支持的变体分配独立料号，配套记录该变体的止口、厚度范围、通光孔径、前后孔深和支撑几何。只有所有成员均为居中安装时，才可省略止口位置。

`1.2` 扩展了工程字段，引擎仍能读取 `1.0` 和 `1.1`。符合发布要求的 OpenSci `1.2` 文档可同步或导入。位移台、激光头夹、可调光阑、套筒夹和镜架镜片座等预览数据，通过 `--mechanical FILE` 显式传入本地文档。发布存储拒绝含这些预览数据的 `1.2` 文档。

`1.3` 在每个 OpenSci 料号的 `collision` 字段中记录校验等级、毫米单位的边界和可用的简化几何体。普通静态支撑求解只选用 `solid` 零件。`screen` 仅供初筛，`unverified` 表示尚未验证。试用目录可包含受限的预览零件。检查范围见[本地装配方案](assembly-plan.md)。

同一料号的面包板可能有多种厚度。`thickness_mm` 取最厚值，用于计算外包络。板边零件与支撑台面的间隙按 `collision.min_thickness_mm` 的最薄值检查。所有变体的板面都以 Z = 0 为基准。

显示几何使用独立的可选索引，绑定 OpenSci 机械版本和文档原始字节的 SHA-256。机械目录提供工程参数与简化预览形状。位移台的有序轴键定义 `base` 之后的运动体。Viewer 要求一套显示资产覆盖完整体链，无可用整套资产时整台回退为原生简模。Viewer 的用法见[本地装配方案](assembly-plan.md)。

## 获取目录

可直接运行 `os-optics catalog mechanical list`。默认情况下，首次列出或查询零件会获取当前目录，之后定期检查更新。状态查询、指定文件及已有方案绑定仍使用本地数据。需要立即刷新时可手动同步。

`os-optics catalog sync` 下载当前的光学目录版本。服务提供机械目录时，命令也下载当前的机械目录版本，校验其 SHA-256、大小和内容后启用。输出中的 `mechanical.outcome` 给出同步结果。

服务提供[组合试装](assembly-plan.md#在同一块板上组合试装)时，`mechanical.assembly_catalog` 会给出与两份目录摘要绑定的可选构型。同步会校验下载文件和内嵌组件库，之后可离线使用。当前两份目录没有匹配构型时，仍可推导普通装配计划。

服务不再列出组合构型或刷新失败时，同一对光学、机械目录仍可使用上次通过校验的构型。`NOT_OFFERED` 表示服务本次未提供。通过校验的更新可以提供新构型。已保存的组合若依赖更新前的库，请按[归档说明](assembly-plan.md#在同一块板上组合试装)重开。

`os-optics catalog mechanical list --json` 按料号合并展示，在 `assembly_catalog.choices` 中列出可选路径。简表及 `catalog mechanical show SKU` 的 `assembly` 字段也会列出试装入口。`catalog=ASSEMBLY` 的零件仅供试装，`MECHANICAL` 中的零件也可有额外的试装选项。需逐一核对选中构型的适用范围。试装通过不能证明普通支撑适配，也不授予采购权限。

同步成功后，查看 `mechanical.schema_version`。版本为 `1.3` 时，`mechanical.collision` 给出各类零件数量。运行 `os-optics catalog mechanical list` 可查看每个零件的 `collision_mode`。装配参数和碰撞几何随同一份目录下载。离线求解无需下载显示模型或安装 CAD 工具。

| 结果 | 含义 | 普通同步的退出码 |
| --- | --- | --- |
| `DOWNLOADED` | 已保存当前版本并设为当前使用。 | 0 |
| `ALREADY_STORED` | 本机已有当前版本，并已设为当前使用。 | 0 |
| `NOT_OFFERED` | 机械清单返回 HTTP 404，或光学镜像没有机械目录地址。 | 取决于光学同步 |
| `UNAVAILABLE` | 清单返回其他 4xx 响应，或连接失败、超时、服务端出错。标准错误输出会说明本机继续使用哪个版本。 | 取决于光学同步 |
| `FAILED` | 清单或文件无效、校验失败，或服务对清单中列出的文件返回 4xx 响应。 | 1 |

恢复旧方案时，请使用 `MECHANICAL_CATALOG_NOT_AVAILABLE` 中的版本号。例如，方案绑定了 `m1.0123456789ab`，可运行以下命令。

```bash
os-optics catalog sync --mechanical-release m1.0123456789ab
```

恢复指定版本时会跳过可选的显示索引。需要显示几何时，可通过 Viewer 获取。

清单中须仍有指定版本。命令保存该版本，保留已启用的机械目录，仅在本机尚未启用机械目录时才启用它。命令还会校验已启用的光学目录文件，损坏时重新下载同一版本。在新设备上，命令也会下载当前光学目录。输出中 `mechanical.mechanical_version` 是请求的版本，`mechanical.active` 是默认版本。无法取得指定版本或校验失败时，命令退出码为 1。可以同时传入光学目录的 `--release VERSION`。单独指定光学目录版本不影响机械目录。

使用静态镜像时，将 `OPENSCI_MECHANICAL_CATALOG_URL` 设为机械清单的 HTTPS 地址。清单的 `release_path_template` 从站点根目录开始，含一个 `{mechanical_version}`。例如，`https://example.org/parts/manifest.json` 可使用 `/parts/releases/{mechanical_version}.json`。只配置光学清单文件的镜像地址时，不会请求机械目录。仅本机地址支持明文 HTTP。

无法连接服务的计算机可以从文件导入版本。命令根据 schema 识别机械目录文档：

```bash
os-optics catalog import public_mechanical_catalog.json
```

以下命令也会在 `mechanical` 部分报告机械目录：

- `catalog status` 显示当前使用的版本和已存版本，不使用网络；
- `catalog check` 向服务查询当前版本；
- `catalog verify` 重新校验每个已存文件，有文件损坏时退出码为 66。

版本保存在目录存储中，即 `OPENSCI_CATALOG_DIR` 下的 `mechanical/`。每个版本只写入一次，之后不会被不同的内容替换。这些命令都不需要令牌。

## 使用自己的硬件

版本 `1.4` 扩展了 `1.2` 的 USER 文档。已建模的螺纹转换和探测器安装板分别使用 `THREAD_ADAPTER` 和 `DETECTOR_ADAPTER`。其他转接件用 `ADAPTER`，线夹等未建模的硬件用 `OTHER`。这两种通用零件记录名称、单一规格、颜色和显示图元，将 `basis` 留空。可用 `catalog mechanical list --kind ADAPTER` 或 `--kind OTHER` 查看。它们没有可供自动放置的接口参数。碰撞数据仍仅适用于 OpenSci `1.3`。

方案也可以使用你自己的硬件，用 USER 文档描述。在 USER 文档中：

- `publisher` 为 `USER`；
- 料号形如 `USER-MECH-*`；
- `mechanical_version` 是一个简短的小写标签；
- 没有 `policy`；
- `content_digest` 是文档自身的摘要。

`os-optics catalog mechanical seal FILE --out FILE` 填写 `content_digest`，并像 `--mechanical FILE` 那样检查文档。它把文档写成 osc1 规范字节（紧凑的 JSON，键按顺序排列）。不加 `--out` 时只输出报告。对 OPENSCI 文档或封装后仍无效的文档，退出码为 65；文件无法读取或写入时，退出码为 64。每次修改文档后都要重新封装。

方案按每份 USER 文档确切字节的 SHA-256 绑定它。因此 JSON API 的宿主应以文本或字节传入 USER 文档。以 JSON 对象传入的文档按其规范字节识别，也就是 `seal` 写出的字节。如果方案绑定的是同一 `mechanical_version` 的 USER 文档的其他字节，`check_assembly_plan`、`apply_assembly_plan_ops`、`assembly_plan_preview` 和 `assembly_plan_drawing` 会以 `MECHANICAL_CATALOG_INVALID`（`details.reason` 为 `USER_DOCUMENT_BYTES_REQUIRED`）拒绝该对象，不会重新绑定方案。

用 `--mechanical FILE` 传入。该选项可以重复使用：最多一份 OPENSCI 文档和八份 USER 文档，同一料号不能出现两次。也可以把文件列在 `OS_OPTICS_MECHANICAL_CATALOG` 中，用系统路径分隔符分隔（Windows 为 `;`，其他系统为 `:`）。

命令按以下顺序使用文档：

1. `--mechanical FILE` 文档；
2. 否则，`OS_OPTICS_MECHANICAL_CATALOG` 列出的文档；
3. 对方案而言，推导该方案时使用的 OPENSCI 版本，以及方案自带的 USER 文档副本；
4. 否则，本机当前使用的已存版本。

你指定的文档只替换同一发布方的文档。如果只指定 USER 文档，方案命令（包括 `assembly plan derive --from PLAN`）保留方案绑定的 OPENSCI 版本。如果只指定 OPENSCI 文档，方案保留自带的 USER 文档副本。

因此方案可以离线重新打开。

## 浏览目录

```bash
os-optics catalog mechanical list --kind MOUNT
os-optics catalog mechanical list --holds-size 25.4
os-optics catalog mechanical show OS-MECH-...
os-optics catalog mechanical status
```

各命令的作用如下：

- `list` 每个料号输出一条，含种类、名称、关键参数、参数类型和发布方。加 `--json` 时输出完整的料号文档。
- `show` 输出一个料号文档。料号不存在时退出码为 1。
- `status` 列出当前生效的文档和已存版本。

没有任何文档时，这些命令的退出码为 65（`list` 和 `show`）或 1（`status`），输出会说明如何获取。

显式本地 1.2 投影增加了 `LENS_TUBE` 与 `TUBE_CLAMP`，供[套筒试装](assembly-plan.md)使用。支杆需同时有可拆顶柱、上内孔匹配的证据。标注孔深不能证明有效牙深。安装夹的 M4 穿钉和同轴 M6 底口共用一个位置，只有叉形压板占用板孔。投影按需携带旋钮、工具及叉臂的接触包络。

Schema 1.2 的 `TRANSLATION_STAGE` 仅供显式本地预览。列表显示有序轴键、无符号导轨轴、每轴全行程和输出面摘要。详情同时给出参考输出原点，并分别列出底座沉孔、输出面螺孔和辅助孔。预览不提供机械零位、有符号行程端点或分辨率。

纯 Z 升降台沿用同一身份类型，体链为 `base → Z`。底座记录四个通孔及其过孔直径，工作面逐孔记录螺纹和 UV 中心。标称总行程和输出原点分别描述全程与参考姿态的几何。

```bash
os-optics catalog mechanical list --kind TRANSLATION_STAGE --mechanical ./mechanical.json
os-optics catalog mechanical show STAGE_SKU --mechanical ./mechanical.json
```
