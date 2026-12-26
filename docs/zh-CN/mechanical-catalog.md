# 公开机械目录

[用户指南](README.md) · [English](../en/mechanical-catalog.md) · 简体中文

本地装配方案由两份公开目录推导。[光学目录](catalog.md)描述光学元件；机械目录描述承载它们的 OpenSci 镜架、立杆、杆座和面包板（`OS-MECH-*` 料号）。它是公开文档 `opensci.public_mechanical_catalog`，版本 `1.0`。每个料号列出：

- 种类以及中英文名称；
- 方案推导读取的工程参数，例如立杆的直径、长度和螺纹，镜架的中心高度、所夹持的光学元件和调整行程；
- 每项参数的依据（`DATASHEET`、`REVIEWED_REFERENCE`、`CAD_DERIVED`、`FAMILY_RULE` 或 `PREVIEW_ASSUMPTION`）；
- 供查看器使用的简单形状。

文档不含价格，也不含供应商数据。

有些 OpenSci 料号由多个供应商产品实现。对这些料号，文档给出一份保守参数，标记为 `CONSERVATIVE`：外包络取最大，通光孔径和行程取最小，厚度和插入深度范围取最窄。各产品之间不同的参数列在 `profile.conservative_parameters` 中。

## 获取目录

`os-optics catalog sync` 下载当前的光学目录版本。服务提供机械目录时，命令也下载当前的机械目录版本，校验其 SHA-256、大小和内容后启用。输出中的 `mechanical.outcome` 给出同步结果。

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

方案也可以使用你自己的硬件，用 USER 文档描述。在 USER 文档中：

- `publisher` 为 `USER`；
- 料号形如 `USER-MECH-*`；
- `mechanical_version` 是一个简短的小写标签；
- 没有 `policy`；
- `content_digest` 是文档自身的摘要。

`os-optics catalog mechanical seal FILE --out FILE` 填写 `content_digest`，并像 `--mechanical FILE` 那样检查文档。它把文档写成 osc1 规范字节（紧凑的 JSON，键按顺序排列）。不加 `--out` 时只输出报告。对 OPENSCI 文档或封装后仍无效的文档，退出码为 65；文件无法读取或写入时，退出码为 64。每次修改文档后都要重新封装。

方案按每份 USER 文档确切字节的 SHA-256 绑定它。因此 JSON API 的宿主应以文本或字节传入 USER 文档。以 JSON 对象传入的文档按其规范字节识别，也就是 `seal` 写出的字节。如果方案绑定的是同一 `mechanical_version` 的 USER 文档的其他字节，`check_assembly_plan`、`apply_assembly_plan_ops`、`assembly_plan_preview`、`assembly_plan_drawing` 和 `assembly_plan_bom` 会以 `MECHANICAL_CATALOG_INVALID`（`details.reason` 为 `USER_DOCUMENT_BYTES_REQUIRED`）拒绝该对象，不会重新绑定方案。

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
