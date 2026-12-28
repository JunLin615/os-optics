# 目录与项目复现

[用户指南](README.md) · [English](../en/catalog.md) · 简体中文

光学目录将设计与 OpenSci 元件连接起来。每个产品包含光学 SKU、参数、仿真模型和设计几何，并提供中英文显示名称。

## 查找元件

```bash
os-optics catalog list --category LENS --wavelength-nm 780 --limit 20
os-optics catalog show OPTICAL_SKU
```

将 `OPTICAL_SKU` 替换为第一条命令返回的标识。使用 `os-optics catalog list --help` 查看可用筛选条件。

Python 调用方式：

```python
from os_optics.local import load_public_catalog

catalog = load_public_catalog()
lenses = catalog.select(category="LENS", form="PLANO_CONVEX_LENS", wavelength_nm="780")
for lens in lenses[:5]:
    print(lens.optical_sku, lens.display_name, lens.display_name_zh_cn)
```

## 管理目录版本

| 命令 | 用途 |
| --- | --- |
| `os-optics catalog status` | 查看本地当前版本与已保存版本 |
| `os-optics catalog check` | 向服务查询当前发布版本 |
| `os-optics catalog sync` | 下载并启用当前发布版本 |
| `os-optics catalog sync --mechanical-release VERSION` | 获取方案绑定的[机械目录版本](mechanical-catalog.md)，保留已启用的版本 |
| `os-optics catalog verify` | 校验本地文件 |
| `os-optics catalog use VERSION` | 启用一个已保存的版本 |
| `os-optics catalog import catalog.json` | 导入目录发布文件，供离线使用 |

目录默认保存在 `~/.opensci/catalog/`，也可以通过 `OPENSCI_CATALOG_DIR` 指定位置。第一次使用设计命令时会按需下载目录，后续命令复用本地数据并定期检查更新。已保存的版本支持离线使用。

## 用本地 AGF 文件打开处方

传入原始字节和已核准版本记录里的 SHA-256 摘要。将 `LAB-A` 换成处方中的目录标签，将 `TEST-A`
换成完整牌号。版本号由本地材料选择记录指定。公共目录保持不变。

```python
from pathlib import Path
from os_optics.prescription import (
    AgfSource, prescription_identity, read_agf_catalog, read_prescription_project,
)

def open_design(design_path, agf_path, trusted_sha256):
    source = AgfSource(Path(agf_path).read_bytes(), trusted_sha256, manufacturer="LAB")
    catalog = read_agf_catalog(
        {"LAB-A": source},
        catalog_version="2025-01-02.1",
        materials={"TEST-A": "LAB-A:TEST-A"},
    )
    report = {}
    project = read_prescription_project(design_path, catalog=catalog, report=report)
    return project, catalog, report["glasses"], prescription_identity(project)
```

旧版文件可给 `AgfSource` 指定 `encoding`。缺少牌号或匹配结果不唯一时，导入会停止。若决定替换旧材料，
可以向 `read_agf_catalog` 传入 `substitutions={"OLD": "TEST-A"}`。请在返回的记录中检查替代关系、
来源指纹和参考温度。适用温度区间为空表示原始资料未声明范围。工程包含选中材料的数据，分享前请核对授权范围。

用 `catalog.indices("TEST-A", [450, 550, 650])` 查询材料参考温度下的相对折射率，输入为空气中的波长，单位为 nm。
按牌号导出时，把同一目录传给 `export_prescription`。ZMX 玻璃记录中的折射率和阿贝数按材料参考温度计算，
面表中的数值按 20 °C 计算。若写出的名称会被替换为另一条材料记录，
即使设置了 `read_back=False`，导出也会因 `MATERIAL_UNREPRESENTABLE` 停止。请检查该名称对应的替换规则。
按牌号导出和合并时，固定记录的损耗数据必须保持一致。缺少 `IT` 数据时，显式填写零吸收会引入无吸收假设。
核查处方和工程哈希时，也要查看导出状态。参见
[AGF 读取说明](../engine/PRESCRIPTION_IMPORT.md#pinned-agf-materials)和[处方身份说明](../engine/PRESCRIPTION_EXPORT.md#prescription-identity)。

## 显示几何索引

机械目录同步成功后，`catalog sync` 会刷新与该机械发布版本精确绑定的可选显示索引。`display_geometry` 单独报告索引结果。同步只请求索引，Viewer 默认读取与计划绑定匹配的缓存。单个方案目录可通过 `os-optics view PLAN --fetch-display` 按需联网获取资产，位移台方案还须显式提供本地机械文件。光学目录的自动更新检查不会获取显示几何。

默认同步客户版索引。设置 `OPENSCI_DISPLAY_TRIAL_TOKEN` 时选择内部试验索引，仅通过配置的回环服务验证，并将试验索引保留在内存中。普通光学和机械发布文件仍按常规同步规则存储。正式客户缓存索引要求 `DOWNLOADABLE` 或更高权限，导出索引要求 `EXPORTABLE` 权限。仅有缓存许可无法授权 HTML 导出。

## 更新已保存的项目

项目会固定各元件使用的目录版本。同步新目录不会直接改写已有项目。

```bash
os-optics catalog sync
os-optics project update-catalog project.json --out project-updated.json
os-optics project run project-updated.json --out-dir run-updated
```

更新报告会列出发生变化、撤下和无法比对的产品。添加 `--include-changed` 可以将发生变化及无法比对的元件也更新到当前版本。更新时检查元件数据，并查看新的仿真结果。

## 保存可复现记录

保留项目和完整运行目录。清单记录引擎标识、目录标识、数值配置和文件摘要。运行 `os-optics project verify RUN_DIRECTORY` 可以校验这些结果文件是否属于同一次完整运行。

导入标有 `wavelengths_in = AIR` 的 [CSV 处方](../engine/PRESCRIPTION_IMPORT.md#wavelength-band)后，可在导入报告中查看 `wavelength_band_nm`。引擎按文件指定的温度和气压将设计波段两端换算为真空波长，保留到 0.000001 nm，使端点谱线落在波段内。若材料或镀膜的有效范围进一步缩小了波段，`BAND_NARROWED` 警告会说明限制来自哪里。

在 [CSV 材料表](../engine/PRESCRIPTION_IMPORT.md#materials-table)中自定义玻璃时，折射率采样表使用 `TABULATED`，假设采用两项柯西色散公式时使用 `CAUCHY_ND_VD`。测量条件、来源、版本、署名和许可条款可随项目保存，供离线使用。分享项目前请核对数据许可。

目录和引擎分别发布：产品数据更新不需要重新安装引擎。如果新的目录格式要求更新引擎，按[安装指南](installation.md)升级软件包即可。

## 红外材料通光预算

假设项目已有名为 `W` 的硅窗。先查看该波段的依据，再把其中一条应用到窗口，运行项目并与原材料预算比较。用 `catalog material ID:SILICON --band-nm 3000 5000` 查看材料时也会显示这些选项。依据随引擎包提供，离线可用。

```bash
os-optics catalog budget-options Si --band-nm 3000 5000
os-optics project budget-option project.json --component W --material SILICON --band-nm 3000 5000 --select si-kaji-attenuation -o selected.json
os-optics project run selected.json --out-dir selected-run --status-contract execution
os-optics results power-budget selected-run
os-optics results targets selected-run
os-optics project budget-option selected.json --component W --material SILICON --band-nm 3000 5000 --skip -o skipped.json
```

项目保存元件、材料、波段、选项 ID 和依据摘要值。省略选择时使用材料已有的损耗数据，显式跳过会在项目中记录这项决定。创建单一材料的原生元件时，也可以通过 `native build … --into project.json --budget-option OPTION_ID --budget-band-nm LO HI` 同时选定依据。

查看功率预算和目标结果里的 `material_budgets`。每个选中的元件都单独与同一次物理追迹比较。样品衰减上限给出以样品适用为前提的通光下限，设计余量给出估计值。如果原先的损耗未知，预算下限的提升与实际功率可能发生的变化应分别读取。物理账本仍按原始追迹记录吸收和发热。

成品窗透过率包含两面损耗，使用时应核对牌号、型号、厚度、镀膜和入射条件。厂商平均值适用于原厂完整波段及其权重，选择此指标需要 `project budget-option … --manufacturer-average`。单点数据只适用于给定波长。无法用该依据推算某个观测面时，结果会列出原因。

查看现有元件时，省略 `project budget-option` 后的 `--select` 和 `-o`。尺寸或温度与当前元件不符的选项列在 `requires_change`，并说明更换条件。
