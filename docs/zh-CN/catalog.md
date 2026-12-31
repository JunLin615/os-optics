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

目录库只读时，查询使用本地保存的版本并跳过自动更新。`catalog check` 仍会查询服务并在内存中返回结果，`notes` 会说明检查结果未保存的原因。`catalog sync` 等写入操作会返回 `CATALOG_STORE_READ_ONLY`。请使用管理该目录库的程序进行更新。

## 用本地 AGF 文件打开处方

如果 ZMX 中有牌号的目录玻璃使用默认字段 `1.5 40`，则须解析牌号或在 AGF 中明确指定替代材料。导入报告 `GLASS_UNKNOWN` 时，请提供对应的玻璃记录。明确声明的模型玻璃仍保留其给定折射率。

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

首次使用和到期查询当前目录时，客户端分别检查光学目录、包含可选装配构型的机械清单以及绑定的 V2 展示索引。默认间隔 3600 秒。即使光学目录未变，也能收到机械更新。设置 `OPENSCI_CATALOG_CHECK_INTERVAL=0` 可关闭自动联网。`status` 和 `verify` 始终读取本地数据。

需要立即刷新时，运行 `catalog sync`，分别查看 `mechanical.outcome` 和 `display_geometry`。目录检查只取展示索引。查看已校验的方案、组合或单件时，Viewer 按需下载已获授权且本地缺失的 GLB，并复用通过校验的缓存。没有匹配模型时使用简模。加上 `--fetch-display` 可立即重新校验。

停止授权只影响后续下载和下单。本机已经保存并通过校验的客户数据仍可使用，包括旧方案的模型。自动检查或手动同步可能提示服务已不再提供某个模型。`display_geometry.local_only` 为 true 表示同步找到了本地索引，Viewer 仍可使用匹配的本地文件。下载被拒后，不能凭旧索引再次下载。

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

### 为 3–5 µm 选择记录

做温度扫描时请明确选择材料 ID。[Frey 记录](../../tests/fixtures/materials/redistributable_materials.json)
用温度相关的 Sellmeier 公式给出真空中的绝对折射率
（[NASA CHARMS](https://ntrs.nasa.gov/citations/20070021411)，表 5、10）。
项目温度直接进入色散公式，无需再加 `thermo_optic` 修正。波长和温度必须同时在范围内。

| 记录 | 波长 | 温度 | 4 µm 绝对折射率，20 K → 300 K |
| --- | --- | --- | --- |
| `SI_FREY2006` | 1100–5600 nm | 20–300 K | 3.398391 → 3.426720 |
| `GE_FREY2006` | 1900–5500 nm | 20–300 K | 3.948004 → 4.027821 |

可用 `os-optics catalog material SI_FREY2006 --at-nm 4000 --temperature-c=26.85`
核对[端点算例](../../tests/test_thermo_validity.py)。记录的参考温度为 295 K。
命令行默认使用 20 °C，计算 295 K 时请指定 `--temperature-c=21.85`。
高于 300 K（26.85 °C）或在 8–12 µm 波段需另找经过验证的模型。
即使在范围内，移动极点也会使 Si 在 4 µm、21.38386 K 附近的部分点失效。
这两个拟合都不提供损耗或热膨胀。

对 Fairfield 的 PVD 单晶 ZnSe，[Howe 等论文表 3](https://doi.org/10.1364/OE.589723)
给出的拟合在 4 µm、295 K 下的绝对折射率约为 2.43384。
[本地目录示例](../engine/THERMAL.md#checking-the-fairfield-znse-sample)中的
`ZNSE_HOWE2026_FAIRFIELD` 仅适用于 1000–4500 nm、30–325 K，未给出体损耗。
目录 `2026-12-03.1` 收录了 `ZNSE`，未收录这一独立样品 ID。

请检查本机记录的 `thermo_optic`、`bulk_loss` 和 `bulk_loss_note`。
在[报告所列记录](https://github.com/JunLin615/os-optics/issues/91)中，
`SILICON`、`CRYSTRAN_GE` 均无 Frey 的温度依赖，`CRYSTRAN_GE` 的损耗从 6650 nm 才开始。
`SILICON`、`ZNSE` 均无体损耗数据。ZnSe 的 [Li 参考拟合](https://doi.org/10.1063/1.555705)
覆盖 0.55–18 µm、93–618 K，[CHARMS 测量](https://stecf-poa.stsci.edu/poa/pdf/WIRE-2005-003.pdf)
覆盖 0.54–5.6 µm、15–310 K（图 9）。报告中的 `ZNSE` 未含这类热模型。
采用前需核对生长工艺、等级、样品和温度。仅有 10.6 µm 单点系数无法确定 3–5 µm 的行为。

### 解读体透过率

[项目可选数据](../../src/os_optics/material_budget_options.v1.json)不改变目录默认值。
[Kaji 等](https://doi.org/10.1117/12.2055644)测得单晶 Si（1.3–5.4 µm）、
单晶 Ge（2–10.5 µm）、CVD ZnSe（1.7–13.2 µm）室温内部衰减均低于 0.01 cm⁻¹。
这是测量精度约为 0.01 cm⁻¹ 时的样品上限，吸收和散射未分开。
确切温度、批次和其他等级需独立依据。Si 的 0.02 cm⁻¹ 仅为初筛预算假设。
Umicore 标准光学级 Ge 在 25 °C 的上限只适用于列出的波长（本段为 3、4、5 µm）。
Coherent 的 ZnSe 在 10.6 µm 的吸收和镀膜窗的透过率均不能给出 3–5 µm 的体损耗光谱。

假设单次穿过均匀材料，不计表面损耗，取实际路程 `d`（mm，正入射时等于厚度）。
按 `T = exp(−αd)` 从报告预算反推有效 `α = −ln(T)/d`。
末列取 0.01 cm⁻¹ = 0.001 mm⁻¹ 为比较上限。

| 预算假设 | d | T | 反推 α（mm⁻¹） | Kaji 样品 T |
| --- | --- | --- | --- | --- |
| Si，3–5 µm 恒定 | 22.45 mm | 97.8% | 0.000991 | >97.780% |
| Ge，3 µm | 6.29 mm | 96.5% | 0.005664 | >99.372% |
| Ge，4.8 µm | 6.29 mm | 94.6% | 0.008826 | >99.372% |

Si 估算与报告精度相符。Ge 预算需要远高于参考样品的衰减，预算的材料等级、温度和测量依据仍不明确。
这些比较无法验收目录记录，也无法证明损耗为零。

## 放置自定义模型

元件位姿决定局部坐标原点。要保留首个顶点、镀膜面或薄元件平面的偏移，可省略可选的坐标系，
或在允许指定坐标系时将 `frame.origin` 设为 `MODEL_ORIGIN`。例如，`plane_z_mm: 2` 表示薄透镜
位于局部 +Z 方向 2 mm 处。项目检查若扩大声明的外形以容纳光学元件，会报告 `DESIGN_GEOMETRY_EXTENDED`。
请对照 `details.stated` 和 `details.used`。

## 复制组合棱镜

对于由多个实体组成的目录棱镜，`os-optics project model-from-catalog SKU` 返回 `optical_models`。
将完整列表、所用材料和镀膜加入项目，在组件中指定第一个模型。其余模型分别描述各实体及其光轴。
Python 接口为 `os_optics.local.declared_models`。

### 比较供应商在指定波长下的吸收

使用目录 `2026-12-03.1`，运行 `os-optics catalog material GE_FREY2006 --at-nm 3000 --thickness-mm 6.29`。
独立字段 `other_grade_absorption_references` 按[供应商原始资料](../../src/os_optics/absorption_references.py)
给出的条件列出对照值，不填补所选材料的数据，不修改色散或项目预算。未给出的温度保持未知。只匹配指定点，不插值或推断整个波段。

* Umicore 标准光学级锗在 25 °C、3 µm 的典型吸收对应 99.705%，比历史值 96.5% 高 3.205 个百分点。最大吸收对应下限 99.373%。
* 查询 `SI_FREY2006`，厚度取 22.45 mm，Crystran 的 3000 nm 与 CRYSTAL GmbH 的 5000 nm 两个独立数据点均给出 97.780%，接近历史值 97.8%。两者均不代表 Frey 样品。
* 查询 `ZNSE` 在 3800 nm 的数据时，对照值仅适用于 MolTech CVD ZnSe。

单程内透过率用 `exp(-alpha_cm_inverse * thickness_mm / 10)` 计算，仅考虑吸收。表面、镀膜及散射损耗另计。
