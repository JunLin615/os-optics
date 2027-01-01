/* OpenSci local viewer: draws one view document (opensci.local_viewer.scene 1.0) with the bundled three.js.
 * Geometry is drawn exactly as given (world frame, millimetres, +Z up). The optional "Spaced" display mode of an assembly
 * moves whole support chains apart for readability and says so on screen; "Exact geometry" is the default.
 */
(function () {
  "use strict";
  var T = window.OPENSCI_THREE;

  var I18N = {
    en: {
      MECH_PATH: "Sampled paths", MECH_CLIP: "Material crossings",
      mechClear: "Clear", mechBlocked: "Blocked", mechUnknown: "Unknown", mechFit: "Fit", meshPick: "Display mesh pick",
      entry_mm: "Entry (mm)", exit_mm: "Exit (mm)", occurrence_id: "Occurrence", checks: "Fit checks", path_counts: "Segment counts",
      part: "Part", status: "Status", check_count: "Checks", mechOther: "Other part",
      gap_mm: "Gap (mm)", interference_mm3: "Overlap (mm³)", minimum_mm: "Minimum (mm)",
      mechanical: "Mechanical check", mechScope: "Display mesh only · finite samples at one pose",
      inspectMech: "Inspect part or crossing", focusPart: "Frame part",
      instance: "Instance", path_id: "Path", segment: "Segment", thickness_mm: "Material (mm)",
      engineering: "Engineering", realistic: "Realistic", renderStyle: "Rendering",
      previewNote: "Estimated finishes · display only", axisContrast: "Highlight design axis",
      detailedModels: "Detailed models loaded · {n}", simplifiedModels: "Using simplified geometry",
      parametricModels: "Parametric previews · {n}", referencePose: "Reference pose only. No placement or fit has been checked.",
      envelopeOnly: "Only the catalog bounding box is shown.",
      previewUnavailable: "Realistic lighting unavailable. Engineering view retained.",
      OPTICAL_SIMULATION_VIEW: "Optical Simulation View", EXPERIMENTAL_LAB_ASSEMBLY: "Experimental Lab Assembly",
      views: "Views", iso: "Iso", path_horizontal: "Path horizontal", top: "Top", front: "Front", side: "Side", beam_axis: "Along beam",
      planes: "Planes", plane_xy: "XY plane", plane_zx: "ZX plane", plane_yz: "YZ plane",
      plane_xy_hint: "Orthographic view of the XY plane: X to the right, Y up", plane_zx_hint: "Orthographic view of the ZX plane: Z to the right, X up",
      plane_yz_hint: "Orthographic view of the YZ plane: Y to the right, Z up", path_horizontal_hint: "Orthographic view square-on to the main beam, which runs left to right",
      rotate: "Rotate", rollMinus: "Roll -15°", rollPlus: "Roll +15°", turnBeam: "Turn about beam",
      turnBeamHint: "While on, dragging across the beam turns the view about it, like rolling a rod under your hand",
      fit: "Fit", fitAll: "Fit all", reset: "Reset", display: "Display", exact: "Exact geometry", spaced: "Spaced",
      labels: "Labels", labels_key: "Labels: key parts", labels_all: "Labels: all", labels_off: "Labels: off", edges: "Outlines", clearAperture: "Clear aperture", clearApertureHint: "Marks the outline of each surface's clear aperture", savePng: "Save PNG", legend: "Legend", beams: "Beams", selection: "Selection",
      notes: "Notes", stageOnly: "Stage component view only",
      stageOnlyNote: "Other plan items and their layout checks are omitted.", clickHint: "Click a part to see its id, name and size.",
      PRIMARY: "Main beam", SECONDARY: "Weak branch (leak / ghost)", PUPIL: "Pupil rays", DESIGN_AXIS: "Beam (design axis)",
      REFERENCE: "Beam axis behind a central obstruction (no light)",
      spacedBanner: "Spaced display: support chains are moved apart for readability, so positions are not to scale and beams are hidden. Choose “Exact geometry” to see the real layout.",
      units: "Units: mm", up: "Design up: +Z", frame: "Frame", orbit: "Drag: rotate · right-drag: pan · wheel: zoom",
      asPlaced: "As placed", display_source: "Geometry source", display_sha256: "Asset SHA-256", display_body_key: "Body",
      display_fidelity: "Fidelity", display_lod: "Detail level", display_fallback: "Fallback reason",
      mounting_holes: "Mounting hole indices", taps_mm: "Tap centers (mm)", output_mm: "Output origin (mm)", supply: "Supply",
      body_key: "Body", parent_body_key: "Parent body", item_id: "Plan item", display_motion_basis: "Motion basis",
      engineering_status: "Engineering status", val_INCOMPLETE: "Incomplete",
      preview_scope: "Preview scope", pose_frame: "Pose frame", revision_variant: "Seating case",
      plan_digest: "Plan digest", project_hash: "Project digest",
      installation_face: "Installation face", installation_origin_basis: "Installation datum",
      installation_origin_mm: "Installation origin (mm, project frame)", handedness: "Product handedness",
      opening_direction_installation: "Opening (installation frame)", opening_direction_lab: "Opening (project frame)",
      support_plane_underrun_mm: "Below support plane (max mm)",
      val_X_LOW: "CAD −X face", val_slot_midpoint_at_support_plane: "Slot midpoint projected to the support plane",
      tip_deg: "Tip (°)", tilt_deg: "Tilt (°)", actuator_displacements_mm: "Assumed axial offsets (mm)",
      val_virtual_angular_trial: "Discrete angular trial. Adjusters and springs stay at their CAD poses. Support, stiffness, retention and travel are unverified.",
      identity_status: "Reference identity", geometry_usage: "Geometry use",
      val_conflict: "File identity conflict", val_product_name_match: "STEP product name matches",
      val_file_geometry_reference_only: "File geometry only", val_nominal_accessory_step: "Candidate accessory STEP",
      trial_contact_status: "Test geometry", trial_diameter_mm: "Test disc diameter (mm)",
      trial_thickness_mm: "Test edge thickness (mm)", jaw_angles_deg: "Jaw angles 1–3 (°)",
      revision_variant_reference: "CAD reference pose", revision_variant_trial: "Trial jaw pose",
      revision_variant_thick_reference: "Thicker disc at CAD reference pose",
      val_CAD_REFERENCE: "CAD reference only", val_CONTACT_VERIFIED: "Contact in tested geometry",
      val_self_centering_discrete_trial: "Discrete geometry preview. The base, elastic parts and ring stay fixed. Physical linkage, retention force and travel remain unverified.",
      trial_width_mm: "Test plate width (mm)", trial_height_mm: "Test plate height (mm)",
      trial_axis_height_mm: "Optical axis height above installation plane (mm)",
      revision_variant_square: "Square test plate", revision_variant_rectangle: "Rectangular test plate",
      val_rectangular_filter_discrete_trial: "Static geometry preview with the plate centred and seated at its lower edge. Support and retention force remain unverified.",
      disc_role: "Disc", val_Z_LOW: "CAD −Z face", val_Y_LOW: "CAD −Y face",
      val_z_low: "Bottom installation", val_y_low: "Side installation",
      val_LEFT: "Left-hand", val_RIGHT: "Right-hand",
      val_mounting_axis_at_support_plane: "Mounting-hole axis at the selected support plane",
      val_cad_placeholder_excluded_from_clearance: "CAD placeholder excluded from beam clearance",
      val_fixed_cad_trial: "Fixed CAD reference pose with a virtual trial plane. Support, retention and angular travel are unverified.",
      val_virtual_revision_preview: "Virtual project revision", val_isolated_component_preview: "Isolated component",
      val_MOUNT_INSTALLATION_FRAME: "Mount installation frame", val_PROJECT_DESIGN_FRAME: "Project design frame",
      val_COMPONENT_PREVIEW_FRAME: "Component preview frame", val_F1_PARAMETRIC: "F1 · Parametric preview estimate",
      val_F2_VENDOR_VISUAL: "F2 · CAD model",
      val_recess_one_mm: "Trial ring recessed by 1 mm", val_native_ring_reference: "Ring at CAD reference position",
      val_STEP_reference: "STEP reference pose",
      val_explicit_preview_assumption: "Explicit trial pose. Angular limits and installed clearance are unverified.",
      val_stage_motion_preview_estimate: "Motion is a preview estimate. Retainers, springs and micrometer components follow their assigned rigid bodies. Their individual motion and spring deformation have not been measured in this preview.",
      display_package_marker: "Marker", display_marker_source: "Marker source", display_marker_hole: "Board hole",
      display_marker_base_mm: "Marker base (mm)", val_screw_head: "Screw head", val_preview_estimate: "Preview estimate",
      val_package: "Preview package", source_unit: "Source unit", source_sha256: "Source SHA-256",
      cache_hit: "Mesh cache", cache_warning: "Cache warning", check_status: "Check status", design_bom_line: "Design BOM line",
      id: "Id", name: "Name", sku: "SKU", cls: "Class", size: "Size (x × y × z)", center: "Centre", mm: "mm",
      category: "Category", optical_role: "Optical role", form: "Form", diameter_mm: "Diameter (mm)", size_mm: "Size (mm)", position_mm: "Position (mm)",
      quaternion_wxyz: "Orientation (w, x, y, z)", carried_by: "Carried by", support_relation: "Support", line_ref: "BOM line",
      design_instance_id: "Design component", chain: "Support chain", assembly_order: "Assembly order", plane_kind: "Plane",
      target_ids: "Targets", footprints: "Beam footprints", anchor_kind: "Anchor", wavelength: "Wavelength",
      absorbing_extent: "Absorption", absorb_NONE: "None: a monitor, beams pass through",
      absorb_ACTIVE_AREA: "Detector: absorbs on its active area", absorb_UNBOUNDED_PLANE: "Detector: the whole plane absorbs",
      farPlane: "{id} lies {d} mm from the optics: the default framing shows the optics, “Fit all” shows everything.",
      loadError: "The view could not be loaded.", webgl: "This browser cannot draw 3D (WebGL is unavailable).",
      toward: "toward you", away: "away from you",
      parts: "Parts", surfaces: "Optical surfaces", surface: "Surface", surfaceHint: "Click a surface in the view or its name here; the box shows or hides it.",
      role: "Role", radius_mm: "Radius R (mm)", conic: "Conic k", odd_aspheric_coefficients: "Aspheric A3, A5, ...", aspheric_coefficients: "Aspheric A4, A6, ...", linear_sag_coefficient: "Axicon slope (dz/dρ)", cylinder_axis: "Cylinder straight along", sag: "Freeform sag",
      vertex_z_mm: "Vertex z (mm, element frame)", clear_radius_mm: "Clear aperture radius (mm)", clear_half_widths_mm: "Clear aperture half widths (mm)",
      aperture_center_mm: "Aperture centre (mm)", coating_kind: "Coating", medium_before: "Medium before", medium_after: "Medium after",
      reflective_side: "Reflective side", back_coating_kind: "Back coating", mirror_facets: "Mirrored facet groups",
      side_FRONT: "Front (+normal)", side_BACK: "Back (−normal)", side_BOTH: "Both sides",
      side_INSIDE: "Inside the solid", side_OUTSIDE: "Outside the solid", triangles: "triangles",
      solid_medium: "Solid medium", placement: "Placement", origin_mm: "Vertex (mm, element frame)", normal: "Axis",
      chord_tolerance_mm: "Drawn within (mm)", profile_domain_limit_mm: "Profile defined out to (mm)",
      REFRACT: "Refracting", REFLECT: "Reflecting", SPLIT: "Splitting", POLARIZATION_ELEMENT: "Jones plane",
      APERTURE_STOP: "Aperture stop", THIN_LENS: "Thin lens plane", ATTENUATOR: "Attenuator plane", FARADAY_ROTATOR: "Faraday rotator plane", GRATING: "Ruled plane", MODULATOR: "Modulator face", member_id: "Member", optical_model_id: "Optical model",
      obstruction_radius_mm: "Central obstruction radius (mm)", focal_length_mm: "Focal length (mm)",
      max_deviation_mm: "Largest drawn deviation (mm)", chord_tolerance_met: "Within the drawing tolerance",
      role_source: "light source", role_lens: "lens", role_mirror: "mirror", role_splitter: "beam splitter", role_filter: "filter",
      role_window: "window", role_polarizer: "polarizer", role_waveplate: "waveplate", role_aperture: "aperture or stop", role_prism: "prism",
      role_detector: "detector", role_dump: "beam dump", role_other_optical: "optical element",
      val_AIR: "air", val_COAXIAL: "on the element axis", val_BODY_FACE: "on a face of the body",
      val_BODY_SECTION: "inside the body", val_FREE: "posed in the element frame", val_true: "yes", val_false: "no", val_null: "not known",
      part_SOURCE: "Source", part_OBSERVATION_PLANE: "Observation plane", part_TARGET_PLANE: "Target plane"
    },
    "zh-CN": {
      MECH_PATH: "采样光路", MECH_CLIP: "穿过实体的区间",
      mechClear: "通过", mechBlocked: "受阻", mechUnknown: "未知", mechFit: "装配", meshPick: "显示网格拾取",
      entry_mm: "进入点（mm）", exit_mm: "离开点（mm）", occurrence_id: "出现项", checks: "装配检查", path_counts: "线段统计",
      part: "部件", status: "状态", check_count: "检查项数", mechOther: "配对部件",
      gap_mm: "间隙（mm）", interference_mm3: "重叠体积（mm³）", minimum_mm: "最小值（mm）",
      mechanical: "机械检查", mechScope: "网格仅供显示 · 单个位姿的有限采样",
      inspectMech: "查看部件或遮挡区间", focusPart: "聚焦部件",
      instance: "实例", path_id: "光路", segment: "线段", thickness_mm: "材料厚度（mm）",
      engineering: "工程", realistic: "写实", renderStyle: "渲染",
      previewNote: "外观为预览估计", axisContrast: "高亮设计光轴",
      detailedModels: "已加载 {n} 款零件的精细模型", simplifiedModels: "当前使用简化模型",
      parametricModels: "已加载 {n} 款参数化预览模型", referencePose: "单件参考姿态，未检查装配与实物适配。",
      envelopeOnly: "当前仅显示目录外形包围盒。",
      previewUnavailable: "当前设备无法启用写实光照，保留工程视图。",
      OPTICAL_SIMULATION_VIEW: "光学仿真视图", EXPERIMENTAL_LAB_ASSEMBLY: "实验室装配视图",
      views: "视角", iso: "轴测", path_horizontal: "光路水平", top: "俯视", front: "前视", side: "侧视", beam_axis: "沿光束",
      planes: "平面", plane_xy: "XY 平面", plane_zx: "ZX 平面", plane_yz: "YZ 平面",
      plane_xy_hint: "XY 平面的正交视图：X 向右，Y 向上", plane_zx_hint: "ZX 平面的正交视图：Z 向右，X 向上",
      plane_yz_hint: "YZ 平面的正交视图：Y 向右，Z 向上", path_horizontal_hint: "正对主光束的正交视图，光束从左向右",
      rotate: "旋转", rollMinus: "滚转 -15°", rollPlus: "滚转 +15°", turnBeam: "绕光束转动",
      turnBeamHint: "开启后，横跨光束拖动即绕光束转动视图，如同用手滚动一根杆",
      fit: "适配", fitAll: "显示全部", reset: "复位", display: "显示", exact: "精确几何", spaced: "间隔显示",
      labels: "标签", labels_key: "标签：关键零件", labels_all: "标签：全部", labels_off: "标签：关闭", edges: "轮廓线", clearAperture: "通光孔径", clearApertureHint: "标出每个表面通光孔径的轮廓", savePng: "保存 PNG", legend: "图例", beams: "光束", selection: "选中对象",
      notes: "说明", stageOnly: "仅查看位移台组件",
      stageOnlyNote: "此视图不展示计划中的其他部件及其装配检查结果。", clickHint: "点击零件查看编号、名称和尺寸。",
      PRIMARY: "主光束", SECONDARY: "弱分支（泄漏/鬼像）", PUPIL: "光瞳光线", DESIGN_AXIS: "光束（设计光轴）",
      REFERENCE: "中心遮挡后的光束轴（无光）",
      spacedBanner: "间隔显示：为便于辨认，各支撑链被分开摆放，位置不按比例，光束已隐藏。选择“精确几何”查看真实布局。",
      units: "单位：mm", up: "设计坐标向上：+Z", frame: "坐标系", orbit: "拖动：旋转 · 右键拖动：平移 · 滚轮：缩放",
      asPlaced: "装配位置", display_source: "模型来源", display_sha256: "模型 SHA-256", display_body_key: "刚体",
      display_fidelity: "保真度", display_lod: "细节等级", display_fallback: "回退原因",
      mounting_holes: "安装孔索引", taps_mm: "螺纹孔中心（mm）", output_mm: "输出原点（mm）", supply: "供货来源",
      body_key: "刚体", parent_body_key: "父级刚体", item_id: "计划实例", display_motion_basis: "随动依据",
      engineering_status: "工程状态", val_INCOMPLETE: "未完成",
      preview_scope: "预览范围", pose_frame: "位姿坐标系", revision_variant: "装片工况",
      plan_digest: "计划摘要", project_hash: "项目摘要",
      installation_face: "安装面", installation_origin_basis: "安装基准",
      installation_origin_mm: "安装原点（mm，项目坐标）", handedness: "型号手性",
      opening_direction_installation: "开口方向（安装坐标）", opening_direction_lab: "开口方向（项目坐标）",
      support_plane_underrun_mm: "越过支承面的最大深度（mm）",
      val_X_LOW: "原厂 CAD −X 面", val_slot_midpoint_at_support_plane: "腰槽圆心中点在支承面上的投影",
      tip_deg: "俯仰（°）", tilt_deg: "偏摆（°）", actuator_displacements_mm: "假设轴向交点偏移（mm）",
      val_virtual_angular_trial: "离散试摆。调节器与弹性件保持 CAD 参考姿态。实装支撑、刚度、夹持和行程待核。",
      identity_status: "参考件身份", geometry_usage: "几何用途",
      val_conflict: "文件身份冲突", val_product_name_match: "STEP 产品名相符",
      val_file_geometry_reference_only: "仅参考文件几何", val_nominal_accessory_step: "拟配件 STEP",
      trial_contact_status: "试装几何状态", trial_diameter_mm: "试片直径（mm）",
      trial_thickness_mm: "试片边厚（mm）", jaw_angles_deg: "夹臂 1–3 试摆角（°）",
      revision_variant_reference: "CAD 参考位", revision_variant_trial: "夹臂试摆",
      revision_variant_thick_reference: "参考位厚片试装",
      val_CAD_REFERENCE: "仅 CAD 参考位", val_CONTACT_VERIFIED: "离散工况几何接触",
      val_self_centering_discrete_trial: "离散几何试摆。底座、弹性件和环保持 CAD 参考姿态。实际联动、夹紧力和行程待核。",
      trial_width_mm: "试片宽度（mm）", trial_height_mm: "试片高度（mm）",
      trial_axis_height_mm: "光轴距安装面的高度（mm）",
      revision_variant_square: "方形试片", revision_variant_rectangle: "矩形试片",
      val_rectangular_filter_discrete_trial: "静态几何试装。试片居中，下缘坐底。实装支撑与夹紧力待核。",
      disc_role: "盘件", val_Z_LOW: "原厂 CAD −Z 面", val_Y_LOW: "原厂 CAD −Y 面",
      val_z_low: "底面安装", val_y_low: "侧面安装",
      val_LEFT: "左手型号", val_RIGHT: "右手型号",
      val_mounting_axis_at_support_plane: "安装孔轴与所选支承面的交点",
      val_cad_placeholder_excluded_from_clearance: "CAD 占位盘，光束净空检查排除该盘",
      val_fixed_cad_trial: "按 CAD 参考姿态固定显示，采用虚拟试装面。支撑、夹持和调角行程待核。",
      val_virtual_revision_preview: "虚拟项目修订", val_isolated_component_preview: "独立组件",
      val_MOUNT_INSTALLATION_FRAME: "镜架安装坐标系", val_PROJECT_DESIGN_FRAME: "项目设计坐标系",
      val_COMPONENT_PREVIEW_FRAME: "组件预览坐标系", val_F1_PARAMETRIC: "F1 · 参数化预览估计",
      val_F2_VENDOR_VISUAL: "F2 · CAD 外观",
      val_recess_one_mm: "试装环内沉 1 mm", val_native_ring_reference: "原位环（CAD 参考位）",
      val_STEP_reference: "STEP 参考位",
      val_explicit_preview_assumption: "显式试摆假设。机械角限和实装间隙未核验。",
      val_stage_motion_preview_estimate: "随动为预览估计。保持架、弹簧和测微头部件随各自分配的刚体移动。此预览未实测这些部件的独立运动或弹簧变形。",
      display_package_marker: "标记", display_marker_source: "标记来源", display_marker_hole: "板孔索引",
      display_marker_base_mm: "标记底面中心（mm）", val_screw_head: "螺钉头", val_preview_estimate: "预览估计",
      val_package: "预览包", source_unit: "原件单位", source_sha256: "原件 SHA-256",
      cache_hit: "网格缓存", cache_warning: "缓存提示", check_status: "检查状态", design_bom_line: "设计 BOM 行",
      id: "编号", name: "名称", sku: "SKU", cls: "类别", size: "尺寸（x × y × z）", center: "中心", mm: "mm",
      category: "类别", optical_role: "光学作用", form: "形式", diameter_mm: "直径（mm）", size_mm: "尺寸（mm）", position_mm: "位置（mm）",
      quaternion_wxyz: "姿态（w, x, y, z）", carried_by: "承载于", support_relation: "支撑方式", line_ref: "BOM 行",
      design_instance_id: "设计元件", chain: "支撑链", assembly_order: "装配顺序", plane_kind: "平面",
      target_ids: "目标", footprints: "光斑", anchor_kind: "锚点", wavelength: "波长",
      absorbing_extent: "吸收", absorb_NONE: "不吸收：监视面，光束穿过",
      absorb_ACTIVE_AREA: "探测面：在有效区域内吸收", absorb_UNBOUNDED_PLANE: "探测面：整个平面吸收",
      farPlane: "{id} 距光学元件 {d} mm：默认视野显示光学元件，“显示全部”显示所有内容。",
      loadError: "无法加载视图。", webgl: "此浏览器无法绘制 3D（WebGL 不可用）。",
      toward: "朝向您", away: "背离您",
      parts: "零件", surfaces: "光学表面", surface: "表面", surfaceHint: "在视图中或此处点击表面名称选中表面；方框显示或隐藏该表面。",
      role: "作用", radius_mm: "曲率半径 R（mm）", conic: "圆锥系数 k", odd_aspheric_coefficients: "非球面系数 A3, A5, ...", aspheric_coefficients: "非球面系数 A4, A6, ...", linear_sag_coefficient: "锥面斜率（dz/dρ）", cylinder_axis: "柱面直线方向", sag: "自由曲面矢高",
      vertex_z_mm: "顶点 z（mm，元件坐标系）", clear_radius_mm: "通光孔径半径（mm）", clear_half_widths_mm: "通光孔径半宽（mm）",
      aperture_center_mm: "孔径中心（mm）", coating_kind: "膜层", medium_before: "前侧介质", medium_after: "后侧介质",
      reflective_side: "反射侧", back_coating_kind: "背面膜层", mirror_facets: "反射面组",
      side_FRONT: "正面（沿法向）", side_BACK: "背面（逆法向）", side_BOTH: "双面",
      side_INSIDE: "固体内侧", side_OUTSIDE: "固体外侧", triangles: "个三角面",
      solid_medium: "实体介质", placement: "位置", origin_mm: "顶点（mm，元件坐标系）", normal: "轴向",
      chord_tolerance_mm: "绘制精度（mm）", profile_domain_limit_mm: "面形定义范围（mm）",
      REFRACT: "折射", REFLECT: "反射", SPLIT: "分束", POLARIZATION_ELEMENT: "琼斯平面",
      APERTURE_STOP: "孔径光阑", THIN_LENS: "薄透镜平面", ATTENUATOR: "衰减片平面", FARADAY_ROTATOR: "法拉第旋转器平面", GRATING: "刻线平面", MODULATOR: "调制器面", member_id: "成员", optical_model_id: "光学模型",
      obstruction_radius_mm: "中心遮挡半径（mm）", focal_length_mm: "焦距（mm）",
      max_deviation_mm: "最大绘制偏差（mm）", chord_tolerance_met: "在绘制精度内",
      role_source: "光源", role_lens: "透镜", role_mirror: "反射镜", role_splitter: "分束器", role_filter: "滤光片",
      role_window: "窗口片", role_polarizer: "偏振片", role_waveplate: "波片", role_aperture: "孔径或光阑", role_prism: "棱镜",
      role_detector: "探测器", role_dump: "光束收集器", role_other_optical: "光学元件",
      val_AIR: "空气", val_COAXIAL: "位于元件光轴上", val_BODY_FACE: "位于实体表面", val_BODY_SECTION: "位于实体内部",
      val_FREE: "按元件坐标系放置", val_true: "是", val_false: "否", val_null: "未知",
      part_SOURCE: "光源", part_OBSERVATION_PLANE: "观测面", part_TARGET_PLANE: "目标面"
    }
  };
  var VIEW_ORDER = ["iso", "path_horizontal", "top", "front", "side", "beam_axis"];
  var PLANE_ORDER = ["plane_xy", "plane_zx", "plane_yz"];
  var ROLL_STEP_DEG = 15;
  var TURN_PER_PAGE = 2 * Math.PI;  // a drag across the drawing area's height turns the view about the beam once
  var SPACING_FACTOR = 1.7;
  var NEST_PX = 2.5;
  var BEAM_PX = { PRIMARY: 4, SECONDARY: 2, DESIGN_AXIS: 4 };
  var EDGE_ANGLE_DEG = 30;
  var CLEAR_APERTURE_MARK = 0x3f8cff;
  var FIT_MARGIN = 1.12;

  var lang = "en";
  try {
    var stored = window.localStorage.getItem("opensci-viewer-lang");
    lang = stored || ((navigator.language || "en").toLowerCase().indexOf("zh") === 0 ? "zh-CN" : "en");
  } catch (e) {
    lang = (navigator.language || "en").toLowerCase().indexOf("zh") === 0 ? "zh-CN" : "en";
  }
  function t(key) { return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key; }
  // A fact's value in words where it is a fixed vocabulary value (medium AIR, placement, yes / no, an optical role);
  // other values (numbers, material ids) are shown as they are.
  function valueText(v) {
    var key = "val_" + String(v);
    if ((I18N[lang] && I18N[lang][key]) || I18N.en[key]) return t(key);
    if (typeof v === "string" && I18N.en["role_" + v]) return t("role_" + v);
    return String(v);
  }
  function pickedFactText(k, v) {
    if (k === "mirror_facets" && Array.isArray(v)) {
      return v.map(function (g) {
        return (g.member_id ? g.member_id + " " : "") + "#" + g.group_index + " · " + t("side_" + g.reflective_side)
          + " (" + g.triangle_count + " " + t("triangles") + ")";
      }).join(" / ");
    }
    if (k === "jaw_angles_deg" && Array.isArray(v) && v.every(Number.isFinite)) {
      return v.map(function (angle) { return angle.toFixed(4); }).join(", ");
    }
    if (["trial_diameter_mm", "trial_width_mm", "trial_height_mm", "trial_axis_height_mm"].includes(k)
        && Number.isFinite(v)) {
      return v.toFixed(6).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
    }
    if (k === "revision_variant" && I18N.en["revision_variant_" + v]) {
      return t("revision_variant_" + v);
    }
    return k === "absorbing_extent" ? t("absorb_" + v) : valueText(v);
  }
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function srgb(rgb) { return new T.Color().setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace); }
  function css(rgb) { return "rgb(" + rgb.map(function (c) { return Math.round(c * 255); }).join(",") + ")"; }
  // A computed CSS colour ("rgb(r, g, b)" or an opaque "rgba(...)") as sRGB in [0, 1]; null when it is see-through or unreadable.
  function cssColour(text) {
    var m = /rgba?\(([^)]*)\)/.exec(text || "");
    if (!m) return null;
    var v = m[1].split(",").map(Number);
    return v.length < 3 || (v.length > 3 && v[3] < 1) ? null : v.slice(0, 3).map(function (c) { return c / 255; });
  }
  function fmt(v) { return (Math.round(v * 100) / 100).toString(); }
  function b64(s, Kind) {
    var bin = atob(s), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Kind(bytes.buffer);
  }

  // ------------------------------------------------------------------------------------------------ theme
  //
  // The page is light or dark: the theme a host sets on <html data-os-optics-theme="light|dark"> (and changes in place), else
  // ?theme=light|dark in the address, else the system's prefers-color-scheme. The panels follow through viewer.css; the 3D scene
  // draws on the theme's stage (Viewer.prototype.setTheme) and marks <html data-os-optics-theme-applied> when it has. Save PNG
  // keeps the document's own look whatever the theme (Viewer.prototype.snapshotPng).
  var THEMES = ["light", "dark"];
  var THEME_ATTRIBUTE = "data-os-optics-theme";
  var THEME_APPLIED_ATTRIBUTE = "data-os-optics-theme-applied";
  // The two stages, top to bottom (sRGB), and how a see-through optic is outlined on each: viewer/shading.py's dark backdrop of the
  // Optical Simulation View (OPTICAL_BACKDROP, OPTICAL_GLASS_EDGE) and its light backdrop of the assembly (ASSEMBLY_*).
  // ghost: an optic's outline seen through its mount (an assembly's), the document's own on the light stage and a light blue on
  // the dark one. A test holds the other numbers to shading.py's.
  var DOCUMENT_GHOST = 0x2a5d8f;
  var STAGES = {
    dark: { top: [0.19, 0.22, 0.265], bottom: [0.06, 0.07, 0.09], glassEdge: [0.74, 0.86, 0.98], glassEdgeAlpha: 0.5, ghost: 0x8fb8e0 },
    light: { top: [0.965, 0.972, 0.98], bottom: [0.965, 0.972, 0.98], glassEdge: [0.16, 0.36, 0.56], glassEdgeAlpha: 1.0, ghost: DOCUMENT_GHOST }
  };
  var MIN_BEAM_CONTRAST = 3.0;  // viewer/shading.py: a beam colour stands out by at least this contrast ratio (WCAG 2)
  var darkScheme = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  (function () {  // the address's theme, unless a host chose one before this script ran
    var root = document.documentElement;
    if (THEMES.indexOf(root.getAttribute(THEME_ATTRIBUTE)) >= 0) return;
    var asked = null;
    try { asked = new URLSearchParams(window.location.search).get("theme"); } catch (e) { asked = null; }
    if (THEMES.indexOf(asked) >= 0) root.setAttribute(THEME_ATTRIBUTE, asked);
  })();
  function currentTheme() {
    var asked = document.documentElement.getAttribute(THEME_ATTRIBUTE);
    if (THEMES.indexOf(asked) >= 0) return asked;
    return darkScheme && darkScheme.matches ? "dark" : "light";
  }
  function onThemeChange(callback) {
    new MutationObserver(callback).observe(document.documentElement, { attributes: true, attributeFilter: [THEME_ATTRIBUTE] });
    if (darkScheme && darkScheme.addEventListener) darkScheme.addEventListener("change", callback);
  }
  // Relative luminance and contrast ratio, as viewer/shading.py's luminance and contrast.
  function luminance(rgb) {
    var w = [0.2126, 0.7152, 0.0722], sum = 0;
    for (var i = 0; i < 3; i++) sum += w[i] * (rgb[i] <= 0.04045 ? rgb[i] / 12.92 : Math.pow((rgb[i] + 0.055) / 1.055, 2.4));
    return sum;
  }
  function contrast(a, b) {
    var la = luminance(a), lb = luminance(b);
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
  }
  // A beam colour as ink on a light stage: the same hue and saturation, its value lowered only as far as it needs to stand out
  // by MIN_BEAM_CONTRAST against the paper, then rounded down to display steps so the drawn colour still does.
  function deepen(rgb, paper) {
    if (contrast(rgb, paper) >= MIN_BEAM_CONTRAST) return rgb.slice();
    var low = 0, high = 1;
    for (var i = 0; i < 40; i++) {
      var mid = (low + high) / 2;
      if (contrast(rgb.map(function (c) { return c * mid; }), paper) >= MIN_BEAM_CONTRAST) low = mid; else high = mid;
    }
    return rgb.map(function (c) { return Math.floor(c * low * 255) / 255; });
  }
  function lighter(a, b) { return luminance(a) >= luminance(b) ? a : b; }


  // The material model of viewer/shading.py, for one fragment; the Python module writes the same equations out and supplies every
  // number (the document's "shading"). Directions are in the camera frame (x right, y up, z towards the viewer).
  var STUDIO_VERTEX = [
    "varying vec3 vNormal;",
    "varying vec3 vViewPosition;",
    "void main() {",
    "  vec4 mv = modelViewMatrix * vec4(position, 1.0);",
    "  vViewPosition = -mv.xyz;",
    "  vNormal = normalMatrix * normal;",
    "  gl_Position = projectionMatrix * mv;",
    "}"
  ].join("\n");
  var STUDIO_FRAGMENT = [
    "varying vec3 vNormal;",
    "varying vec3 vViewPosition;",
    "uniform vec3 baseColor, emissive, envFloor, envCeiling, keyLight;",
    "uniform float alpha, metallic, roughness, transmission, ior, thicknessMm, sigma, tint;",
    "uniform float horizonSoftness, behindDim, groundDim, roughnessSpread, keyIntensity, minRoughness, bodyAmbient, bodyDiffuse, exposure;",
    "uniform vec3 lightCentre[LIGHTS];",
    "uniform float lightSoftness[LIGHTS], lightIntensity[LIGHTS];",
    "vec3 environment(vec3 d, float r) {",
    "  vec3 colour = mix(envFloor, envCeiling, smoothstep(-horizonSoftness, horizonSoftness, d.y)) * (behindDim + (1.0 - behindDim) * (0.5 + 0.5 * d.z));",
    "  float total = 0.0;",
    "  for (int i = 0; i < LIGHTS; i++) {",
    "    float soft = lightSoftness[i] + roughnessSpread * r * r;",
    "    total += lightIntensity[i] * lightSoftness[i] / soft * exp((dot(d, lightCentre[i]) - 1.0) / soft);",
    "  }",
    "  return colour + total;",
    "}",
    "float highlight(vec3 n, vec3 v, float r) {",
    "  vec3 h = normalize(keyLight + v);",
    "  float a = max(r, minRoughness); a *= a;",
    "  float a2 = a * a, nh = clamp(dot(n, h), 0.0, 1.0), nl = clamp(dot(n, keyLight), 0.0, 1.0), nv = clamp(dot(n, v), 1e-3, 1.0);",
    "  float k = nh * nh * (a2 - 1.0) + 1.0;",
    "  float vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-3);",
    "  return keyIntensity * a2 / (3.14159265358979 * k * k) * vis * nl;",
    "}",
    "vec3 encode(vec3 linear) {",
    "  vec3 c = 1.0 - exp(-exposure * max(linear, vec3(0.0)));",
    "  return mix(1.055 * pow(max(c, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055, c * 12.92, step(c, vec3(0.0031308)));",
    "}",
    "void main() {",
    "  vec3 v = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);",
    "  vec3 n = normalize(vNormal);",
    "  if (dot(n, v) < 0.0) n = -n;",
    "  float c = clamp(dot(n, v), 1e-3, 1.0);",
    "  float d = (ior - 1.0) / (ior + 1.0);",
    "  vec3 f0 = mix(vec3(d * d), baseColor, metallic);",
    "  float g = 1.0 - c;",
    "  vec3 f = f0 + (vec3(1.0) - f0) * g * g * g * g * g;",
    "  vec3 mirror = 2.0 * c * n - v;",
    "  vec3 specular = f * (environment(mirror, roughness) + highlight(n, v, roughness)) * (1.0 - groundDim * roughness);",
    "  float light = bodyAmbient + bodyDiffuse * abs(dot(n, keyLight));",
    "  if (transmission > 0.0) {",
    "    float path = thicknessMm / sqrt(max(1.0 - (1.0 - c * c) / (ior * ior), 1e-3));",
    "    float absorbed = tint > 0.0 ? tint : 1.0 - exp(-sigma * path);",
    "    float through = (1.0 - (f.r + f.g + f.b) / 3.0) * (1.0 - absorbed);",
    "    vec3 src = encode(specular + emissive) + absorbed * encode(baseColor * light);",
    "    gl_FragColor = vec4(src, 1.0 - through * (1.0 - min(max(max(src.r, src.g), src.b), 1.0)));",
    "  } else {",
    "    gl_FragColor = vec4(encode(specular + (1.0 - metallic) * baseColor * light + emissive) * alpha, alpha);",
    "  }",
    "}"
  ].join("\n");

  function loadDocument() {
    var inline = document.getElementById("opensci-view-document");
    if (inline) return Promise.resolve(JSON.parse(inline.textContent));
    return fetch("view.json", { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  function Viewer(doc) {
    this.doc = doc;
    this.parts = [];
    this.outlines = [];
    this.apertureMeshes = [];
    this.beamObjects = [];
    this.markerObjects = [];
    this.lineMaterials = [];
    this.beamMaterials = [];
    this.glassEdgeMaterials = [];
    this.ghostMaterials = [];
    this.backdrops = {};
    this.hiddenClasses = {};
    this.hiddenParts = {};
    this.hiddenSurfaces = {};
    this.autoFrame = null;
    this.hiddenRoles = { PUPIL: false, SECONDARY: false, REFERENCE: false };
    this.labelMode = "key";
    this.showEdges = true;
    this.axisAccent = false;
    this.realistic = false;
    // Never accent wavelength colours or traced rays. The two looks retain independent overlay choices.
    this.canAccentAxis = doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY" &&
      doc.beams.some(function (b) { return b.runs.some(function (r) { return r.role === "DESIGN_AXIS"; }); }) &&
      doc.beams.every(function (b) { return !b.wavelength_nm && b.rgb.join() === doc.beams[0].rgb.join(); });
    this.overlayChoices = [null, { edges: false, labels: "off", accent: this.canAccentAxis }];
    this.mode = "exact";
    this.selected = null;
    var fb = doc.focus_bounds, ab = doc.bounds;
    this.focusCenter = new T.Vector3().fromArray(fb.min_mm).add(new T.Vector3().fromArray(fb.max_mm)).multiplyScalar(0.5);
    this.radius = Math.max(new T.Vector3().fromArray(fb.size_mm).length() / 2, 1);
    this.allBox = new T.Box3(new T.Vector3().fromArray(ab.min_mm), new T.Vector3().fromArray(ab.max_mm));
    this.focusBox = new T.Box3(new T.Vector3().fromArray(fb.min_mm), new T.Vector3().fromArray(fb.max_mm));
  }

  Viewer.prototype.init = function () {
    var stage = $("stage");
    var renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = T.SRGBColorSpace;
    renderer.toneMapping = T.NoToneMapping;
    stage.insertBefore(renderer.domElement, stage.firstChild);
    this.renderer = renderer;
    this.scene = new T.Scene();
    this.documentLook = this.lookOf(null);
    this.perspective = new T.PerspectiveCamera(this.doc.camera_fov_deg, 1, this.radius * 1e-3, this.radius * 200);
    this.orthographic = new T.OrthographicCamera(-1, 1, 1, -1, this.radius * 1e-3, this.radius * 200);
    this.camera = this.perspective;
    this.camera.up.set(0, 0, 1);
    this.scene.add(this.perspective, this.orthographic);
    var hemi = new T.HemisphereLight(0xffffff, 0x9aa1ab, 2.2);
    hemi.position.set(0, 0, 1);
    this.hemi = hemi;
    this.scene.add(hemi);
    var head = new T.DirectionalLight(0xffffff, 1.6);
    head.position.set(-0.3, 0.5, 1);
    this.camera.add(head);
    head.target.position.set(0, 0, -1);
    this.camera.add(head.target);
    this.head = head;
    this.makeControls();
    this.buildStudio();
    this.buildParts();
    this.buildBeams();
    this.buildMarkers();
    this.theme = currentTheme();
    this.applyLook(this.lookOf(this.theme));
    this.bindUi();
    var self = this;
    onThemeChange(function () { self.setTheme(currentTheme()); });
    new ResizeObserver(function () { self.resize(); }).observe(stage);
    this.resize();
    this.setView("iso");
    this.applyHash();
    window.addEventListener("hashchange", function () { self.applyHash(); });
    document.documentElement.setAttribute(THEME_APPLIED_ATTRIBUTE, this.theme);
  };

  // What the page can be asked by a host: 1 = it follows data-os-optics-theme on <html> in place, 3D scene included.
  Viewer.prototype.themeSupport = 1;

  // How the scene is drawn: its backdrop, the outline of see-through optics and every beam's colour and casing. theme null: the
  // document's own look (its shading and beam colours, as `os-optics view --snapshot` draws it). "dark": the dark stage, a beam
  // that does not stand out against it gets the document's light casing; "light": the light stage, every beam colour deepened
  // to stand out against it. The dark look of an Optical Simulation View is its document's look.
  Viewer.prototype.lookOf = function (theme) {
    var shading = this.doc.shading, beams = {};
    if (!theme) {
      this.doc.beams.forEach(function (b) { beams[b.id] = { rgb: b.rgb, casing: !!b.casing }; });
      return { theme: null, backdrop: shading.backdrop, glassEdge: shading.glass_edge, glassEdgeAlpha: shading.glass_edge_alpha,
               ghost: DOCUMENT_GHOST, beams: beams };
    }
    var stage = STAGES[theme], dark = theme === "dark", paper = lighter(stage.top, stage.bottom);
    this.doc.beams.forEach(function (b) {
      beams[b.id] = dark ? { rgb: b.rgb, casing: contrast(b.rgb, paper) < MIN_BEAM_CONTRAST } : { rgb: deepen(b.rgb, paper), casing: false };
    });
    return { theme: theme, backdrop: { top: stage.top, bottom: stage.bottom, dark: dark }, glassEdge: stage.glassEdge,
             glassEdgeAlpha: stage.glassEdgeAlpha, ghost: stage.ghost, beams: beams };
  };

  // Draws the scene in a look: uniforms and colours only, so no shader is rebuilt and the camera, selection and visibility stay.
  Viewer.prototype.applyLook = function (look) {
    var key = look.backdrop.top.join() + "/" + look.backdrop.bottom.join();
    if (!this.backdrops[key]) this.backdrops[key] = backdropTexture(look.backdrop);
    this.scene.background = this.realistic ? this.lights.background : this.backdrops[key];
    var edge = srgb(look.glassEdge);
    this.glassEdgeMaterials.forEach(function (e) { e.material.color.copy(edge); e.material.opacity = look.glassEdgeAlpha * e.share; });
    this.ghostMaterials.forEach(function (m) { m.color.setHex(look.ghost); });
    var accent = this.axisAccent;
    this.beamMaterials.forEach(function (b) {
      if (accent && b.role === "DESIGN_AXIS") b.material.color.setHex(0xff481e);
      else b.material.color.copy(srgb(look.beams[b.beamId].rgb));
    });
    this.look = look;
    this.showBeams();
  };

  // Follows the page's theme: the scene's look, the beam legend, then <html data-os-optics-theme-applied>.
  Viewer.prototype.setTheme = function (theme) {
    if (THEMES.indexOf(theme) < 0 || theme === this.theme) return;
    this.theme = theme;
    this.applyLook(this.lookOf(theme));
    this.buildLegend();
    this.renderNow();
    document.documentElement.setAttribute(THEME_APPLIED_ATTRIBUTE, theme);
  };

  // The picture Save PNG writes: always the document's own look (its backdrop and colours), whatever the page's theme; the page's
  // look comes back before anything is painted.
  Viewer.prototype.snapshotPng = function () {
    var shown = this.look;
    this.applyLook(this.documentLook);
    this.renderNow();
    var url = this.renderer.domElement.toDataURL("image/png");
    this.applyLook(shown);
    this.renderNow();
    return url;
  };

  // A local equirectangular light rig. Broad panels reveal curvature, narrow strips pick out
  // machined edges. World Z is up; Three's equirectangular texture uses latitude along Y.
  function softboxMap() {
    var w = 512, h = 256, pixels = new Uint16Array(w * h * 4);
    var panels = [
      // direction, width, height, radiance
      [-0.7, -0.4, 0.8, 0.86, 0.46, 3.7],
      [0.8, 0.3, 0.48, 0.28, 0.9, 2.9],
      [-0.2, 0.9, 0.28, 0.76, 0.19, 5.1],
      [0.5, -1, 0.12, 0.15, 0.75, 1.8]
    ].map(function (p) {
      var n = new T.Vector3(p[0], p[1], p[2]).normalize();
      var u = new T.Vector3(-n.y, n.x, 0).normalize();
      return { n: n, v: n.clone().cross(u).multiplyScalar(1 / p[4]), u: u.multiplyScalar(1 / p[3]), power: p[5] };
    });
    var d = new T.Vector3();
    for (var j = 0; j < h; j++) {
      var lat = ((j + 0.5) / h - 0.5) * Math.PI;
      for (var i = 0; i < w; i++) {
        var lon = ((i + 0.5) / w - 0.5) * 2 * Math.PI;
        d.set(Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon));
        var level = 0.13 + 0.42 * Math.max(0, d.z);
        for (var k = 0; k < panels.length; k++) {
          var p = panels[k], dot = d.dot(p.n);
          if (dot <= 0) continue;
          var edge = Math.max(Math.abs(d.dot(p.u)), Math.abs(d.dot(p.v))) / dot;
          level += p.power * Math.min(1, Math.max(0, (1.1 - edge) * 5));
        }
        var at = 4 * (j * w + i);
        pixels[at] = T.DataUtils.toHalfFloat(level * 0.95);
        pixels[at + 1] = T.DataUtils.toHalfFloat(level);
        pixels[at + 2] = T.DataUtils.toHalfFloat(level * 1.07);
        pixels[at + 3] = T.DataUtils.toHalfFloat(1);
      }
    }
    var texture = new T.DataTexture(pixels, w, h, undefined, T.HalfFloatType);
    texture.mapping = T.EquirectangularReflectionMapping;
    texture.needsUpdate = true;
    return texture;
  }

  // A short-range screen-space contact shade on opaque hardware only. Sample in view
  // space so a nearby hole or flange has the same scale in both camera projections.
  var CONTACT_GLSL = [
    "uniform sampler2D partDepth;",
    "uniform mat4 inverseClip;",
    "uniform vec2 viewportPx;",
    "uniform vec2 projectionScale;",
    "uniform float contactRadius;",
    "float contactLight(vec3 position, vec3 normal) {",
    "  vec2 uv = gl_FragCoord.xy / viewportPx;",
    "  vec2 radius = projectionScale * contactRadius / (isOrthographic ? 1.0 : max(0.001, -position.z));",
    "  vec2 dir = vec2(0.92388, 0.38268);",
    "  float occlusion = 0.0;",
    "  for (int i=0; i<16; ++i) {",
    "    float f = (float(i) + 1.0) / 16.0;",
    "    vec2 st = uv + dir * radius * f * f;",
    "    dir = mat2(-0.73737, 0.67549, -0.67549, -0.73737) * dir;",
    "    if (any(lessThan(st, vec2(0.0))) || any(greaterThanEqual(st, vec2(1.0)))) continue;",
    "    vec2 size = vec2(textureSize(partDepth, 0));",
    "    st = (floor(st * size) + 0.5) / size;",
    "    float depth = texture2D(partDepth, st).r;",
    "    if (depth >= 1.0) continue;",
    "    vec4 q = inverseClip * vec4(vec3(st, depth) * 2.0 - 1.0, 1.0);",
    "    vec3 delta = q.xyz / q.w - position;",
    "    float dist = max(length(delta), 0.0001);",
    "    float cosine = max(0.0, (dot(normal, delta) - contactRadius * 0.009) / dist - 0.055);",
    "    occlusion += cosine * (1.0 - smoothstep(0.0, contactRadius, dist));",
    "  }",
    "  return max(0.35, 1.0 - 2.2 * occlusion / 16.0);",
    "}"
  ].join("\n");

  function contactPass(radius, center) {
    // Tighten depth precision for distant assemblies without touching the interactive camera.
    var cameras = { PerspectiveCamera: new T.PerspectiveCamera(), OrthographicCamera: new T.OrthographicCamera() };
    var relative = new T.Vector3();
    var depth = new T.DepthTexture(1, 1);
    var target = new T.WebGLRenderTarget(1, 1, { depthTexture: depth });
    var material = new T.MeshDepthMaterial({ side: T.DoubleSide, colorWrite: false });
    var uniforms = {
      partDepth: { value: depth }, inverseClip: { value: new T.Matrix4() },
      viewportPx: { value: new T.Vector2() }, projectionScale: { value: new T.Vector2() },
      contactRadius: { value: Math.min(radius * 0.033, 10) }
    };
    function draw(renderer, scene, eye, spaced) {
      var camera = cameras[eye.type].copy(eye, false);
      camera.layers.set(1);
      if (camera.isPerspectiveCamera) {
        var distance = -relative.copy(center).applyMatrix4(eye.matrixWorldInverse).z;
        var extent = radius * (spaced ? SPACING_FACTOR : 1.02);
        camera.near = Math.max(eye.near, distance - extent);
        camera.far = Math.max(camera.near + 1, distance + extent);
        camera.updateProjectionMatrix();
      }
      var px = renderer.getDrawingBufferSize(uniforms.viewportPx.value);
      var scale = Math.min(1, 2048 / Math.max(px.x, px.y));
      target.setSize(Math.max(1, Math.round(px.x * scale)), Math.max(1, Math.round(px.y * scale)));
      uniforms.inverseClip.value.copy(camera.projectionMatrixInverse);
      var proj = camera.projectionMatrix.elements;
      uniforms.projectionScale.value.set(proj[0] * 0.5, proj[5] * 0.5);
      var background = scene.background;
      try {
        scene.overrideMaterial = material;
        scene.background = null;
        renderer.shadowMap.enabled = false;
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
      } finally {
        renderer.setRenderTarget(null);
        renderer.shadowMap.enabled = true;
        scene.background = background;
        scene.overrideMaterial = null;
      }
    }
    return { draw: draw, uniforms: uniforms };
  }

  function hasCheckColour(facts) {
    return facts.highlighted || (facts.check_status && facts.check_status !== "PASS");
  }

  // Estimate only simplified hardware. Unknown sources, envelopes and assumptions keep their given colours.
  function hardwareFinish(mesh, part, index, finish) {
    var facts = part.facts || {};
    if (facts.placement_basis || ![undefined, "package", "preview", "CATALOG_PRIMITIVES"].includes(facts.display_source)) return null;
    var kind = facts.category || part["class"];
    var surface = String((facts.display_finishes || [])[index] || part.meshes[index].material).toLowerCase();
    if (kind === "BREADBOARD") {
      // A package slab and its marker discs can be a single DARK primitive. Only the disc
      // tops sit above the board datum in world mm. Engineering materials ignore vertex colours.
      var board = finish(0x26262a, 0.56, 0.52);
      if (Number.isFinite(facts.board_top_z_mm)) {
        var points = mesh.geometry.attributes.position;
        var colours = new Float32Array(points.count * 3).fill(1);
        for (var i = 0; i < points.count; i++) {
          if (points.getZ(i) > facts.board_top_z_mm + 0.001) colours.fill(0.08, i * 3, i * 3 + 3);
        }
        mesh.geometry.setAttribute("color", new T.BufferAttribute(colours, 3));
        board.vertexColors = true;
      } else if (surface === "dark" && part.meshes.length > 1) return finish(0x111215, 0, 0.9);
      return board;
    }
    if (kind === "POST") return finish(0xb9babe, 0.76, 0.4);
    if (kind === "FORK_CLAMP" || kind === "OTHER_SUPPORT") return finish(0xb4b0a8, 0.74, 0.46);
    if (kind === "POST_HOLDER" && surface === "metal") return finish(0xcecac3, 0.82, 0.36);
    if (["MOUNT", "OPTIC_MOUNT", "POST_HOLDER", "BASE", "TUBE_CLAMP", "LENS_TUBE", "RETAINING_RING"].includes(kind)) {
      return finish(0x242427, 0.56, 0.45);
    }
    return null;
  }

  // Reuse the existing indexed triangles for both looks and picking. Keep transparent optics,
  // beam layers, measurement marks and the optical simulation's shader untouched.
  function previewMaterial(mesh, part, index, contact) {
    var spec = part.meshes[index], facts = part.facts || {};
    var finishes = new Map();
    function finish(color, metal, rough) {
      var key = [color, metal, rough].join("/");
      if (finishes.has(key)) return finishes.get(key);
      var material = new T.MeshStandardMaterial({
        color: color, metalness: metal, roughness: Math.max(0.14, rough), side: T.DoubleSide,
        flatShading: !spec.normals, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1
      });
      // Roll off specular peaks only on the product. Leave optical overlays in display space.
      material.onBeforeCompile = function (shader) {
        Object.assign(shader.uniforms, contact.uniforms);
        shader.fragmentShader = CONTACT_GLSL + "\n" + shader.fragmentShader.replace("#include <opaque_fragment>",
          "outgoingLight *= contactLight(-vViewPosition, normal);\n" +
          // Suppress the slab's reflected softbox inside its schematic hole marks.
          "#ifdef USE_COLOR\noutgoingLight *= mix(0.16, 1.0, vColor.r);\n#endif\n" +
          "float peak = max(outgoingLight.r, max(outgoingLight.g, outgoingLight.b));" +
          "if (peak > 0.52) outgoingLight *= (1.0 - 0.2304 / (peak - 0.04)) / peak;\n" +
          "#include <opaque_fragment>");
      };
      finishes.set(key, material);
      return material;
    }
    if (hasCheckColour(facts)) return finish(srgb(spec.rgb), 0, 0.65);
    if (!spec.preview_ranges) {
      return hardwareFinish(mesh, part, index, finish) || finish(srgb(spec.rgb), spec.finish.metallic, spec.finish.roughness);
    }
    var start = 0;
    return spec.preview_ranges.map(function (row, index) {
      mesh.geometry.addGroup(start * 3, (row[0] - start) * 3, index);
      start = row[0];
      return finish(row[1], row[2], row[3]);
    });
  }

  Viewer.prototype.prepareLighting = function () {
    var sun = new T.DirectionalLight(0xfff4e8, 2.75), r = this.radius;
    sun.target.position.copy(this.focusCenter);
    sun.position.copy(this.focusCenter).addScaledVector(new T.Vector3(-0.65, -0.75, 1.38), 2.3 * r);
    sun.castShadow = true;
    var size = Math.min(2048, this.renderer.capabilities.maxTextureSize);
    sun.shadow.mapSize.set(size, size);
    sun.shadow.normalBias = 0.00048 * r;
    sun.shadow.bias = -0.00004;
    sun.shadow.radius = 3;
    if (!this.renderer.extensions.has("EXT_color_buffer_float") &&
        !this.renderer.extensions.has("EXT_color_buffer_half_float")) throw new Error("No HDR render target");
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    var rim = new T.DirectionalLight(0xd0e4ff, 1.35);
    rim.position.set(0.8, 0.65, 0.34);
    var environment = softboxMap();
    this.lights = { sun: sun, rim: rim, env: environment,
      background: backdropTexture({ top: [0.88, 0.91, 0.94], bottom: [0.98, 0.985, 0.99] }) };
    this.scene.add(sun, sun.target, rim);
  };

  Viewer.prototype.setRealistic = function (enabled) {
    if (this.doc.view_kind !== "EXPERIMENTAL_LAB_ASSEMBLY" || enabled === this.realistic) return;
    if (!this.lights) {
      try {
        var contact = contactPass(this.radius, this.focusCenter);
        this.parts.forEach(function (p) {
          p.meshes.forEach(function (mesh, i) {
            var spec = p.doc.meshes[i];
            if (spec.alpha < 1 || spec.finish.transmission > 0) return;
            mesh.userData.engineering = mesh.material;
            mesh.layers.enable(1);
            mesh.userData.preview = previewMaterial(mesh, p.doc, i, contact);
          });
        });
        this.prepareLighting();
        this.contact = contact;
      } catch (error) {
        $("render-style").value = "engineering";
        $("render-style").disabled = true;
        $("preview-note").dataset.i18n = "previewUnavailable";
        $("preview-note").textContent = t("previewUnavailable");
        $("preview-note").hidden = false;
        return;
      }
    }
    this.overlayChoices[Number(this.realistic)] = { edges: this.showEdges, labels: this.labelMode, accent: this.axisAccent };
    var overlays = this.overlayChoices[Number(enabled)];
    this.realistic = enabled;
    this.showEdges = overlays.edges;
    this.labelMode = overlays.labels;
    this.axisAccent = overlays.accent;
    this.head.visible = this.hemi.visible = !enabled;
    this.lights.sun.visible = this.lights.rim.visible = enabled;
    this.scene.environment = enabled ? this.lights.env : null;
    this.applyLook(this.look);
    this.renderer.shadowMap.enabled = enabled;
    this.parts.forEach(function (p) {
      p.meshes.forEach(function (mesh) {
        var state = mesh.userData;
        if (!state.preview) return;
        mesh.material = enabled ? state.preview : state.engineering;
        mesh.castShadow = mesh.receiveShadow = enabled;
      });
    });
    $("render-style").value = enabled ? "realistic" : "engineering";
    $("preview-note").hidden = !enabled;
    $("toggle-edges").classList.toggle("active", this.showEdges);
    $("toggle-labels").classList.toggle("active", this.labelMode !== "off");
    $("toggle-labels").textContent = t("labels_" + this.labelMode);
    this.buildLegend();
    this.applyVisibility();
    this.select(this.selected);
  };

  Viewer.prototype.buildParts = function () {
    var self = this;
    this.doc.parts.forEach(function (part) {
      var group = new T.Group();
      group.name = "part:" + part.id;
      var entry = { doc: part, group: group, meshes: [], edges: [], ghosts: [], labelEl: null, offset: new T.Vector3() };
      part.meshes.forEach(function (m) {
        var geometry = new T.BufferGeometry();
        geometry.setAttribute("position", new T.BufferAttribute(b64(m.positions, Float32Array), 3));
        geometry.setIndex(new T.BufferAttribute(b64(m.indices, Uint32Array), 1));
        if (m.normals) geometry.setAttribute("normal", new T.BufferAttribute(b64(m.normals, Float32Array), 3));
        else geometry.computeVertexNormals();
        var glass = m.alpha < 1 || m.finish.transmission > 0;
        var material = m.finish.studio_lit ? self.studioMaterial(m, glass) : new T.MeshStandardMaterial({
          color: srgb(m.rgb), roughness: 0.75, metalness: 0.0, flatShading: true, side: T.DoubleSide,
          transparent: glass, opacity: m.alpha, depthWrite: !glass,
          polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1
        });
        var mesh = new T.Mesh(geometry, material);
        mesh.userData.partId = part.id;
        mesh.userData.surfaceId = m.surface || null;
        mesh.renderOrder = glass ? 2 : 0;
        group.add(mesh);
        entry.meshes.push(mesh);
        if (m.material === "aperture_outline" && m.finish.studio_lit) {
          // the clear-aperture line: part of the glass, marked on request (the Clear aperture button)
          var mark = new T.MeshBasicMaterial({ color: CLEAR_APERTURE_MARK, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
          mark.emissive = new T.Color(0x000000);
          mesh.userData.glassMaterial = material;
          mesh.userData.markMaterial = mark;
          self.apertureMeshes.push(mesh);
        }
        if (part.finding_outline || (m.finish.studio_lit && glass && part.outlines)) return;  // this surface's outline is the document's (buildOutlines)
        var shading = self.doc.shading;
        var edgeColor = glass ? srgb(shading.glass_edge) : srgb(m.rgb.map(function (c) { return c * 0.38; }));
        var edges = new T.LineSegments(new T.EdgesGeometry(geometry, EDGE_ANGLE_DEG),
          new T.LineBasicMaterial({ color: edgeColor, transparent: glass, opacity: glass ? shading.glass_edge_alpha : 1 }));
        if (glass) self.glassEdgeMaterials.push({ material: edges.material, share: 1 });
        group.add(edges);
        edges.userData.surfaceId = m.surface || null;
        entry.edges.push(edges);
        if (glass && self.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY") {
          // an optic inside its mount: its outline stays visible (dashed) through the mount
          var ghost = new T.LineSegments(edges.geometry, new T.LineDashedMaterial({
            color: DOCUMENT_GHOST, dashSize: self.radius * 0.012, gapSize: self.radius * 0.01, transparent: true, opacity: 0.55,
            depthTest: false, depthWrite: false
          }));
          ghost.computeLineDistances();
          ghost.renderOrder = 5;
          self.ghostMaterials.push(ghost.material);
          group.add(ghost);
          entry.ghosts.push(ghost);
        }
      });
      (part.outlines || []).forEach(function (o) { self.buildOutline(entry, o); });
      var box = new T.Box3(new T.Vector3().fromArray(part.bounds.min_mm), new T.Vector3().fromArray(part.bounds.max_mm));
      entry.box = box;
      entry.anchor = box.getCenter(new T.Vector3());
      self.scene.add(group);
      self.parts.push(entry);
    });
  };

  // A highlighted part or see-through surface: its real edges always, and per view the edges where it turns away from the eye. That
  // silhouette is the curved outline of a face against what lies behind it (the rasteriser draws the same one).
  Viewer.prototype.buildOutline = function (entry, o) {
    var s = this.doc.shading;
    var points = b64(o.points, Float32Array), normals = b64(o.sides, Float32Array), feature = b64(o.feature, Uint8Array);
    var geometry = new T.BufferGeometry();
    geometry.setAttribute("position", new T.BufferAttribute(new Float32Array(points.length), 3));
    var line = new T.LineSegments(geometry, new T.LineBasicMaterial({
      color: srgb(s.glass_edge), transparent: true, depthWrite: false, opacity: s.glass_edge_alpha * (o.faint ? s.faint_edge_share : 1)
    }));
    if (entry.doc.finding_outline) {
      line.material.color.copy(srgb(entry.doc.finding_outline));
      line.material.opacity = 1;
      line.material.depthTest = false;
      line.userData.finding = true;
    } else {
      this.glassEdgeMaterials.push({ material: line.material, share: o.faint ? s.faint_edge_share : 1 });
    }
    line.frustumCulled = false;
    line.renderOrder = line.userData.finding ? 6 : 3;
    line.userData.surfaceId = o.surface || null;
    entry.group.add(line);
    entry.edges.push(line);
    this.outlines.push({ line: line, points: points, normals: normals, feature: feature, group: entry.group });
  };

  Viewer.prototype.updateOutlines = function () {
    var eye = this.camera.position, orthographic = this.camera.isOrthographicCamera;
    var m = this.camera.matrixWorld.elements, bx = m[8], by = m[9], bz = m[10];  // towards the viewer
    this.outlines.forEach(function (o) {
      if (!o.line.visible || !o.group.visible) return;
      var attribute = o.line.geometry.attributes.position, out = attribute.array, count = 0, p = o.points, n = o.normals;
      var ox = o.group.position.x, oy = o.group.position.y, oz = o.group.position.z;
      for (var k = 0; k < o.feature.length; k++) {
        var i = k * 6, keep = o.feature[k] === 1;
        if (!keep) {
          var vx = bx, vy = by, vz = bz;
          if (!orthographic) { vx = eye.x - p[i] - ox; vy = eye.y - p[i + 1] - oy; vz = eye.z - p[i + 2] - oz; }
          var a = n[i] * vx + n[i + 1] * vy + n[i + 2] * vz, b = n[i + 3] * vx + n[i + 4] * vy + n[i + 5] * vz;
          keep = (a < 0) !== (b < 0);
        }
        if (keep) {
          for (var j = 0; j < 6; j++) out[count + j] = p[i + j];
          count += 6;
        }
      }
      o.line.geometry.setDrawRange(0, count / 3);
      attribute.needsUpdate = true;
    });
  };

  Viewer.prototype.setApertureMarked = function (on) {
    this.apertureMarked = on;
    this.apertureMeshes.forEach(function (mesh) { mesh.material = on ? mesh.userData.markMaterial : mesh.userData.glassMaterial; });
    this.requestRender();
  };

  // The uniforms every studio-lit material shares: the numbers of viewer/shading.py.
  Viewer.prototype.buildStudio = function () {
    var s = this.doc.shading;
    this.studio = {
      lightCentre: { value: s.lights.map(function (b) { return new T.Vector3().fromArray(b.centre); }) },
      lightSoftness: { value: s.lights.map(function (b) { return b.softness; }) },
      lightIntensity: { value: s.lights.map(function (b) { return b.intensity; }) },
      roughnessSpread: { value: s.roughness_spread }, horizonSoftness: { value: s.horizon_softness },
      behindDim: { value: s.behind_dim }, groundDim: { value: s.ground_dim },
      envFloor: { value: new T.Vector3().fromArray(s.env_floor) }, envCeiling: { value: new T.Vector3().fromArray(s.env_ceiling) },
      keyLight: { value: new T.Vector3().fromArray(s.key_light) }, keyIntensity: { value: s.key_intensity },
      minRoughness: { value: s.min_roughness }, bodyAmbient: { value: s.body_ambient }, bodyDiffuse: { value: s.body_diffuse },
      exposure: { value: s.exposure }
    };
  };

  // Glass and metal: the mesh's own numbers from the Engine GLB's material, what is blended behind it premultiplied.
  Viewer.prototype.studioMaterial = function (m, seeThrough) {
    var s = this.doc.shading, f = m.finish;
    var linear = srgb(m.rgb);
    var uniforms = Object.assign({
      baseColor: { value: new T.Vector3(linear.r, linear.g, linear.b) }, alpha: { value: m.alpha },
      metallic: { value: f.metallic }, roughness: { value: f.roughness }, transmission: { value: f.transmission },
      ior: { value: f.ior === null ? s.default_ior : f.ior },
      thicknessMm: { value: f.thickness_mm === null ? s.default_thickness_mm : f.thickness_mm },
      sigma: { value: -Math.log(1 - m.alpha * s.glass_absorption) / s.reference_thickness_mm }, tint: { value: f.tint }
    }, this.studio);
    var material = new T.ShaderMaterial({
      defines: { LIGHTS: s.lights.length }, uniforms: uniforms, vertexShader: STUDIO_VERTEX, fragmentShader: STUDIO_FRAGMENT,
      side: T.DoubleSide, transparent: seeThrough, depthWrite: !seeThrough, premultipliedAlpha: true, toneMapped: false,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1
    });
    material.emissive = new T.Color(0x000000);  // what a selection lights up, like the other materials
    uniforms.emissive = { value: material.emissive };
    return material;
  };

  Viewer.prototype.fatLine = function (pts, color, widthPx, opts) {
    var positions = [];
    for (var i = 0; i + 1 < pts.length; i++) {
      positions.push(pts[i].x, pts[i].y, pts[i].z, pts[i + 1].x, pts[i + 1].y, pts[i + 1].z);
    }
    if (!positions.length) return null;
    var geometry = new T.LineSegmentsGeometry();
    geometry.setPositions(positions);
    var o = opts || {};
    var material = new T.LineMaterial({
      // every beam line is in the transparent queue, so renderOrder alone decides: weak stretches, then main beams, then ghosts
      color: color, linewidth: widthPx, worldUnits: false, transparent: true, opacity: o.opacity || 1,
      dashed: !!o.dashed, dashSize: o.dash || 1, gapSize: o.gap || 1, depthWrite: !o.ghost && !o.under
    });
    if (o.ghost) {
      // drawn only where something opaque is clearly in front of the beam (pulled towards the camera so that the beam's
      // own visible line never counts as "in front")
      material.depthFunc = T.GreaterDepth;
      material.polygonOffset = true;
      material.polygonOffsetFactor = -8;
      material.polygonOffsetUnits = -8;
    }
    material.resolution.set(this.width || 800, this.height || 600);
    this.lineMaterials.push(material);
    var line = new T.LineSegments2(geometry, material);
    if (o.dashed) line.computeLineDistances();
    line.renderOrder = o.ghost ? 4 : (o.under ? 0.5 : 1);
    return line;
  };

  function mechanical(doc) {
    return doc && doc.facts && doc.facts.mechanical;
  }

  function measuredRole(role) {
    return role === "MECH_PATH" || role === "MECH_CLIP";
  }

  Viewer.prototype.buildBeams = function () {
    var self = this, R = this.radius;
    var colours = [];
    this.doc.beams.forEach(function (beam) {
      if (beam.runs.every(function (r) { return measuredRole(r.role); })) return;
      var key = beam.rgb.join(",");
      if (colours.indexOf(key) < 0) colours.push(key);
    });
    var nested = Math.min(colours.length, 4);
    // wider colours first, narrower over them: main beams of different colours on one line stay visible as rim and core
    var ordered = this.doc.beams.slice().sort(function (a, b) { return colours.indexOf(a.rgb.join(",")) - colours.indexOf(b.rgb.join(",")); });
    ["SECONDARY", "PRIMARY"].forEach(function (pass) {
      ordered.forEach(function (beam, order) {
        var rank = Math.min(colours.indexOf(beam.rgb.join(",")), nested - 1);
        var color = srgb(beam.rgb);
        var group = new T.Group();
        group.name = "beam:" + beam.id + ":" + pass;
        function add(obj, role, own) {
          if (!obj) return;
          obj.userData.role = role;
          obj.userData.beamId = beam.id;
          if (own) self.beamMaterials.push({ material: obj.material, beamId: beam.id, role: role });
          group.add(obj);
        }
        beam.runs.forEach(function (run) {
          var pts = run.points.map(function (p) { return new T.Vector3().fromArray(p); });
          var role = run.role;
          if (measuredRole(role)) {
            if (pass === "PRIMARY") return;
            var style = self.doc.beam_styles[role];
            var sample = self.fatLine(pts, color, style.width_px, { opacity: style.alpha, under: true });
            if (!sample) return;
            // A material crossing is inside the part by definition. Draw it over the solid.
            sample.material.depthTest = role !== "MECH_CLIP";
            sample.renderOrder = role === "MECH_CLIP" ? 8 : 0.5;
            sample.userData.mechanical = mechanical(beam);
            add(sample, role, true);
            return;
          }
          if (pass === "SECONDARY") {
            if (role === "PUPIL" || role === "SECONDARY_PUPIL") {
              var pupil = new T.Line(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({
                color: color, transparent: true, opacity: role === "PUPIL" ? self.doc.beam_styles.PUPIL.alpha : 0.12, depthWrite: false }));
              pupil.renderOrder = 0.4;
              add(pupil, role === "PUPIL" ? "PUPIL" : "SECONDARY", true);
            } else if (role === "SECONDARY") {
              add(self.fatLine(pts, color, BEAM_PX.SECONDARY, { dashed: true, dash: R * 0.02, gap: R * 0.014, opacity: 0.75, under: true }), "SECONDARY", true);
            } else if (role === "REFERENCE") {
              // behind a central obstruction the chief ray is the beam's axis, not light: thin, grey, dashed
              add(self.fatLine(pts, new T.Color(0x737884), 1, { dashed: true, dash: R * 0.012, gap: R * 0.012, opacity: 0.7, under: true }), "REFERENCE");
            }
            return;
          }
          if (role !== "PRIMARY" && role !== "DESIGN_AXIS") return;
          var width = BEAM_PX[role] + NEST_PX * (nested - 1 - rank);
          // the casing is there in every look and shown where the look gives the beam one (showBeams)
          var casing = self.doc.shading.beam_casing;
          var cased = self.fatLine(pts, srgb(casing.rgb), width + casing.extra_px, { opacity: casing.alpha, under: true });
          if (cased) cased.userData.casing = true;
          add(cased, role);
          var line = self.fatLine(pts, color, width, {});
          if (line) line.renderOrder = 1 + order * 0.01;
          add(line, role, true);
          // where the beam passes inside a part it stays traceable: a dashed faint copy drawn only where it is hidden
          add(self.fatLine(pts, color, Math.max(width * 0.6, 1.5), { ghost: true, dashed: true, dash: R * 0.012, gap: R * 0.01, opacity: 0.45 }), role, true);
        });
        if (pass === "SECONDARY") {
          (beam.extensions || []).forEach(function (run) {
            var pts = run.points.map(function (p) { return new T.Vector3().fromArray(p); });
            var role = run.role === "PRIMARY" || run.role === "SECONDARY" || run.role === "REFERENCE" ? run.role : "PUPIL";
            add(self.fatLine(pts, role === "REFERENCE" ? new T.Color(0x737884) : color, role === "PUPIL" || role === "REFERENCE" ? 1 : 2,
              { dashed: true, dash: R * 0.02, gap: R * 0.015, opacity: 0.55, under: true }), role, role !== "REFERENCE");
          });
        }
        self.scene.add(group);
        self.beamObjects.push(group);
      });
    });
  };

  Viewer.prototype.buildMarkers = function () {
    var self = this, R = this.radius;
    var classes = {};
    this.doc.classes.forEach(function (c) { classes[c.key] = c; });
    this.doc.markers.forEach(function (m) {
      var c = classes[m["class"]];
      var crossing = m["class"] === "MECHANICAL";
      var geometry = crossing ? new T.SphereGeometry(R * 0.007, 10, 8) : m["class"] === "CUSTOMER_SUPPLIED" ? new T.SphereGeometry(R * 0.025, 20, 14) : new T.CylinderGeometry(R * 0.02, R * 0.02, R * 0.004, 4);
      var mesh = new T.Mesh(geometry, new T.MeshBasicMaterial({ color: srgb(c ? c.rgb : [0.5, 0.5, 0.5]) }));
      if (crossing) {
        mesh.material.color.setHex(0xf97316);
        mesh.material.transparent = true;
        mesh.material.depthTest = mesh.material.depthWrite = false;
        mesh.renderOrder = 9;
      }
      mesh.position.fromArray(m.position_mm);
      if (m["class"] !== "CUSTOMER_SUPPLIED") mesh.rotation.x = Math.PI / 2;
      mesh.userData.markerId = m.id;
      self.scene.add(mesh);
      self.markerObjects.push({ doc: m, mesh: mesh, labelEl: null, anchor: mesh.position.clone() });
    });
  };

  // ------------------------------------------------------------------------------------------------ camera

  // OrbitControls takes its rotation basis from camera.up once, when it is created: a view with another up needs new
  // controls, or dragging keeps turning about the old axis (and does nothing at all where that axis is the view direction).
  Viewer.prototype.makeControls = function () {
    var viewer = this, target = this.controls ? this.controls.target.clone() : null;
    if (this.controls) this.controls.dispose();
    this.controls = new T.OrbitControls(this.camera, this.renderer.domElement);
    if (target) this.controls.target.copy(target);
    this.controls.screenSpacePanning = true;
    this.controls.enableRotate = !this.turning;
    this.controls.addEventListener("change", this.requestRender.bind(this));
    this.controls.addEventListener("start", function () { viewer.autoFrame = null; });
    this.controlsUp = this.camera.up.clone();
  };

  // Compute a fit without touching the live camera. A finite box can overflow or put the rounded eye at the target.
  function fittedPose(camera, aspect, dir, up, box, aim) {
    // the smallest distance along dir at which all 8 corners of the box are inside the view, plus a margin
    var center = aim ? aim.clone() : box.getCenter(new T.Vector3());
    var d = dir.clone().normalize();
    var right = new T.Vector3().crossVectors(up, d);
    if (right.lengthSq() === 0) return null;
    right.normalize();
    var trueUp = new T.Vector3().crossVectors(d, right).normalize();
    var size = box.getSize(new T.Vector3());
    var distance = Math.max(size.length() * 0.1, 1);
    var orthographic = camera.isOrthographicCamera;
    var tanV = orthographic ? 0 : Math.tan(camera.fov * Math.PI / 360) / FIT_MARGIN;
    var tanH = tanV * aspect;
    var halfH = 0, halfV = 0, minAlong = 0, maxAlong = 0;
    for (var i = 0; i < 8; i++) {
      var c = new T.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center);
      var along = c.dot(d);
      minAlong = Math.min(minAlong, along);
      maxAlong = Math.max(maxAlong, along);
      halfH = Math.max(halfH, Math.abs(c.dot(right)));
      halfV = Math.max(halfV, Math.abs(c.dot(trueUp)));
      if (!orthographic) distance = Math.max(distance, Math.abs(c.dot(right)) / tanH + along, Math.abs(c.dot(trueUp)) / tanV + along);
    }
    var pose = { target: center, up: up, zoom: 1 };
    if (orthographic) {
      // far enough back that nothing is cut off while the view is turned: the box's whole diagonal in front of the camera
      distance = Math.max(distance, size.length() * 2);
      var half = Math.max(halfV, halfH / aspect, 1e-6) * FIT_MARGIN;
      pose.top = half;
      pose.bottom = -half;
      pose.left = -half * aspect;
      pose.right = half * aspect;
    }
    // An explicit aim can be well outside the box on either side of the viewing axis.
    if (distance - maxAlong <= distance / 1000) distance = maxAlong * FIT_MARGIN;
    pose.position = center.clone().addScaledVector(d, distance);
    pose.near = distance / 1000;
    pose.far = Math.max(distance * 50, (distance - minAlong) * FIT_MARGIN);
    return validPose(camera, aspect, pose) ? pose : null;
  }

  Viewer.prototype.frame = function (dir, up, box, aim) {
    var pose = fittedPose(this.camera, this.width / this.height, dir, up, box, aim);
    if (!pose) return;  // keep the previous view if a new aspect ratio makes the fit unsafe
    applyPose(this, this.camera, pose);
    // framed by the viewer, not by the user: framed again whenever the drawing area changes size, so a view framed
    // before the page finished its layout (or in a resized window) still shows everything
    this.autoFrame = { dir: dir.clone().normalize(), up: up.clone(), box: box, aim: aim ? aim.clone() : null };
    this.requestRender();
  };

  Viewer.prototype.markView = function (name) {
    this.currentView = name;
    document.querySelectorAll("#views button, #planes button").forEach(function (b) { b.classList.toggle("active", b.dataset.view === name); });
  };

  Viewer.prototype.setView = function (name) {
    var p = this.doc.camera_presets[name];
    if (!p) return;
    this.markView(name);
    this.useCamera(p.projection === "orthographic" ? this.orthographic : this.perspective);
    this.frame(new T.Vector3().fromArray(p.view_direction).normalize(), new T.Vector3().fromArray(p.up), this.focusBox,
      name === "beam_axis" ? new T.Vector3().fromArray(p.target_mm) : null);
  };

  // ------------------------------------------------------------------------------------------------ scripted camera
  //
  // The page's scripting surface is window.__opensciViewer (set once the page has loaded):
  //   getCameraPose()                 a detached JSON snapshot, including the box to refit on resize, if any
  //   setCameraPose(pose)             restore and draw immediately, returning false without changes for an invalid pose
  //   setCamera({angle_to_axis_deg, elevation_deg, roll_deg, distance_mm, focus: [ids], projection}) -> {dir, up}
  //   setView(preset)                 one of the document's camera_presets (iso, top, front, ...)
  //   frame(dir, up, box, aim)        THREE.Vector3 view direction (target to eye) and screen up, a THREE.Box3 to fit,
  //                                   an optional THREE.Vector3 to aim at; the camera backs off until the box fits
  //   cameraFromAngles(angle, elevation, roll) -> {dir, up}
  // The address takes the same camera: #camera=ANGLE,ELEVATION[,ROLL[,DISTANCE_MM]]&focus=ID+ID&projection=orthographic.
  // Angles are stated in the document's camera_frame (axis: the main beam's axis in the direction the light travels; side
  // and lift: the level side view and its up), as 'os-optics view --camera' states them for the snapshots: the angle
  // between the line of sight and the axis, the eye turned about the axis from side towards lift, the picture turned
  // clockwise by the roll. The line of sight, the screen-up and the point aimed at depend on these numbers (and the focus) only,
  // not on the window size or the pixel ratio; the eye distance follows the window (the framed box fits it) unless DISTANCE_MM
  // is given, which then fixes the eye position as well.
  Viewer.prototype.cameraFromAngles = function (angle, elevation, roll) {
    var f = this.doc.camera_frame, rad = Math.PI / 180;
    var axis = new T.Vector3().fromArray(f.axis), side = new T.Vector3().fromArray(f.side), lift = new T.Vector3().fromArray(f.lift);
    var a = angle * rad, e = (elevation || 0) * rad, r = (roll || 0) * rad;
    var across = side.clone().multiplyScalar(Math.cos(e)).addScaledVector(lift, Math.sin(e));
    var dir = axis.clone().multiplyScalar(-Math.cos(a)).addScaledVector(across, Math.sin(a)).normalize();
    var level = lift.clone().multiplyScalar(Math.cos(e)).addScaledVector(side, -Math.sin(e));
    var up = level.clone().multiplyScalar(Math.cos(r)).addScaledVector(new T.Vector3().crossVectors(dir, level), Math.sin(r)).normalize();
    return { dir: dir, up: up };
  };

  // The box of the named parts (their published bounds), or null when none of them is in the view.
  Viewer.prototype.partsBox = function (ids) {
    var box = new T.Box3(), found = false;
    this.doc.parts.forEach(function (p) {
      if (ids.indexOf(p.id) < 0) return;
      box.expandByPoint(new T.Vector3().fromArray(p.bounds.min_mm));
      box.expandByPoint(new T.Vector3().fromArray(p.bounds.max_mm));
      found = true;
    });
    return found ? box : null;
  };

  Viewer.prototype.setCamera = function (options) {
    var o = options || {};
    var pose = this.cameraFromAngles(+o.angle_to_axis_deg, +(o.elevation_deg || 0), +(o.roll_deg || 0));
    var box = (o.focus && o.focus.length && this.partsBox(o.focus)) || this.focusBox;
    this.markView(null);
    this.useCamera(o.projection === "orthographic" ? this.orthographic : this.perspective);
    this.frame(pose.dir, pose.up, box);
    var distance = +o.distance_mm;
    if (distance > 0 && this.camera.isPerspectiveCamera) {  // the eye where asked, on the same line of sight
      this.camera.position.copy(this.controls.target).addScaledVector(pose.dir, distance);
      this.camera.near = distance / 1000;
      this.camera.far = distance * 50;
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.autoFrame = null;
      this.requestRender();
    }
    return pose;
  };

  Viewer.prototype.getCameraPose = function () {
    var c = this.camera, f = this.autoFrame;
    var pose = {
      projection: c.isOrthographicCamera ? "orthographic" : "perspective",
      position: c.position.toArray(), target: this.controls.target.toArray(), up: c.up.toArray(),
      near: c.near, far: c.far, zoom: c.zoom, view: this.currentView,
      viewport_aspect: c.userData.viewportAspect || this.width / this.height,
      auto_frame: f ? {
        dir: f.dir.toArray(), up: f.up.toArray(), min: f.box.min.toArray(), max: f.box.max.toArray(),
        aim: f.aim ? f.aim.toArray() : null
      } : null
    };
    if (c.isOrthographicCamera) {
      pose.left = c.left;
      pose.right = c.right;
      pose.top = c.top;
      pose.bottom = c.bottom;
    }
    return pose;
  };

  function poseVector(v, direction) {
    if (!Array.isArray(v) || v.length !== 3 || !Number.isFinite(v[0]) || !Number.isFinite(v[1]) || !Number.isFinite(v[2])) return null;
    var vector = new T.Vector3().fromArray(v);
    if (direction) {
      // Rescale extreme directions before squaring components for the orbit or the fit.
      var scale = Math.max(Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]));
      if (!scale) return null;
      if (scale < 1e-100 || scale > 1e100) vector.set(v[0] / scale, v[1] / scale, v[2] / scale);
    }
    return Number.isFinite(vector.lengthSq()) ? vector : null;
  }

  function validAxes(dir, up) {
    // The viewing direction and the orbit axis must span a plane.
    return dir && up && Number.isFinite(dir.lengthSq()) &&
      dir.clone().normalize().cross(up.clone().normalize()).length() > Number.EPSILON;
  }

  // Keep the centre and vertical scale of a manual orthographic view.
  function resizeBounds(pose, aspect) {
    var middle = (pose.left + pose.right) / 2;
    var half = (pose.top - pose.bottom) / 2 * aspect;
    pose.left = middle - half;
    pose.right = middle + half;
  }

  function applyProjection(c, aspect, pose) {
    c.userData.viewportAspect = aspect;
    c.near = pose.near;
    c.far = pose.far;
    c.zoom = pose.zoom;
    if (c.isOrthographicCamera) {
      c.left = pose.left;
      c.right = pose.right;
      c.bottom = pose.bottom;
      c.top = pose.top;
    } else c.aspect = aspect;
    c.updateProjectionMatrix();
  }

  function renderable(matrix) {
    // WebGL receives the matrix as single-precision uniforms.
    return matrix.elements.every(function (x) { return Number.isFinite(Math.fround(x)); });
  }

  function checkedProjection(c, aspect, pose) {
    var ortho = c.isOrthographicCamera;
    if (![pose.near, pose.far, pose.zoom].every(Number.isFinite) || pose.near <= 0 || pose.far <= pose.near || pose.zoom <= 0) return null;
    if (ortho && (![pose.left, pose.right, pose.bottom, pose.top].every(Number.isFinite) ||
        pose.left >= pose.right || pose.bottom >= pose.top)) return null;
    var trial = ortho ? new T.OrthographicCamera() : new T.PerspectiveCamera(c.fov, aspect);
    applyProjection(trial, aspect, pose);
    var determinant = trial.projectionMatrix.determinant();
    if (!Number.isFinite(determinant) || determinant === 0 || !renderable(trial.projectionMatrix) ||
        !renderable(trial.projectionMatrixInverse)) return null;
    return trial;
  }

  function validPose(c, aspect, pose) {
    if (!pose.position || !pose.target || !validAxes(pose.position.clone().sub(pose.target), pose.up)) return false;
    var trial = checkedProjection(c, aspect, pose);
    if (!trial) return false;
    trial.position.copy(pose.position);
    trial.up.copy(pose.up);
    trial.lookAt(pose.target);
    trial.updateMatrixWorld();
    return renderable(trial.matrixWorld) && renderable(trial.matrixWorldInverse);
  }

  function applyPose(viewer, c, pose) {
    viewer.useCamera(c);
    // OrbitControls builds its rotation from a unit up direction.
    c.up.copy(pose.up).normalize();
    if (!c.up.equals(viewer.controlsUp) || viewer.controls.object !== c) viewer.makeControls();
    applyProjection(c, viewer.width / viewer.height, pose);
    setOrbit(viewer, pose.position, pose.target);
  }

  function setOrbit(viewer, eye, target) {
    viewer.controls.target.copy(target);
    viewer.camera.position.copy(eye);
    viewer.controls.update();
    // OrbitControls clamps polar angles and can round the target onto a nearby eye.
    viewer.controls.target.copy(target);
    viewer.camera.position.copy(eye);
    viewer.camera.lookAt(target);
  }

  Viewer.prototype.setCameraPose = function (pose) {
    if (!pose || (pose.projection !== "perspective" && pose.projection !== "orthographic")) return false;
    var c = pose.projection === "orthographic" ? this.orthographic : this.perspective;
    var aspect = this.width / this.height;
    if (pose.viewport_aspect !== undefined && (!Number.isFinite(pose.viewport_aspect) || pose.viewport_aspect <= 0)) return false;
    var resized = pose.viewport_aspect !== undefined && pose.viewport_aspect !== aspect;
    var saved = {
      position: poseVector(pose.position), target: poseVector(pose.target), up: poseVector(pose.up, true),
      near: pose.near, far: pose.far, zoom: pose.zoom, left: pose.left, right: pose.right, bottom: pose.bottom, top: pose.top
    };
    if (!validPose(c, aspect, saved)) return false;
    if (pose.view != null && (typeof pose.view !== "string" || !Object.prototype.hasOwnProperty.call(this.doc.camera_presets, pose.view))) return false;
    var f = pose.auto_frame, frame = null;
    if (f != null) {
      var dir = poseVector(f.dir, true), frameUp = poseVector(f.up, true), min = poseVector(f.min), max = poseVector(f.max), aim = poseVector(f.aim);
      if (!validAxes(dir, frameUp) || !min || !max || min.x > max.x || min.y > max.y || min.z > max.z || (f.aim != null && !aim)) return false;
      frame = { dir: dir, up: frameUp, box: new T.Box3(min, max), aim: aim };
      var fit = fittedPose(c, aspect, dir, frameUp, frame.box, aim);
      if (!fit) return false;
      if (resized) saved = fit;
    } else if (resized && c.isOrthographicCamera) {
      resizeBounds(saved, aspect);
      if (!checkedProjection(c, aspect, saved)) return false;
    }

    // A transfer to a different aspect ratio must already fit on the first draw.
    applyPose(this, c, saved);
    this.autoFrame = frame;
    this.markView(pose.view || null);
    this.renderNow();
    return true;
  };

  // #camera=ANGLE,ELEVATION[,ROLL[,DISTANCE_MM]]&focus=ID+ID&projection=orthographic; true when it set the camera.
  Viewer.prototype.applyHash = function () {
    var params = {};
    (window.location.hash || "").replace(/^#/, "").split("&").forEach(function (pair) {
      var i = pair.indexOf("=");
      if (i > 0) params[decodeURIComponent(pair.slice(0, i))] = decodeURIComponent(pair.slice(i + 1));
    });
    if (!params.camera) return false;
    var v = params.camera.split(",").map(Number);
    if (v.length < 2 || v.length > 4 || v.some(function (x) { return !isFinite(x); })) return false;
    this.setCamera({ angle_to_axis_deg: v[0], elevation_deg: v[1], roll_deg: v[2] || 0, distance_mm: v[3],
      focus: params.focus ? params.focus.split("+") : null, projection: params.projection });
    return true;
  };

  Viewer.prototype.useCamera = function (camera) {
    if (camera === this.camera) return;
    camera.add(this.head);
    camera.add(this.head.target);
    this.camera = camera;
  };

  // Turns the camera about the view direction; dragging then rotates about the new screen up.
  Viewer.prototype.roll = function (degrees) {
    var axis = this.camera.position.clone().sub(this.controls.target).normalize();
    this.camera.up.applyAxisAngle(axis, degrees * Math.PI / 180).normalize();
    this.afterTurn();
  };

  // Turns the camera about the main beam's axis through the view's centre, by the part of a drag across the beam as seen on the
  // screen: the side of the system facing the viewer follows the pointer.
  Viewer.prototype.turnAboutBeam = function (dx, dy) {
    var axis = new T.Vector3().fromArray(this.doc.main_axis);
    var m = this.camera.matrixWorld.elements;
    var sx = axis.x * m[0] + axis.y * m[1] + axis.z * m[2], sy = axis.x * m[4] + axis.y * m[5] + axis.z * m[6];
    var length = Math.hypot(sx, sy);
    if (length < 1e-3) { sx = 1; sy = 0; length = 1; }  // looking along the beam: a horizontal drag turns the view
    var across = (dx * -sy / length + -dy * sx / length) / Math.max(this.height || 1, 1);
    var angle = across * TURN_PER_PAGE;
    var offset = this.camera.position.clone().sub(this.controls.target).applyAxisAngle(axis, angle);
    this.camera.position.copy(this.controls.target).add(offset);
    this.camera.up.applyAxisAngle(axis, angle).normalize();
    this.camera.lookAt(this.controls.target);
    this.camera.updateMatrixWorld();
    this.requestRender();
  };

  // After the camera's up has been changed by hand: new controls for it (see makeControls), and the view is the user's now.
  Viewer.prototype.afterTurn = function () {
    this.autoFrame = null;
    this.markView(null);
    var eye = this.camera.position.clone(), target = this.controls.target.clone();
    this.makeControls();
    setOrbit(this, eye, target);
    this.requestRender();
  };

  Viewer.prototype.currentDirection = function () {
    return this.camera.position.clone().sub(this.controls.target).normalize();
  };

  // ------------------------------------------------------------------------------------------------ modes

  Viewer.prototype.setMode = function (mode) {
    this.mode = mode;
    var spaced = mode === "spaced";
    var chains = {};
    this.parts.forEach(function (p) {
      var chain = p.doc.facts && p.doc.facts.chain;
      if (!chain) return;
      var c = chains[chain] || (chains[chain] = new T.Box3());
      c.union(p.box);
    });
    var outline = this.doc.identity && this.doc.identity.breadboard_outline_mm;
    var center = outline ? new T.Vector3((outline[0][0] + outline[1][0]) / 2, (outline[0][1] + outline[1][1]) / 2, 0) : this.focusCenter.clone();
    this.parts.forEach(function (p) {
      var chain = p.doc.facts && p.doc.facts.chain;
      p.offset.set(0, 0, 0);
      if (spaced && chain) {
        var c = chains[chain].getCenter(new T.Vector3());
        p.offset.set((c.x - center.x) * (SPACING_FACTOR - 1), (c.y - center.y) * (SPACING_FACTOR - 1), 0);
      }
      p.group.position.copy(p.offset);
    });
    this.beamObjects.forEach(function (g) { g.visible = !spaced; });
    this.markerObjects.forEach(function (m) { m.mesh.visible = !spaced; });
    $("banner").style.display = spaced ? "block" : "none";
    $("banner").textContent = t("spacedBanner");
    document.querySelectorAll("#modes button").forEach(function (b) { b.classList.toggle("active", b.dataset.mode === mode); });
    this.applyVisibility();
    this.requestRender();
  };

  Viewer.prototype.applyVisibility = function (outlinesOnly) {
    // World-space shadows stay valid while orbiting. Rebuild for visibility or layout changes.
    if (this.realistic && !outlinesOnly) {
      var camera = this.lights.sun.shadow.camera;
      var radius = this.radius * (this.mode === "spaced" ? SPACING_FACTOR : 1.02);
      camera.left = camera.bottom = -radius;
      camera.top = camera.right = radius;
      camera.near = 0.01 * radius;
      camera.far = 6 * radius;
      camera.updateProjectionMatrix();
      this.renderer.shadowMap.needsUpdate = true;
    }
    var self = this;
    this.parts.forEach(function (p) {
      var hidden = !!self.hiddenClasses[p.doc["class"]] || !!self.hiddenParts[p.doc.id];
      var off = self.hiddenSurfaces[p.doc.id] || {};
      p.group.visible = !hidden;
      p.meshes.forEach(function (m) { m.visible = !(m.userData.surfaceId && off[m.userData.surfaceId]); });
      p.edges.forEach(function (e) { e.visible = (self.showEdges || e.userData.finding === true) && !(e.userData.surfaceId && off[e.userData.surfaceId]); });
      p.ghosts.forEach(function (e) { e.visible = self.showEdges; });
    });
    this.markerObjects.forEach(function (m) {
      m.mesh.visible = self.mode !== "spaced" && !self.hiddenClasses[m.doc["class"]] &&
        !(m.doc["class"] === "MECHANICAL" && self.hiddenRoles.MECH_CLIP);
    });
    this.showBeams();
    this.requestRender();
  };

  // A beam's lines show unless their role is hidden; its casing only where the current look gives the beam one.
  Viewer.prototype.showBeams = function () {
    var self = this;
    this.beamObjects.forEach(function (g) {
      g.children.forEach(function (o) {
        var role = o.userData.role;
        var off = self.hiddenRoles[role] || (role === "PRIMARY" || role === "DESIGN_AXIS" ? self.hiddenRoles.PRIMARY : false);
        o.visible = !off && (!o.userData.casing || self.look.beams[o.userData.beamId].casing);
      });
    });
  };

  // ------------------------------------------------------------------------------------------------ UI

  Viewer.prototype.bindUi = function () {
    var self = this;
    var views = $("views");
    function viewButton(name, group) {
      var b = el("button", "", "");
      b.dataset.view = name;
      b.dataset.i18n = name;
      if (I18N.en[name + "_hint"]) b.dataset.i18nTitle = name + "_hint";
      b.addEventListener("click", function () { self.setView(name); });
      group.appendChild(b);
    }
    VIEW_ORDER.forEach(function (name) { viewButton(name, views); });
    PLANE_ORDER.forEach(function (name) { viewButton(name, $("planes")); });
    $("roll-minus").addEventListener("click", function () { self.roll(-ROLL_STEP_DEG); });
    $("roll-plus").addEventListener("click", function () { self.roll(ROLL_STEP_DEG); });
    var turn = $("turn-beam");
    if (!this.doc.main_axis) turn.style.display = "none";
    turn.addEventListener("click", function () {
      self.turning = !self.turning;
      turn.classList.toggle("active", self.turning);
      turn.setAttribute("aria-pressed", String(self.turning));
      self.controls.enableRotate = !self.turning;
    });
    if (this.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY") {
      $("render-options").hidden = false;
      $("render-style").addEventListener("change", function (e) {
        self.setRealistic(e.target.value === "realistic");
      });
    }
    var modes = $("modes");
    ["exact"].concat(this.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY" ? ["spaced"] : []).forEach(function (mode) {
      var b = el("button", mode === "exact" ? "active" : "", "");
      b.dataset.mode = mode;
      b.dataset.i18n = mode === "exact" && self.doc.parts.some(function (p) {
        return mechanical(p) || (p.facts && p.facts.display_marker_source === "preview_estimate");
      }) ? "asPlaced" : mode;
      b.addEventListener("click", function () { self.setMode(mode); });
      modes.appendChild(b);
    });
    $("fit").addEventListener("click", function () { self.frame(self.currentDirection(), self.camera.up.clone(), self.focusBox); });
    $("fit-all").addEventListener("click", function () { self.frame(self.currentDirection(), self.camera.up.clone(), self.allBox); });
    $("reset").addEventListener("click", function () { self.setMode("exact"); self.setView("iso"); });
    $("toggle-labels").addEventListener("click", function (e) {
      self.labelMode = { key: "all", all: "off", off: "key" }[self.labelMode];
      e.currentTarget.classList.toggle("active", self.labelMode !== "off");
      e.currentTarget.textContent = t("labels_" + self.labelMode);
      self.requestRender();
    });
    $("toggle-edges").addEventListener("click", function (e) {
      self.showEdges = !self.showEdges;
      e.currentTarget.classList.toggle("active", self.showEdges);
      self.applyVisibility(true);
    });
    var aperture = $("toggle-aperture");
    if (!this.apertureMeshes.length) aperture.style.display = "none";
    aperture.addEventListener("click", function () {
      self.setApertureMarked(!self.apertureMarked);
      aperture.classList.toggle("active", self.apertureMarked);
      aperture.setAttribute("aria-pressed", String(!!self.apertureMarked));
    });
    $("snapshot").addEventListener("click", function () {
      var a = el("a");
      a.href = self.snapshotPng();
      a.download = "opensci-" + (self.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY" ? "assembly" : "optical") + "-" + (self.currentView || "view") + ".png";
      a.click();
    });
    $("lang").addEventListener("click", function () {
      lang = lang === "en" ? "zh-CN" : "en";
      try { window.localStorage.setItem("opensci-viewer-lang", lang); } catch (e) { /* per-viewer convenience only */ }
      self.translate();
    });
    var canvas = this.renderer.domElement;
    canvas.addEventListener("pointermove", function (e) {
      if (self.turning && self.turnFrom) {
        self.turnAboutBeam(e.clientX - self.turnFrom[0], e.clientY - self.turnFrom[1]);
        self.turnFrom = [e.clientX, e.clientY];
        self.turned = true;
        return;
      }
      self.hover(e);
    });
    canvas.addEventListener("pointerleave", function () { $("tooltip").style.display = "none"; });
    canvas.addEventListener("pointerdown", function (e) {
      self.down = [e.clientX, e.clientY];
      if (self.turning && e.button === 0) self.turnFrom = [e.clientX, e.clientY];
    });
    canvas.addEventListener("pointerup", function (e) {
      if (self.down && Math.hypot(e.clientX - self.down[0], e.clientY - self.down[1]) < 5) self.select(self.pressedLabel || self.pick(e));
      self.down = null;
      self.pressedLabel = null;
      self.turnFrom = null;
      if (self.turned) {
        self.turned = false;
        self.afterTurn();
      }
    });
    this.buildLabels();
    this.translate();
  };

  Viewer.prototype.translate = function () {
    var self = this;
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach(function (n) { n.textContent = t(n.dataset.i18n); });
    document.querySelectorAll("[data-i18n-title]").forEach(function (n) { n.title = t(n.dataset.i18nTitle); });
    $("toggle-labels").textContent = t("labels_" + this.labelMode);
    $("lang").textContent = lang === "en" ? "中文" : "English";
    if (this.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY" && !$("render-style").disabled) {
      var models = new Set(), parametric = new Set();
      this.doc.parts.forEach(function (p) {
        var f = p.facts || {};
        if (p.sku && ["F2_VENDOR_VISUAL", "F3_VENDOR_BREP"].includes(f.display_fidelity)) models.add(p.sku);
        if (p.sku && f.display_fidelity === "F1_PARAMETRIC") parametric.add(p.sku);
      });
      var details = [];
      if (models.size) details.push(t("detailedModels").replace("{n}", models.size));
      if (parametric.size) details.push(t("parametricModels").replace("{n}", parametric.size));
      $("preview-note").appendChild(el("div", "count", details.join(" · ") || t("simplifiedModels")));
    }
    var stageOnly = (this.doc.notes || []).some(function (n) { return n.code === "PLAN_TRANSLATION_STAGE_ONLY"; });
    var title = t(stageOnly ? "stageOnly" : this.doc.view_kind);
    $("title").textContent = title;
    document.title = title + " · OpenSci";
    $("banner").textContent = t("spacedBanner");
    this.buildLegend();
    var notes = $("notes");
    notes.textContent = "";
    (this.doc.notes || []).forEach(function (n) {
      var text = n.code === "FAR_PLANE" ? t("farPlane").replace("{id}", n.id).replace("{d}", fmt(n.distance_mm)) : (n.text || "");
      if (n.code === "PLAN_TRANSLATION_STAGE_ONLY") text = t("stageOnlyNote");
      if (n.code === "CATALOG_REFERENCE") text = t("referencePose");
      if (n.code === "CATALOG_ENVELOPE") text = t("envelopeOnly");
      if (n.code === "TRANSLATION_STAGE_MOTION_ESTIMATE") text = valueText(n.motion_basis || n.text);
      notes.appendChild(el("div", "", text));
    });
    var footer = $("footer");
    footer.textContent = "";
    [t("units"), t("up"), t("frame") + ": " + this.doc.frame, t("orbit")].forEach(function (s) { footer.appendChild(el("span", "", s)); });
    Object.keys(this.doc.identity || {}).forEach(function (k) {
      var v = self.doc.identity[k];
      if (typeof v === "string" && /hash/.test(k)) footer.appendChild(el("span", "", k + ": " + v.slice(0, 12)));
    });
    if (this.doc.identity && this.doc.identity.mechanical) this.buildMechanics(this.doc.identity.mechanical);
    if (this.selected) this.select(this.selected);
  };

  // Navigate by occurrence, including hardware hidden behind other solids. The table stays by
  // the controls even when there are enough optical parts to push the legend below the fold.
  Viewer.prototype.buildMechanics = function (evidence) {
    var self = this, panel = $("mechanics"), summary = $("mech-summary"), select = $("mech-select");
    panel.hidden = false;
    panel.after($("selection-title"), $("details"));
    summary.textContent = "";
    if (evidence.state) summary.appendChild(el("div", "", evidence.state));
    var counts = evidence.by_path;
    if (counts) {
      summary.append(el(counts.blocked ? "strong" : "span", "", t("mechBlocked") + " " + counts.blocked),
        el("span", "", " · " + t("mechClear") + " " + counts.clear + " · " + t("mechUnknown") + " " + counts.unknown));
    }
    if (evidence.fit_status) summary.appendChild(el("div", "", t("mechFit") + " · " + evidence.fit_status));
    select.textContent = "";
    select.setAttribute("aria-label", t("inspectMech"));
    select.appendChild(el("option", "", t("inspectMech")));
    this.mechanicalItems = [null];
    function choice(kind, entry) {
      var fact = mechanical(entry.doc);
      if (!fact) return;
      var text = fact.instance || entry.doc.id;
      if (kind === "marker") text += " · " + (Number.isFinite(fact.thickness_mm) ? Number(fact.thickness_mm.toPrecision(6)) + " mm · " : "") +
        (fact.path_id || entry.doc.id) + (fact.segment == null ? "" : " [" + fact.segment + "]");
      else if (fact.status) text += " · " + fact.status;
      select.appendChild(el("option", "", text));
      self.mechanicalItems.push({ kind: kind, entry: entry });
    }
    this.parts.forEach(function (p) { choice("part", p); });
    this.markerObjects.forEach(function (m) { choice("marker", m); });
    select.onchange = function () {
      var hit = self.mechanicalItems[select.selectedIndex];
      if (hit) {
        var part = self.mechanicalPart(hit);
        self.hiddenClasses.MECHANICAL = false;
        if (part) self.hiddenParts[part.doc.id] = false;
        if (hit.kind === "marker") self.hiddenRoles.MECH_PATH = self.hiddenRoles.MECH_CLIP = false;
        self.buildLegend();
        self.applyVisibility();
      }
      self.select(hit);
    };
    $("mech-focus").onclick = function () {
      var part = self.mechanicalPart(self.selected);
      if (part) self.frame(self.currentDirection(), self.camera.up.clone(), self.partsBox([part.doc.id]));
    };
  };

  Viewer.prototype.mechanicalPart = function (hit) {
    var fact = hit && mechanical(hit.entry.doc);
    if (!fact || !fact.instance) return null;
    return this.parts.find(function (p) { return mechanical(p.doc) && mechanical(p.doc).instance === fact.instance; });
  };

  Viewer.prototype.buildLegend = function () {
    var self = this, legend = $("legend"), counts = {}, samples = {};
    legend.textContent = "";
    if (this.realistic) this.parts.forEach(function (p) {
      var key = p.doc["class"], facts = p.doc.facts || {};
      if (samples[key] || hasCheckColour(facts)) return;
      var mesh = p.meshes[0], material = mesh && mesh.material;
      if (Array.isArray(material)) material = material[0];
      if (material && material.color) samples[key] = material.color.getStyle();
    });
    this.doc.parts.forEach(function (p) { counts[p["class"]] = (counts[p["class"]] || 0) + 1; });
    this.doc.markers.forEach(function (m) { counts[m["class"]] = (counts[m["class"]] || 0) + 1; });
    this.doc.classes.forEach(function (c) {
      var row = el("div", "legend-row"), label = el("label"), box = el("input");
      box.type = "checkbox";
      box.checked = !self.hiddenClasses[c.key];
      box.addEventListener("change", function () { self.hiddenClasses[c.key] = !box.checked; self.applyVisibility(); });
      label.appendChild(box);
      // a class is shown in the colours it is drawn in: a compound unit by its members' (lens glass, stop plate, ...)
      (c.swatches || [c.rgb]).forEach(function (rgb) {
        var sw = el("span", "swatch");
        sw.style.background = samples[c.key] || css(rgb);
        sw.style.opacity = c.alpha < 1 ? 0.75 : 1;
        label.appendChild(sw);
      });
      label.appendChild(el("span", "", lang === "zh-CN" ? c.zh : c.en));
      row.append(label, el("span", "count", String(counts[c.key] || 0)));
      legend.appendChild(row);
    });
    var parts = $("part-legend");
    if (parts) {
      parts.textContent = "";
      this.doc.parts.forEach(function (p) {
        var row = el("div", "legend-row"), label = el("label"), box = el("input");
        box.type = "checkbox";
        box.checked = !self.hiddenParts[p.id];
        box.addEventListener("change", function () { self.hiddenParts[p.id] = !box.checked; self.applyVisibility(); });
        // sources and planes are named by their class in the page's language; an optic by its own name
        var named = I18N.en["part_" + p["class"]] ? t("part_" + p["class"]) : p.label;
        label.append(box, el("span", "", p.id + (named && named !== p.id ? " · " + named : "")));
        row.appendChild(label);
        parts.appendChild(row);
      });
    }
    var beams = $("beam-legend");
    beams.textContent = "";
    // a beam's swatch in the colour the scene draws it in; on a panel it does not stand out against, with the beam casing
    var panel = cssColour(getComputedStyle(beams).backgroundColor) || cssColour(getComputedStyle(beams.parentNode).backgroundColor) || [1, 1, 1];
    var casing = this.doc.shading.beam_casing;
    function lineSwatch(b, dashed, accent) {
      var ink = accent ? [1, 72 / 255, 30 / 255] : self.look.beams[b.id].rgb, sw = el("span", "swatch line" + (dashed ? " dashed" : ""));
      sw.style.borderTopColor = css(ink);
      if (contrast(ink, panel) < MIN_BEAM_CONTRAST) {
        sw.classList.add("cased");
        sw.style.outline = "1px solid rgba(" + casing.rgb.map(function (c) { return Math.round(c * 255); }).join(",") + "," + casing.alpha + ")";
      }
      return sw;
    }
    var roles = [];
    var colours = [], measurements = { MECH_PATH: [], MECH_CLIP: [] };
    this.doc.beams.forEach(function (b) {
      b.runs.forEach(function (r) {
        var role = r.role === "SECONDARY_PUPIL" ? "PUPIL" : r.role;
        if (roles.indexOf(role) < 0) roles.push(role);
        if (measuredRole(role) && !measurements[role].some(function (c) { return c.rgb.join() === b.rgb.join(); })) measurements[role].push(b);
      });
      if (!b.runs.every(function (r) { return measuredRole(r.role); }) &&
          !colours.some(function (c) { return c.rgb.join() === b.rgb.join(); })) colours.push(b);
    });
    ["PRIMARY", "DESIGN_AXIS", "SECONDARY", "PUPIL", "REFERENCE", "MECH_PATH", "MECH_CLIP"].filter(function (r) { return roles.indexOf(r) >= 0; }).forEach(function (role) {
      var row = el("div", "legend-row"), label = el("label"), box = el("input");
      box.type = "checkbox";
      box.checked = !self.hiddenRoles[role === "DESIGN_AXIS" ? "PRIMARY" : role];
      box.addEventListener("change", function () {
        self.hiddenRoles[role === "DESIGN_AXIS" ? "PRIMARY" : role] = !box.checked;
        self.applyVisibility();
      });
      label.appendChild(box);
      var styles = self.doc.beam_styles || {};
      if (role === "REFERENCE") {
        // the reference axis is drawn grey and dashed whatever the beam's colour: one swatch in that style
        var ref = el("span", "swatch line dashed");
        ref.style.borderTopColor = css((styles.REFERENCE && styles.REFERENCE.rgb) || [0.45, 0.47, 0.52]);
        label.appendChild(ref);
      } else {
        (measurements[role] || colours).forEach(function (b) {
          var sw = lineSwatch(b, role === "SECONDARY", role === "DESIGN_AXIS" && self.axisAccent);
          sw.title = b.wavelength_nm ? b.wavelength_nm + " nm" : "";
          label.appendChild(sw);
        });
      }
      label.appendChild(el("span", "", t(role)));
      row.appendChild(label);
      beams.appendChild(row);
    });
    // This extra cue is for an uncoloured design axis only, never a wavelength or a traced ray.
    if (this.canAccentAxis) {
      var accent = el("div", "legend-row"), control = el("label"), check = el("input");
      check.type = "checkbox";
      check.id = "highlight-axis";
      check.checked = this.axisAccent;
      check.addEventListener("change", function () {
        self.axisAccent = check.checked;
        self.applyLook(self.look);
        self.buildLegend();
        self.requestRender();
      });
      control.append(check, el("span", "", t("axisContrast")));
      accent.appendChild(control);
      beams.appendChild(accent);
    }
    colours.forEach(function (b) {
      if (!b.wavelength_nm) return;
      var row = el("div", "legend-row count");
      var sw = lineSwatch(b, false);
      row.append(sw, el("span", "", t("wavelength") + " " + b.wavelength_nm + " nm"));
      beams.appendChild(row);
    });
  };

  Viewer.prototype.buildLabels = function () {
    var self = this, layer = $("labels");
    // A label sits on its part, often in the middle of the drawing: a press on it is a press on the drawing, so a drag from it
    // rotates like any other; without a drag it selects the label's part (the canvas's pointerup).
    function make(id, hit) {
      var d = el("div", "label", id);
      d.addEventListener("pointerdown", function (e) {
        self.pressedLabel = hit;
        self.renderer.domElement.dispatchEvent(new PointerEvent("pointerdown", e));
      });
      layer.appendChild(d);
      return d;
    }
    this.parts.forEach(function (p) {
      if (p.doc["class"] === "BREADBOARD") return;
      p.labelEl = make(mechanical(p.doc) ? p.doc.label : p.doc.id, { kind: "part", entry: p });
    });
    this.markerObjects.forEach(function (m) {
      m.labelEl = make(mechanical(m.doc) ? m.doc.label : m.doc.id, { kind: "marker", entry: m });
    });
  };

  Viewer.prototype.updateLabels = function () {
    var w = this.renderer.domElement.clientWidth, h = this.renderer.domElement.clientHeight, self = this;
    var placed = [];
    var items = [];
    var key = { OPTIC: 1, CUSTOMER_SUPPLIED: 1, OBSERVATION: 1 };
    var assembly = this.doc.view_kind === "EXPERIMENTAL_LAB_ASSEMBLY";
    var sel = this.selected && this.selected.entry;
    function wanted(entry, cls) {
      if (entry === sel) return true;
      if (self.labelMode === "off" || (entry.mesh && cls === "MECHANICAL" && self.labelMode !== "all")) return false;
      return self.labelMode === "all" || !assembly || !!key[cls];
    }
    this.parts.forEach(function (p) {
      if (p.labelEl) items.push({ el: p.labelEl, anchor: p.anchor.clone().add(p.offset), visible: p.group.visible && wanted(p, p.doc["class"]) });
    });
    this.markerObjects.forEach(function (m) {
      if (m.labelEl) items.push({ el: m.labelEl, anchor: m.anchor, visible: m.mesh.visible && wanted(m, m.doc["class"]) });
    });
    items.forEach(function (it) {
      var v = it.anchor.clone().project(self.camera);
      it.x = (v.x + 1) / 2 * w;
      it.y = (1 - v.y) / 2 * h;
      // A panned-out marker must not leave a label pinned to the edge of the drawing.
      it.show = it.visible && v.z < 1 && v.z > -1 && Math.abs(v.x) <= 1 && Math.abs(v.y) <= 1;
      it.el.style.display = it.show ? "block" : "none";
    });
    // Measure the visible labels together, before moving any of them.
    items.forEach(function (it) {
      if (it.show) it.box = it.el.getBoundingClientRect();
    });
    items.sort(function (a, b) { return a.y - b.y; });
    // The placed rectangles are ordered by top. Search every free vertical interval
    // in this column, including the space above and below a dense stack.
    function nearestTop(x, rw, rh, preferred) {
      var start = 0, best = null;
      function consider(end) {
        if (end < start) return;
        var top = Math.max(start, Math.min(preferred, end));
        if (best === null || Math.abs(top - preferred) < Math.abs(best - preferred)) best = top;
      }
      for (var i = 0; i < placed.length; i++) {
        var r = placed[i];
        if (x >= r.right + 1 || x + rw + 1 <= r.left) continue;
        consider(r.top - rh - 1);
        start = Math.max(start, r.bottom + 1);
      }
      consider(h - rh - 1);
      return best;
    }
    items.forEach(function (it) {
      if (!it.show) return;
      var rw = it.box.width, rh = it.box.height, gap = 14;
      var flip = it.x + gap + rw > w - 1 && it.x > w / 2;
      var x = Math.max(0, Math.min(w - rw - 1, flip ? it.x - gap - rw : it.x + gap));
      var bottom = h - rh - 1, preferred = Math.max(0, Math.min(bottom, it.y - 4 - rh / 2));
      var y = nearestTop(x, rw, rh, preferred);
      var otherX = flip ? it.x + gap : it.x - gap - rw;
      if (y !== preferred && otherX >= 0 && otherX + rw <= w - 1) {
        var otherY = nearestTop(otherX, rw, rh, preferred);
        if (otherY !== null && (y === null || Math.abs(otherY - preferred) < Math.abs(y - preferred))) {
          x = otherX; y = otherY; flip = !flip;
        }
      }
      if (y === null) y = preferred;
      var index = placed.findIndex(function (r) { return r.top > y; });
      placed.splice(index < 0 ? placed.length : index, 0, { left: x, right: x + rw, top: y, bottom: y + rh });
      // The leader still ends on the projected part when a neighbouring label moved this one vertically.
      var dx = it.x - (flip ? x + rw : x), dy = it.y - (y + rh / 2);
      it.el.classList.toggle("before-anchor", flip);
      it.el.style.setProperty("--leader-length", Math.hypot(dx, dy) + "px");
      it.el.style.setProperty("--leader-angle", Math.atan2(dy, dx) + "rad");
      it.el.style.left = x + "px";
      it.el.style.top = y + "px";
    });
  };

  Viewer.prototype.updateTriad = function () {
    var svg = $("triad"), m = this.camera.matrixWorld.elements;
    var right = new T.Vector3(m[0], m[1], m[2]), up = new T.Vector3(m[4], m[5], m[6]), back = new T.Vector3(m[8], m[9], m[10]);
    var dark = this.look.backdrop.dark;
    var axes = [["X", [1, 0, 0], dark ? "#ec8a8a" : "#d92626"], ["Y", [0, 1, 0], dark ? "#83cf92" : "#1a9933"], ["Z", [0, 0, 1], dark ? "#92aef2" : "#2659e6"]].map(function (a) {
      var v = new T.Vector3().fromArray(a[1]);
      return { name: a[0], color: a[2], x: v.dot(right) * 30, y: -v.dot(up) * 30, depth: v.dot(back) };
    });
    axes.sort(function (a, b) { return a.depth - b.depth; });
    var parts = ['<circle r="3" fill="' + (dark ? "#d8dde4" : "#333") + '"/>'];
    axes.forEach(function (a) {
      var short = Math.hypot(a.x, a.y) < 5;
      if (short) {
        parts.push('<circle r="6" fill="none" stroke="' + a.color + '" stroke-width="2"/>' +
          (a.depth > 0 ? '<circle r="2" fill="' + a.color + '"/>' : ''));
        parts.push('<text x="8" y="-8" font-size="11" fill="' + a.color + '">' + a.name + " " + (a.depth > 0 ? t("toward") : t("away")) + "</text>");
        return;
      }
      parts.push('<line x1="0" y1="0" x2="' + a.x + '" y2="' + a.y + '" stroke="' + a.color + '" stroke-width="2.5" stroke-linecap="round"/>');
      parts.push('<text x="' + a.x * 1.3 + '" y="' + (a.y * 1.3 + 4) + '" font-size="12" font-weight="600" text-anchor="middle" fill="' + a.color + '">' + a.name + "</text>");
    });
    svg.innerHTML = parts.join("");
  };

  Viewer.prototype.pick = function (e) {
    var rect = this.renderer.domElement.getBoundingClientRect();
    var ndc = new T.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    var ray = new T.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    var targets = [];
    this.parts.forEach(function (p) {
      if (p.group.visible) targets.push.apply(targets, p.meshes.filter(function (m) { return m.visible; }));
    });
    this.markerObjects.forEach(function (m) { if (m.mesh.visible) targets.push(m.mesh); });
    var hits = ray.intersectObjects(targets, false);
    if (!hits.length) return null;
    var mark = hits.find(function (h) { return h.object.userData.markerId && !h.object.material.depthTest; });
    var o = (mark || hits[0]).object;
    if (o.userData.markerId) {
      var m = this.markerObjects.filter(function (x) { return x.mesh === o; })[0];
      return { kind: "marker", entry: m };
    }
    var p = this.parts.filter(function (x) { return x.doc.id === o.userData.partId; })[0];
    if (!p) return null;
    var pick = { kind: "part", entry: p, surface: o.userData.surfaceId || null };
    var fact = mechanical(p.doc), first = hits[0], evidence = this.doc.identity && this.doc.identity.mechanical;
    // Display triangle only. Keep correspondence for a separate CAD query on the same
    // observation. Withhold edge and coincident hits instead of guessing a unique face.
    if (fact && evidence && fact.observation_id && fact.observation_id === evidence.observation_id &&
        p.meshes.length === 1 && first.barycoord && first.barycoord.toArray().every(function (w) { return w > 1e-6; }) &&
        (!hits[1] || hits[1].distance - first.distance > 1e-6)) {
      pick.meshPick = { instance: fact.instance, observation_id: fact.observation_id,
        triangle: first.faceIndex, weights: first.barycoord.toArray() };
    }
    return pick;
  };

  Viewer.prototype.classLabel = function (key) {
    var c = this.doc.classes.filter(function (x) { return x.key === key; })[0];
    return c ? (lang === "zh-CN" ? c.zh : c.en) : key;
  };

  Viewer.prototype.hover = function (e) {
    var self = this;
    if (this.hoverPending) return;
    this.hoverPending = true;
    requestAnimationFrame(function () {
      self.hoverPending = false;
      var hit = self.pick(e), tip = $("tooltip");
      if (!hit) { tip.style.display = "none"; return; }
      var d = hit.entry.doc, lines = [d.id + (d.label && d.label !== d.id ? " · " + d.label : "")];
      if (d.sku) lines.push(d.sku);
      if (hit.kind === "part") {
        var s = d.bounds.size_mm;
        lines.push(self.classLabel(d["class"]) + " · " + fmt(s[0]) + " × " + fmt(s[1]) + " × " + fmt(s[2]) + " mm");
        var sf = self.surfaceFacts(d, hit.surface);
        if (sf) lines.push(self.surfaceLine(sf));
      } else {
        lines.push(self.classLabel(d["class"]));
      }
      tip.textContent = lines.join("\n");
      var rect = $("stage").getBoundingClientRect();
      tip.style.left = (e.clientX - rect.left + 14) + "px";
      tip.style.top = (e.clientY - rect.top + 14) + "px";
      tip.style.display = "block";
    });
  };

  Viewer.prototype.select = function (hit) {
    var self = this, linked = this.mechanicalPart(hit), fact = hit && mechanical(hit.entry.doc);
    if (this.mechanicalItems) {
      $("mech-select").selectedIndex = hit && fact ? this.mechanicalItems.findIndex(function (i) { return i && i.entry === hit.entry; }) : 0;
      $("mech-focus").hidden = !linked;
      this.beamObjects.forEach(function (g) {
        g.children.forEach(function (o) {
          var data = o.userData.mechanical, role = o.userData.role;
          if (!data || !measuredRole(role)) return;
          var match = fact && fact.path_id && fact.path_id === data.path_id;
          var style = self.doc.beam_styles[role];
          o.material.linewidth = style.width_px + (match ? 2 : 0);
          o.material.opacity = match ? 1 : (fact && fact.path_id ? style.alpha * 0.25 : style.alpha);
          o.material.depthTest = !match && role !== "MECH_CLIP";
          o.renderOrder = role === "MECH_CLIP" ? 8 : (match ? 7 : 0.5);
        });
      });
    }
    this.parts.forEach(function (p) {
      var on = p === linked || (hit && hit.kind === "part" && hit.entry === p);
      p.meshes.forEach(function (m) {
        var picked = on && hit.surface && m.userData.surfaceId === hit.surface;
        var tint = picked ? 0x2f6fff : (on ? (hit.surface ? 0x0d2350 : 0x1f4fb8) : 0x000000);
        if (Array.isArray(m.material)) m.material.forEach(function (mat) { mat.emissive.setHex(tint); });
        else m.material.emissive.setHex(tint);
      });
      if (p.labelEl) p.labelEl.classList.toggle("selected", !!on);
    });
    this.markerObjects.forEach(function (m) {
      var active = !!(hit && hit.entry === m);
      if (m.labelEl) m.labelEl.classList.toggle("selected", active);
      if (mechanical(m.doc)) {
        m.mesh.material.opacity = !active && fact && fact.path_id ? 0.2 : 1;
        m.mesh.renderOrder = active ? 10 : 9;
      }
    });
    this.selected = hit;
    var details = $("details");
    details.textContent = "";
    if (!hit) {
      details.appendChild(el("span", "count", t("clickHint")));
      this.requestRender();
      return;
    }
    var d = hit.entry.doc, table = el("table");
    function row(k, v) {
      if (v === undefined || v === null || v === "" || (Array.isArray(v) && !v.length)) return;
      var tr = el("tr");
      var text = Array.isArray(v) ? v.map(function (x) {
        return typeof x === "object" ? Object.keys(x).map(function (kk) { return kk + " " + x[kk]; }).join(", ") : (typeof x === "number" ? fmt(x) : x);
      }).join(Array.isArray(v) && typeof v[0] === "object" ? "; " : ", ") : String(v);
      tr.append(el("td", "", t(k)), el("td", k === "id" ? "picked-id" : "", text));
      table.appendChild(tr);
    }
    row("id", d.id);
    row("name", d.label);
    row("sku", d.sku);
    row("cls", this.classLabel(d["class"]));
    if (hit.kind === "part") {
      var s = d.bounds.size_mm, mn = d.bounds.min_mm, mx = d.bounds.max_mm;
      row("size", fmt(s[0]) + " × " + fmt(s[1]) + " × " + fmt(s[2]) + " " + t("mm"));
      row("center", [0, 1, 2].map(function (i) { return fmt((mn[i] + mx[i]) / 2); }).join(", ") + " " + t("mm"));
    } else if (!fact || !fact.entry_mm) {
      row("position_mm", d.position_mm);
    }
    var facts = d.facts || {};
    if (fact) {
      // Keep long content identifiers and complete check records in the document.
      ["instance", "part", "occurrence_id", "role", "path_id", "status", "segment", "thickness_mm", "entry_mm", "exit_mm"].forEach(function (key) {
        var value = fact[key];
        row(key, Array.isArray(value) ? value.map(function (x) { return Number.isFinite(x) ? Number(x.toPrecision(8)) : x; }).join(", ") : value);
      });
      var counts = fact.path_counts;
      if (counts && counts.blocked != null) row("path_counts", t("mechBlocked") + " " + counts.blocked +
        " · " + t("mechClear") + " " + counts.clear + " · " + t("mechUnknown") + " " + counts.unknown);
      if (fact.check_count) row("check_count", fact.check_count);
      if (Array.isArray(fact.checks)) fact.checks.forEach(function (check) {
        row("checks", [check.id, check.kind, check.status].filter(Boolean).join(" · "));
        row("mechOther", check.other);
        ["minimum_mm", "gap_mm", "interference_mm3"].forEach(function (key) { row(key, check[key]); });
      });
    }
    Object.keys(facts).forEach(function (k) {
      if (k === "mechanical" || (fact && k === "highlighted")) return;
      if (k === "display_finishes" || k === "board_top_z_mm") return;
      if (k === "body_key" && facts.body_key === facts.display_body_key) return;
      if ((k === "mounting_holes" || k === "taps_mm") && Array.isArray(facts[k]) && facts[k].every(Array.isArray)) {
        row(k, facts[k].map(function (point) { return "(" + point.join(", ") + ")"; }).join(" · "));
        return;
      }
      row(k, pickedFactText(k, facts[k]));
    });
    details.appendChild(table);
    if (hit.meshPick) {
      var copy = el("textarea");
      copy.readOnly = true;
      copy.value = JSON.stringify(hit.meshPick);
      copy.setAttribute("aria-label", t("meshPick"));
      copy.onclick = function () { copy.select(); };
      details.append(el("h2", "", t("meshPick")), copy);
    }
    if (hit.kind === "part" && d.surfaces && d.surfaces.length) this.surfacePanel(details, hit);
    this.requestRender();
  };

  Viewer.prototype.surfaceFacts = function (partDoc, surfaceId) {
    if (!surfaceId || !partDoc.surfaces) return null;
    return partDoc.surfaces.filter(function (s) { return s.surface_id === surfaceId; })[0] || null;
  };

  Viewer.prototype.surfaceLine = function (s) {
    var shape = s.sag ? " · " + s.sag.split(":")[0] : "";  // a two-variable sag shape: its kind and normalization, the terms in the facts below
    if (s.radius_mm === undefined && s.sag) return t("surface") + " " + s.surface_id + " · " + t(s.role) + shape;
    return t("surface") + " " + s.surface_id + " · " + t(s.role) + (s.radius_mm !== undefined ? " · R " + fmt(s.radius_mm) + " mm" : " · R ∞") + shape;
  };

  // The selected part's optical surfaces: a box per surface shows / hides it, a click on its name selects it; the
  // selected surface's published facts (profile, clear aperture, media) follow.
  Viewer.prototype.surfacePanel = function (details, hit) {
    var self = this, d = hit.entry.doc;
    var off = this.hiddenSurfaces[d.id] || (this.hiddenSurfaces[d.id] = {});
    details.appendChild(el("h2", "", t("surfaces")));
    d.surfaces.forEach(function (s) {
      var row = el("div", "legend-row"), box = el("input");
      box.type = "checkbox";
      box.checked = !off[s.surface_id];
      box.addEventListener("change", function () { off[s.surface_id] = !box.checked; self.applyVisibility(); });
      var name = el("span", hit.surface === s.surface_id ? "surface-name selected" : "surface-name", self.surfaceLine(s));
      name.addEventListener("click", function () { self.select({ kind: "part", entry: hit.entry, surface: s.surface_id }); });
      row.append(box, name);
      details.appendChild(row);
    });
    details.appendChild(el("div", "count", t("surfaceHint")));
    var sf = this.surfaceFacts(d, hit.surface);
    if (!sf) return;
    var table = el("table");
    Object.keys(sf).forEach(function (k) {
      var v = sf[k];
      if (v === undefined || v === null) return;
      var text = Array.isArray(v) ? v.map(function (x) { return typeof x === "number" ? fmt(x) : x; }).join(", ") : (k === "role" ? t(v) : valueText(v));
      if (k === "reflective_side") text = t("side_" + v);
      var tr = el("tr");
      tr.append(el("td", "", t(k === "surface_id" ? "surface" : k)), el("td", "", text));
      table.appendChild(tr);
    });
    details.appendChild(table);
  };

  // ------------------------------------------------------------------------------------------------ render loop

  Viewer.prototype.resize = function () {
    var stage = $("stage"), w = Math.max(stage.clientWidth, 1), h = Math.max(stage.clientHeight, 1);
    this.renderer.setSize(w, h, false);
    this.width = w;
    this.height = h;
    this.lineMaterials.forEach(function (m) { m.resolution.set(w, h); });
    if (this.autoFrame) {
      var f = this.autoFrame;
      this.frame(f.dir, f.up, f.box, f.aim);
    } else {
      var c = this.camera, pose = { near: c.near, far: c.far, zoom: c.zoom };
      if (c.isOrthographicCamera) {
        pose.left = c.left;
        pose.right = c.right;
        pose.top = c.top;
        pose.bottom = c.bottom;
        resizeBounds(pose, w / h);
      }
      if (checkedProjection(c, w / h, pose)) applyProjection(c, w / h, pose);
    }
    this.renderNow();
  };

  Viewer.prototype.requestRender = function () {
    var self = this;
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(function () { self.pending = false; self.renderNow(); });
  };

  Viewer.prototype.renderNow = function () {
    this.camera.updateMatrixWorld();
    this.updateOutlines();
    if (this.realistic) this.contact.draw(this.renderer, this.scene, this.camera, this.mode === "spaced");
    this.renderer.render(this.scene, this.camera);
    this.updateLabels();
    this.updateTriad();
  };

  // The drawing's backdrop: a vertical gradient (sRGB colours, top to bottom), row 0 of the texture at the bottom.
  function backdropTexture(backdrop) {
    var rows = 256, data = new Uint8Array(rows * 4);
    for (var i = 0; i < rows; i++) {
      var k = i / (rows - 1);
      for (var j = 0; j < 3; j++) data[i * 4 + j] = Math.round(255 * (backdrop.bottom[j] * (1 - k) + backdrop.top[j] * k));
      data[i * 4 + 3] = 255;
    }
    var texture = new T.DataTexture(data, 1, rows);
    texture.colorSpace = T.SRGBColorSpace;
    texture.magFilter = T.LinearFilter;
    texture.minFilter = T.LinearFilter;
    texture.needsUpdate = true;
    return texture;
  }

  function fail(message) {
    var main = $("main");
    main.textContent = "";
    main.appendChild(el("div", "", message));
    main.firstChild.id = "error";
  }

  loadDocument().then(function (doc) {
    try {
      var viewer = new Viewer(doc);
      viewer.init();
      window.__opensciViewer = viewer;
    } catch (e) {
      fail(t("webgl") + " " + (e && e.message ? e.message : ""));
    }
  }, function (e) {
    fail(t("loadError") + " " + (e && e.message ? e.message : ""));
  });
})();
