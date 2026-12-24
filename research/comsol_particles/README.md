# 平板、几何和粒子数据的三种复核

## 只读已有结果

在含 `research/` 的目录执行。以下命令使用已有结果，不启动商业程序。平板目录依次是粗网格求解、重开、细网格求解、重开。粒子目录需包含旧释放、采样时刻和探测事件。使用匹配的仓库版本和读写依赖。平板复核按同批次受管凭据核对模型与重开输入。旧档若仅有内容摘要或暂存副本，独立核对会读取相关 MPH。

```text
python -m research.comsol_particles.plate_evidence COARSE_SOLVE COARSE_READ FINE_SOLVE FINE_READ
python -m research.comsol_particles.compare PARTICLES_JSONL LEGACY_DIR
```

[平板复核](plate_evidence.py) 从[适配器](../../src/msdesign/adapters/comsol/plate.py)取得已核对的网格和采样，再和解析解比较。新算与复用都执行相同的科学判断。原生动作成功后，即使解析对照超差，也保留实际结果与消耗。粒子对照用 [audit](compare.py)，先看固定槽位和时刻覆盖，再看端点误差。`extract_candidate` 会请求原生提取。

## 原生操作

需要实际在另一目录打开平板 MPH 时，主调度者核账并确认空闲后可调用 `python -m research.comsol_particles.run_plate BATCH BIN VERSION --input-model SOLVED_MPH`。这可能编译 Java 并启动 COMSOL 读取。已有相同记录时可直接复用。切勿把 `--mesh-level` 当作读回参数，它会请求新求解。

[平板入口](run_plate.py) 只接受已有批次。新求解须有求解授权，输入模型和新网格互斥。切换输出目录不表示可重新求解。模型内容变化后不能只凭文件名复用。

[几何入口](run_geometry.py) 传 `geometry=instrument.layout.electrode_geometry` 和 `ideal_grids=instrument.ideal_grids`。重开时指定已保存的 `input_model`。新建或求解缺少可比依据时，使用[单项探索额度](../../src/msdesign/execution/README.md#预览和派发)。`space_bytes` 指定该操作的总安排量，包含输入副本、配置、结果和临时用盘。已安装的 STEP 分件传 `placed_steps`。按[建域与读回](../../src/msdesign/adapters/comsol/modeling.md#几何改动)核对独立域、组、理想栅及参考量，缺少独立依据的量保留为待验。
