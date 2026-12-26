# MSDesign Desktop 0.3.1 for Windows

Extract the entire portable folder and open **MSDesign.exe**. Keep `_internal`, `Examples` and `Notices` beside it. Reference calculations and data viewers run without a separate Python installation, SIMION or COMSOL.

## First run · Collector and pulse readout

1. Open **Settings…**. The default data folder is **MSDesign Data** under Windows Documents. Use an empty local folder or an existing MSDesign data root. Choose a private location with enough free space, outside the application and synced folders.
2. Select **Research examples → R12 Collector and pulse readout**. In **Simulation → Method**, keep `reference` and `trace`. Check the aperture direction. **Preview inputs** shows the source, aperture and probes without starting a solver.
3. **Save project…** writes a `.msproj.json` file. Select **Review run…** in Simulation. Check the condition, backend and location before confirming. A matching job reopens if one exists.
4. In **Jobs**, wait for **Completed** and select **Open result**. In **Analysis → Results**, inspect **Trajectories** and **Crossings**. Pick a row to locate that particle in **Layers**.
5. Compare the voltage in **Detection** with the histogram in **Analysis → Spectra**. Eight crossings yield five timer records. Overlapping pulses can share one threshold crossing. In **Detection → Readout**, set **Threshold (mV)** to 120 and choose **Reprocess full voltage**. The new histogram has three records. The saved result stays unchanged.

## Workspaces

| Workspace | Main controls |
|---|---|
| Geometry | Select a part in **Model** or the 3D view. Edit dimensions, align members and check clearances. **Detach** separates a linked instance. Clipping changes visibility only. |
| Electrical | Follow **Wiring** through signed gains to potential groups. Edit supplies in **Waveforms**. Set coil and wire currents here. |
| Fields | Choose a reference field, a map or `electrodes` for a native solution. Add static magnetic sources and prescribed gas profiles. Uniform and mapped electric fields use supplied values independently of electrode voltages. |
| Particles | Choose a box, disk or table. Enter rows as `[ID, weight, time_s, x_m, y_m, z_m, vx_m_s, vy_m_s, vz_m_s]`. Preserve integer IDs. |
| Interactions | Set elastic collision parameters. Vacuum disables gas collisions. Ideal grids allow passage in both directions. Solid frames can stop particles. Wire losses are excluded. |
| Detection | Select a single-channel response. Timer and ADC modes require individual unit counts. For weighted counts choose **Linear expectation**. Replay needs a complete independent voltage trace and a known ready timer. |
| Simulation | Use `field` for probes, `trace` for motion or `voltages` for installed potential groups. Retrospective `replay` uses a preflight to schedule a DC step or an R05 quench and extraction before retracing the same births. |
| Sweeps & Optimization | Enable **Run as a parameter study** with a tracking method. Choose a variable, optional additional axes, objective, minimum transmission and evaluation limit. Constraints accept inclusive lower and upper limits. |
| Analysis | Inspect probes, phase space, trajectories, end states and spectra. **Arrivals** selects the first directed crossing. **Crossings** includes repeated visits to the observation plane. **Grid crossings** lists ideal grid passages separately when recorded. An active particle at cutoff has no final loss assignment. |

**Duplicate…** creates a condition on the same design. For comparison, open result A, select B in **Jobs** and choose **Compare**. **Paired arrivals** checks births, weights, plane and direction. To restore 3D overlays for a single run, choose **Open inputs** and then **Open result**. **Apply candidate…** loads a parameter choice as a new draft.

For R05 capture, **Results → Capture** shows all tied occupancy peaks by weight and the earliest selected time. The peak becomes known at the end of the window. **Births** marks particles present at that peak. **Preflight** compares aperture arrivals before and after replay.

## Try a two-axis sweep

1. Open **Research examples → R01 Axial plate gap and replay**. Keep `reference` and `trace`. Enable the parameter study. Set **Mode** to `sweep`, **Variable** to `source.energy_ev` and **Values** to `[8,10]`.
2. In **Additional axes**, enter `[{"parameter":"source.mass_u","values":[80,100]}]`. Set **Constraints** to `[{"metric":"mean_time_s","upper":8.5e-7}]`. Maximize `transmission` with an evaluation limit of at least four.
3. Use **Review run…**, open the completed result and select **Analysis → Results → Candidates**. Of four combinations, 8 eV at 100 u exceeds the time limit. The other three tie at full transmission. The report retains the first best trajectory set. Change **X** to compare by mass and **Y** to inspect mean time.

For local tuning choose `optimize`. Set lower and upper bounds, start, step and resolution for each axis. In each **Additional axes** entry replace `values` with `lower`, `upper`, `start`, `step` and `resolution`. The search checks neighboring points and reduces the step when improvement stalls. A missing objective or failed constraint can stop tuning with **insufficient feedback**. The best measured result may be local.

## Open experimental data

**Analysis → Spectra → Open file…** works without an instrument model. For `.mzML` or `.mzML.gz`, enter the native spectrum ID or leave it blank for the first scan. **Compare…** overlays compatible records. Centroid lists lack the underlying peak widths.

| Two-column CSV | Header |
|---|---|
| Waveform | `time_s,voltage_v` or `time_s,current_a` |
| Trigger-relative profile | `flight_time_s,voltage_v` or `flight_time_s,current_a` |
| Mass profile or peak list | `mz_th,intensity` or `centroid_th,intensity` |

Set the window and maximum gap in plot units. For TOF calibration enter at least two reference pairs, one per line, in µs and Th. The fit covers the reference interval. Export numeric CSV columns or supported MS1 mzML scans. Keep originals for metadata. **Detection → Save acquisition copy…** preserves the voltage and available readout in a separate `.h5` file.

For two synchronized inputs on one timer, open the first complete voltage trace in **Detection**, set **Readout** and choose **Shared timer…** to load the second. Use distinct channels from the same experiment with matching start and end times. The second CSV uses its filename stem as the channel name. Select physical priority only when known. The panel compares independent and shared counts for both inputs and sends the chosen channel to **Spectra**. **Reprocess full voltage** returns to independent timing.

## Choose a backend

**R01 Axial plate gap and replay**, **R06**, **R08** and **R12** use local reference models. The axial examples neglect fringe fields. Several sector, lens, RF guide, gas transfer and EI examples need native software. With the supplied models, R09 targets analyzer electrostatics. R10 and R11 inspect installed voltages in RF–IP–MR and Full-Instrument-67. Examples illustrate specific mechanisms. Whole-instrument performance needs separate validation.

Run native jobs only with an authorized batch, compatible licensed software and adequate resources. In **Settings…** configure the SIMION executable and seed workbench for flights. Gas flights also require HS1. For COMSOL, enter the installed version and folder containing `comsolcompile.exe` and `comsolbatch.exe`. Check cores and allowances for the entire submission, including replay and candidates. Zero disables the corresponding Fly or Solve action. Preparation and reads may still invoke vendor software.

For a new COMSOL model, explicitly set **Settings… → Unmeasured native action (MiB)** (`exploration_mib`) within the approved disk budget. It applies per action. Zero prevents a new COMSOL submission. A replay needs both a preflight and a controlled run. The first evaluation must fit the allowances. A sweep can require many more actions.

Run one study at a time per data folder. During an exclusive disk allocation, wait for the active action to finish before submitting another study. Editing and viewing previous results remain available. A named condition with the same inputs reopens the previous submission, including a failure. Review the evidence and authorization before deliberately choosing a fresh data root for a new attempt.

Use R10 installed voltages first. The full LP to MR transient example asks for a large three-dimensional mesh and about 1,000 field times. Check memory, disk and mesh resolution independently before attempting it. A wiring check or a few launch points cannot establish whole-instrument transmission. R11 retains the three transparent OA grids in the simulation inputs and exports the metal as 67 separate solids.

## Save and transfer work

Use **Jobs → Open report file…** for a received or restored `result.h5`. This opens the data for analysis without binding it to the current design, enabling 3D overlays, or granting permission to run. Use **Open result** for a managed job. Verify the archive separately before relying on a restored report.

- **Save project…** retains the design, conditions and analysis settings. Use a new filename for each revision. **Open project…** restores these inputs. Measurements and job reports stay separate. **File → Open…** and **Save model as…** handle `.msd.json` and `.msd.zip` models. **File → Export** prepares offline STEP, SIMION or COMSOL inputs. STEP omits ideal grid faces.
- **Jobs → Folder** shows the job directory. It contains submitted inputs in `input.json`, local settings in `local.json` and, after completion, the report in `result.h5`. **Stop…** requests a stop between candidates. **Continue…** resumes a clean stop with the original local settings. Inspect failed or unconfirmed jobs before any new submission.
- On another PC, open the project, reconnect external STEP files and field maps, then check local settings and permissions. Transfer only approved data. **Data** can archive, verify or restore registered products. Review files and space in **Preview** before **Confirm operation…**. Quarantine is reversible and frees no space. Leave managed files in place.
