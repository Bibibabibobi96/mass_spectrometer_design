# MSDesign Desktop 0.10.0 for Windows

Extract the entire portable folder and open **MSDesign.exe**. Keep `_internal`, `Examples` and `Notices` beside it. Reference calculations and data viewers run without a separate Python installation, SIMION or COMSOL.

## Editing a design for another instrument

Use **Insert → Component** for a starting design. Choose the instance in **Geometry**. Edit the main dimensions first, then expand **Advanced** or **Local changes**. Before **Apply**, check **Installed values** and the list of edited and moved instances. Hover over the list to see all followers. Check solid clearances separately.

**Geometry** and **Sweeps & Optimization** share the same default display units. For example, `design.half_gap_m` in an ionization cell displays the full **Cell gap X** in mm. Entering 10 sets the stored half-gap to 0.005 m. Double-clicking a unit in the geometry tree changes only that view. Sweep inputs use the unit shown beside the variable. Control points marked **1** are dimensionless. Stored project values retain the model units.

In **Simulation → References**, choose which inputs follow a site. The values stay the same when you change a reference. Enter local offsets for attached inputs and lab coordinates for fixed ones. Leave **Radius** and **Half widths** on **Auto** to inherit a bound site's circle, annulus or oriented rectangle. To keep the size fixed, enter a radius and optional inner radius, or two half-widths and a width axis. Enter signed margins around geometry for bound domains. Generated path probes and explicit point lists are mutually exclusive. Preview before submitting.

Try R05 capture with LP length changed from 14 to 20 mm and extraction offset set to +1 mm. With the pressure split fixed, the exit and capture center move from 7 to 11 mm along X. The two gas regions still meet at X = 0. A mount that holds the inlet fixed instead will move the split if you change HP length. Use the geometry inspection to check interference between customized electrodes before simulation.

This release revises component dimensions, names for individual rings, installation references and emission settings. Use the supplied 0.10 examples. Keep older project files with the version that created them.

## First run · Collector and pulse readout

1. Open **Settings…**. The default data folder is **MSDesign Data** under Windows Documents. Use an empty local folder or an existing MSDesign data root. Choose a private location with enough free space, outside the application and synced folders.
2. Select **Research examples → R12 Collector and pulse readout**. In **Simulation → Method**, keep `reference` and `trace`. Check the aperture direction. **Preview inputs** shows the source, aperture and probes without starting a solver.
3. **Save project…** writes a `.msproj.json` file. Select **Review run…** in Simulation. Check the condition, backend and location before confirming. A matching job reopens if one exists.
4. In **Jobs**, wait for **Completed** and select **Open result**. In **Analysis → Results**, inspect **Trajectories** and **Crossings**. Pick a row to locate that particle in **Layers**.
5. Compare the voltage in **Detection** with the histogram in **Analysis → Spectra**. Eight crossings yield five timer records. Overlapping pulses can share one threshold crossing. In **Detection → Readout**, set **Threshold (mV)** to 120 and choose **Reprocess full voltage**. While **Readout pending** is visible the chart still shows the previous acquisition. After reprocessing, the new histogram has three records. The saved result stays unchanged. For **Response pending**, use **Build from crossings** with the complete flight record.

**Project** holds revisions, condition management and file exchange. **Tools** opens jobs, storage and local settings on every page. **Help** includes this guide. Ctrl+O and Ctrl+S open and save research projects. Use File for individual models.

For an incoming flight, open the report in **Jobs** or receive the package in **Project**. Select **Detection → Build from crossings** to try a new detector offline. This needs complete two-way crossings, the original population and physical count weights. A unit relative weight still describes a proportion. Use **Linear expectation** for weighted physical counts. Only individual unit counts support timer or ADC output. A voltage-only copy supports a new readout when the full hardware trace is present.

Opening a detached report keeps the current project geometry. Check **Source** above the voltage and spectrum before comparing results. For the matching geometry and inputs, receive the project bundle and open its project.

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
| Sweeps & Optimization | Enable **Run as a parameter study**. Choose a variable, optional additional axes, objective and evaluation limit. Motion studies also offer a minimum transmission. Constraints accept inclusive lower and upper limits. |
| Analysis | Inspect probes, phase space, trajectories, end states and spectra. **Arrivals** selects the first directed crossing. **Crossings** includes repeated visits to the observation plane. **Grid crossings** lists ideal grid passages separately when recorded. An active particle at cutoff has no final loss assignment. |

Double-click a part in **Model** to return to Geometry. **Layers → Source detail** zooms into the existing births. **Context** restores the wider view. **Duplicate…** creates a condition on the same design. For comparison, open result A, select B in **Jobs** and choose **Compare**. **Paired arrivals** checks births, weights, plane and direction. To restore 3D overlays for a single run, choose **Open inputs** and then **Open result**. **Apply candidate…** loads a parameter choice as a new draft. Use the list in Layers to toggle matching-model overlays and choose shared or individual field scales. Particle linking requires the same birth population.

**Processor** contains the two pressure sections. Add a multipole separately if the design needs one. Use the updated instrument examples with this release. Open earlier processor, gun, cell and hyperbolic rod definitions with their original release. Splitting the guide requires checking placements, wiring and timing.

In **Geometry → Processor**, set **Shield inside Y** and **Shield inside Z** to the full internal dimensions in mm. For example, 8 and 6.4 give an 8 × 6.4 mm opening inside the housing. **Shield thickness** controls the walls and end plates separately from the blades. Both sections and the three insulating collars follow the same cross-section. The inlet and the low-pressure side slit are the only external openings. Check clearances and alignment after resizing. STEP includes the collars. Electrical projections omit them and do not model dielectric or sealing performance.

In **Geometry → Local changes**, select **Add electrode…** and choose a name. On a processor blade such as `pull`, a positive **Edge sag** curves the edges away from the axis. Expand **Adjustment** to edit the displacement in processor coordinates. On straight multipoles, choose **Inherit** to follow the common profile or select a separate profile and edit its dimensions. Routed rods retain round sections. **Remove** restores the standard electrode. Use **Apply** to accept the draft or **Revert** to discard it.

For **Orthogonal accelerator**, double-click the **Value** of **Plate size** and **Aperture size**. In mm, enter `[12, 8]` and `[6, 4]` for rectangular full X and Y lengths or `[12]` and `[6]` for circular diameters. Apply both edits together.

The shield wall and rear cap follow the outer plate shape. **Shield gap** is the radial or X clearance. A rectangular shield can have a separate Y clearance. Adjust rear clearance and thickness independently. **Shield setback** moves the open rim back from the exit. For the negative X inlet, set **Port size** to full Y and Z lengths such as `[3, 1]` or a diameter such as `[1]` in mm. **Port offset** starts at the middle of the first gap. Check inlet alignment and clearance after editing. Keep existing ring keys in physical order when inserting rings. Check linked observation sites and wiring after changing any member name.

For **Prism** and **Stripe**, set **Start bridge** and **End bridge** independently in mm, measured inward from minimum and maximum local Y. Zero leaves that end open. On the prism only the grounded frame is bridged. **Shield gap** separates the triangle from the frame, **Frame width** sets the minimum rim and **Shield thickness** sets its X thickness per side.

For **Stripe** or each pair in **Dual stripe analyzer**, **Extend start** and **Extend end** continue both edge curves to flat cuts beyond the original Y interval. Set extensions larger than the corresponding bridges to leave room beyond the endpoints. Check the clear channel after changing either value.

**MR analyzer** separates dimensionless stripe control points from the physical length, height and offsets. **Magnetic reference** shows a nominal orbit and frames. Set magnetic sources separately in **Fields**. Uniform B extends outside the reference sector and omits finite pole edges.

In **Particles → Emission / EI…**, **Regenerate from installed emitter** resamples the current surface with the chosen seed each time the design changes. Clear it to keep a fixed table of lab births. Check the emitter clearance and preview both the source and exit window before comparing designs.

For R05 capture, **Results → Capture** shows all tied occupancy peaks by weight and the earliest selected time. The peak becomes known at the end of the window. **Births** marks particles present at that peak. **Preflight** compares aperture arrivals before and after replay.

## Try a two-axis sweep

Use **Simulation → Method → geometry** to compare installed dimensions or `min_clearance_m` locally. For field-only comparisons use `field` and choose a probe metric. Peak and mean values summarize the sampled points. Check probe coverage and numerical accuracy before interpreting an extremum. Changing a variable resets its range to the baseline. Set new bounds, step and resolution before optimizing. For a study that changes the observation aperture, either enter a fixed window or explicitly enable **Allow different observation sizes**. Inspect each window in **Candidates** before comparing transmission.

**Window transmission** is the weighted fraction observed by cutoff. **Pending** leaves open whether more particles could arrive. The upper bound includes possible later arrivals. **Not reported** means the record lacks the final outcome evidence. Candidate rankings use reported values without numerical or statistical error bounds.

1. Open **Research examples → R01 Axial plate gap and replay**. Keep `reference` and `trace`. Enable the parameter study. Set **Mode** to `sweep`, **Variable** to `source.energy_ev` and **Values** to `[8,10]`.
2. In **Additional axes → Edit…**, add a row for `source.mass_u` and enter `80, 100` under **Values**. In **Constraints → Edit…**, add a row for `mean_time_s`, leave **Lower** blank and set **Upper** to `8.5e-7`. Maximize `transmission` with an evaluation limit of at least four.
3. Use **Review run…**, open the completed result and select **Analysis → Results → Candidates**. Of four combinations, 8 eV at 100 u exceeds the time limit. The other three tie at full transmission. The report retains the first best trajectory set. Change **X** to compare by mass and **Y** to inspect mean time.

Use **Other objectives** in a sweep to compare trade-offs. **Pareto** marks eligible rows where improving one objective requires giving up another. **Retained** identifies the single detailed result, chosen by objective order. Size metrics use the installed world-axis envelope, which can be conservative. Maximum voltage uses actual group wiring. Unresolved peaks or voltage extrema stay unknown. Capture fraction uses original population weights. For resolving power supply **TOF references (s, Th)** from one calibrated branch valid for all candidates. The method measures an isolated pre-discriminator voltage peak in the calibrated range.

For single-objective local tuning choose `optimize`. Set lower and upper bounds, start, step and resolution for every axis. The search checks neighboring points and reduces the step when improvement stalls. A missing objective or failed constraint can stop tuning with **insufficient feedback**. The best measured result may be local.

## Open experimental data

**Analysis → Spectra → Open file…** works without an instrument model. For `.mzML` or `.mzML.gz`, leave the scan blank for the first scan. Enter a native spectrum ID or a position such as `#2` and choose **Load scan**. Check the polarity, MS level and retention time when present. **Compare…** overlays compatible records. **Compare by base peak** scales only the view. Centroid lists lack the underlying peak widths.

| Two-column CSV | Header |
|---|---|
| Waveform | `time_s,voltage_v` or `time_s,current_a` |
| Trigger-relative profile | `flight_time_s,voltage_v` or `flight_time_s,current_a` |
| Mass profile or peak list | `mz_th,intensity` or `centroid_th,intensity` |

Set the window and maximum gap in plot units. For TOF calibration enter at least two reference pairs in **Spectra**, one per line, in µs and Th. The fit covers the reference interval. Export numeric CSV columns or supported MS1 mzML scans. Keep originals for metadata.

**Detection → Open voltage or report…** opens a full voltage CSV or a saved report. **Use saved settings** restores recorded controls. Choose **Build from crossings** to change detector response using a report with a complete two-way observation window. **Reprocess full voltage** changes only readout. Both work offline. Check the resulting histogram or choose **Voltage relative to trigger** in **Spectra**. **Save acquisition copy…** preserves the voltage and available readout in a separate `.h5` file.

For two synchronized inputs on one timer, open the first complete voltage trace in **Detection**, set **Readout** and choose **Shared timer…** to load the second. Use distinct channels from the same experiment with matching start and end times. The second CSV uses its filename stem as the channel name. Select physical priority only when known. The panel compares independent and shared counts for both inputs and sends the chosen channel to **Spectra**. **Reprocess full voltage** returns to independent timing.

## Choose a backend

**R01 Axial plate gap and replay**, **R06**, the uniform and current-loop **R08** examples and **R12** use local reference models. The axial examples neglect fringe fields. Several sector, lens, RF guide, gas transfer and EI examples need native software. With the supplied models, R09 targets analyzer electrostatics. R10 and R11 inspect installed voltages in RF–IP–MR and Full-Instrument. Examples illustrate specific mechanisms. Whole-instrument performance needs separate validation.

Run native jobs only with an authorized batch, compatible licensed software and adequate resources. In **Settings…** configure the SIMION executable and seed workbench for flights. Gas flights also require HS1. For COMSOL, enter the installed version and folder containing `comsolcompile.exe` and `comsolbatch.exe`. Check cores and allowances for the entire submission, including replay and candidates. Zero disables the corresponding Fly or Solve action. Preparation and reads may still invoke vendor software.

For a new COMSOL model, explicitly set **Settings… → Unmeasured native action (MiB)** (`exploration_mib`) within the approved disk budget. It applies per action. Zero prevents a new COMSOL submission. A replay needs both a preflight and a controlled run. The first evaluation must fit the allowances. A sweep can require many more actions.

Run one study at a time per data folder. During an exclusive disk allocation, wait for the active action to finish before submitting another study. Editing and viewing previous results remain available. A named condition with the same inputs reopens the previous submission, including a failure. Review the evidence and authorization before deliberately choosing a fresh data root for a new attempt.

## Solve a magnetic lens

Choose **R08 COMSOL winding and vacuum map**. Set winding radii, Z range, turns, optional permanent rings and linear poles in **Fields → Magnetic**. Set signed current in **Electrical → Coil / wire currents**. Positive current circulates around +Z by the right-hand rule. Remanence is signed along Z. Use a licensed COMSOL installation for the axisymmetric **magnetostatic** action. Set a cylindrical air domain with ±R for X and Y and separate Z limits. This action uses the magnetic sources alone.

**Simulation → Probes** accepts individual vacuum sites or an ordered XYZ grid. Changing probes alone reads the matching stored solution in this data folder. Check the domain boundary and mesh errors before using the field. Open matching inputs and result, then choose **Fields → Magnetic → Export magnetic map…**. The whole box must be in vacuum. Enter the returned frame and basis when using that map as the sole replacement for those sources. Keep the original condition. For motion use a separate condition with a supported prescribed field or SIMION map. Avoid sampling outside its volume.

## Instrument checks

Use R10 installed voltages first. **Dynamic LP to MR - coarse check** keeps the actual pulse and motion window with automatic mesh 9 for a functional test. It cannot establish aperture accuracy or transmission. The full LP to MR transient example asks for a large three-dimensional mesh and about 1,000 field times. Check memory, disk and mesh resolution independently before attempting it. A wiring check or a few launch points cannot establish whole-instrument transmission. R11 retains the three transparent OA grids in the simulation inputs and exports 69 metal parts and three insulating collars. The OA inlet faces the processor outlet.

## Save and transfer work

Use **Jobs → Open report file…** for a received or restored `result.h5`. This opens the data for analysis without binding it to the current design, enabling 3D overlays, or granting permission to run. Use **Open result** for a managed job. Verify the archive separately before relying on a restored report.

- **Save project…** retains the design, conditions and analysis settings. Use **Project → Save revision…** before changing a candidate and then save the project. **Project → Restore revision…** restores a named snapshot. **Project → Open project…** restores the saved inputs. Measurements and job reports stay separate. **File → Open model…** and **Save model as…** handle `.msd.json` and `.msd.zip` models. **File → Export** prepares offline STEP, SIMION or COMSOL inputs. STEP omits ideal grid faces.
- **Jobs → Folder** shows the job directory. It contains submitted inputs in `input.json`, local settings in `local.json` and, after completion, the report in `result.h5`. **Stop…** requests a stop between candidates. **Continue…** resumes a clean stop with the original local settings. Inspect failed or unconfirmed jobs before any new submission.
- **Project → Exchange files…** creates a portable package with the selected design, conditions, external STEP references and field maps. Choose saved revisions and parameter studies separately. To send results, select a completed job and choose that source in the dialog. Share field samples or a result snapshot with optional trajectory IDs. Selection does not change population statistics. Solver installations, permissions, PA and MPH files stay local.
- On another PC, use **Receive package…** in the same dialog, choose a new folder, and check local settings and permissions. Transfer only approved data. **Data** can archive, verify or restore registered products. Review files and space in **Preview** before **Confirm operation…**. Quarantine is reversible and frees no space. Leave managed files in place.
