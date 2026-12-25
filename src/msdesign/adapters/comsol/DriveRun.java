import com.comsol.model.Model;
import com.comsol.model.ModelNode;
import com.comsol.model.util.ModelUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

/** Driven vacuum domains. Sample solved V and E independently of the imposed functions. */
public class DriveRun {
    private static final Properties p = new Properties();
    private static final double RTOL = 1e-8;
    private static String get(String key) { return p.getProperty(key); }
    private static double number(String key) { return Double.parseDouble(get(key)); }

    private static void gaps(Model m, int count) throws Exception {
        m.component().create("comp1", true);
        ModelNode c = m.component("comp1");
        c.geom().create("geom1", 3);
        var g = c.geom("geom1");
        g.lengthUnit("m");
        double width = number("width");
        double[] edges = numbers(get("edges"));
        double tol = width;
        for (int i=1; i<count; i++) tol = Math.min(tol,edges[i]-edges[i-1]);
        tol *= 1e-5;
        for (int i=1; i<count; i++) {
            var b = g.create("gap"+i,"Block");
            b.label("Gap from "+get("label.plate"+(i-1))+" to "+get("label.plate"+i));
            b.set("size", new double[]{width,width,edges[i]-edges[i-1]});
            b.set("pos", new double[]{0,0,edges[i-1]});
        }
        g.run();
        for (int i=0; i<count; i++) {
            String tag = "plate"+i;
            var face = c.selection().create(tag,"Box");
            face.label(get("label."+tag));
            face.geom("geom1",2);
            face.set("entitydim",2);
            face.set("condition","inside");
            face.set("zmin",edges[i]-tol);
            face.set("zmax",edges[i]+tol);
            if (face.entities(2).length != 1) throw new IllegalStateException(tag);
        }
    }

    // At an ideal transparent grid the potential is continuous but its gradient can jump.
    // Force the particle integrator to locate each crossing, including the return leg.
    private static void interfaces(ModelNode c, int count, boolean build) {
        if (!build) {
            var g = c.geom("geom1");
            double width = number("width");
            double[] edges = numbers(get("edges"));
            if (g.getNDomains()!=count-1 || !"m".equals(g.lengthUnit()))
                throw new IllegalStateException("Reference domain differs");
            for (int i=1; i<count; i++) {
                var block = g.feature("gap"+i);
                if (!Arrays.equals(block.getDoubleArray("pos"),new double[]{0,0,edges[i-1]})
                        || !Arrays.equals(block.getDoubleArray("size"),new double[]{width,width,edges[i]-edges[i-1]}))
                    throw new IllegalStateException("Reference gap differs: "+i);
            }
        }
        for (int i=1; i<count-1; i++)
            through(c,i,"plate"+i,get("label.plate"+i),build);
    }

    private static void through(ModelNode c, int i, String selection, String name, boolean build) {
        var pt = c.physics("cpt");
        String tag="through"+i, label="Pass through "+name;
        if (build) {
            var wall=pt.create(tag,"Wall",2);
            wall.label(label);
            wall.selection().named(selection);
            wall.set("StudyStep",particleStep());
            wall.set("WallCondition","Pass");
        }
        var wall=pt.feature(tag);
        if (!wall.isActive() || !label.equals(wall.label()) || !particleStep().equals(wall.getString("StudyStep"))
                || !"Pass".equals(wall.getString("WallCondition"))
                || !Arrays.equals(c.selection(selection).entities(2),wall.selection().entities()))
            throw new IllegalStateException("Transparent interface differs: "+selection);
    }

    private static double[] numbers(String s) {
        return Arrays.stream(s.split(",")).mapToDouble(Double::parseDouble).toArray();
    }

    private static void vacuum(ModelNode c, int n) {
        var g = c.geom("geom1");
        if (!get("definition").equals(g.comments()) || g.getNDomains()!=n || !"m".equals(g.lengthUnit()))
            throw new IllegalStateException("Prepared electrode geometry differs");
        var box = g.create("space","Block");
        box.label("Field domain");
        box.set("pos",numbers(get("origin")));
        box.set("size",numbers(get("size")));
        var diff = g.create("vacuum","Difference");
        diff.label("Vacuum around electrodes");
        diff.selection("input").set("space");
        String[] bodies = new String[n];
        for (int i=0; i<n; i++) bodies[i] = "body"+i;
        diff.selection("input2").set(bodies);
        g.feature("fin").set("action","union");
        g.run();
    }

    private static int[][] surfaces(ModelNode c, int n) {
        var g = c.geom("geom1");
        int grids = Integer.parseInt(p.getProperty("grids","0"));
        if (!get("definition").equals(g.comments()) || g.getNDomains()<1)
            throw new IllegalStateException("Vacuum geometry differs");
        if (!Arrays.equals(numbers(get("origin")),g.feature("space").getDoubleArray("pos"))
                || !Arrays.equals(numbers(get("size")),g.feature("space").getDoubleArray("size")))
            throw new IllegalStateException("Vacuum bounds differ");
        // Keep the terminal slots (solids, then outer) independent of all pass-through faces.
        int[][] faces = new int[n+1+grids][];
        var outer = new java.util.TreeSet<Integer>();
        for (int j=1; j<=g.getNBoundaries(); j++) outer.add(j);
        for (int i=0; i<n; i++) {
            faces[i] = c.selection("geom1_body"+i+"_bnd").entities(2);
            if (faces[i].length==0) throw new IllegalStateException("Missing body "+i);
            for (int j : faces[i]) if (!outer.remove(j))
                throw new IllegalStateException("Shared electrode face "+j);
        }
        int[][] sides = grids==0 ? null : g.getUpDown();
        int[] region = java.util.stream.IntStream.rangeClosed(0,g.getNDomains()).toArray();
        for (int i=0; i<grids; i++) {
            int[] ids = c.selection("geom1_grid"+i+"_bnd").entities(2);
            if (ids.length==0) throw new IllegalStateException("Missing grid "+i);
            for (int j : ids) {
                int a=region[sides[0][j-1]], b=region[sides[1][j-1]];
                if (!outer.remove(j) || a==0 || b==0)
                    throw new IllegalStateException("Grid must have vacuum on both sides: "+j);
                // A finite sheet can have the same vacuum domain on both sides.
                if (a!=b) for (int k=1; k<region.length; k++) if (region[k]==b) region[k]=a;
            }
            var measure = c.measure();
            measure.selection().geom(2).set(ids);
            double rendered = measure.getArea(), area = number("area.grid"+i);
            System.out.println("MSDESIGN_COMSOL_GRID_AREA_M2="+i+","+rendered);
            if (!(Math.abs(rendered-area)<=number("grid_render_rtol")*Math.max(area,rendered)))
                throw new IllegalStateException("Grid aperture differs in vacuum: "+i);
            faces[n+1+i] = ids;
        }
        for (int k=2; k<region.length; k++) if (region[k]!=region[1])
            throw new IllegalStateException("Expected one connected vacuum");
        faces[n] = outer.stream().mapToInt(Integer::intValue).toArray();
        if (faces[n].length!=6) throw new IllegalStateException("Unexpected outer faces "+outer);
        return faces;
    }

    private static int[] groupFaces(int[][] faces, String tag) {
        int n = Integer.parseInt(get("bodies"));
        return java.util.stream.IntStream.range(0,faces.length)
            .filter(i->i!=n && tag.equals(get(i<n ? "body"+i : "grid"+(i-n-1))))
            .flatMap(i->Arrays.stream(faces[i])).sorted().toArray();
    }

    private static void walls(ModelNode c, int[][] faces, boolean build) {
        var pt = c.physics("cpt");
        String[] records = get("collision_clock")==null ? new String[]{"mswall","msclock"}
                                                        : new String[]{"mswall","msclock","mslast"};
        if (build) {
            for (String name : records) {
                var aux = pt.create(name,"AuxiliaryField",-1);
                aux.label(name.equals("mswall") ? "Last wall number" :
                        name.equals("msclock") ? "Last wall time (s)" : "Last collision time (s)");
                aux.set("fieldVariableName",name);
                aux.set("R","0");
                aux.set("Integrate","WithRespectToTime");
                aux.set("StudyStep",particleStep());
            }
        }
        for (String name : records) {
            var aux = pt.feature(name);
            if (!aux.isActive() || !name.equals(aux.getString("fieldVariableName"))
                    || !"0".equals(aux.getString("R")) || !particleStep().equals(aux.getString("StudyStep")))
                throw new IllegalStateException("Wall recorder differs: "+name);
        }
        int n = Integer.parseInt(get("bodies"));
        for (int i=0;i<=n;i++) {
            String tag = "impact"+i, label = i==n ? "Outer boundary" : get("wall"+i);
            if (build) {
                var wall = pt.create(tag,"Wall",2);
                wall.selection().set(faces[i]);
                wall.label(label);
                wall.set("StudyStep",particleStep());
                wall.set("WallCondition","Freeze");
                wall.set("caux_mswall","1");
                wall.set("daux_mswall",Integer.toString(i+1));
                wall.set("caux_msclock","1");
                wall.set("daux_msclock","t/1[s]");
            }
            var wall = pt.feature(tag);
            if (!wall.isActive() || !particleStep().equals(wall.getString("StudyStep"))
                    || !label.equals(wall.label()) || !"Freeze".equals(wall.getString("WallCondition"))
                    || !Arrays.equals(faces[i],wall.selection().entities())
                    || !"1".equals(wall.getString("caux_mswall")) || !"1".equals(wall.getString("caux_msclock"))
                    || !Integer.toString(i+1).equals(wall.getString("daux_mswall"))
                    || !"t/1[s]".equals(wall.getString("daux_msclock")))
                throw new IllegalStateException("Wall differs: "+label);
        }
        for (int i=0; i<faces.length-n-1; i++)
            through(c,i+1,"geom1_grid"+i+"_bnd",get("label.grid"+i),build);
    }

    private static void bath(ModelNode c, boolean build) {
        var pt = c.physics("cpt");
        if (!build) {
            for (String tag : pt.feature().tags()) {
                var node = pt.feature(tag);
                if (node.isActive() && "Collisions".equals(node.getType())
                        && (get("density")==null || !tag.equals("coll1")))
                    throw new IllegalStateException("Unexpected collision feature: "+tag);
            }
        }
        if (get("density")==null) return;
        boolean custom = get("par.ms_collision_i") != null;
        String property = "RandomNumberArgs", mode = custom ? "UserDefined" : "GenerateUnique";
        if (build) pt.prop(property).set(property,mode);
        if (!mode.equals(pt.prop(property).getString(property)))
            throw new IllegalStateException("Random number mode differs");
        String[][] parent = {
            {"ParticlesToAffect","SingleSpecies"},{"AffectedParticleProperties","pp1"},
            {"CollisionDetection","AtTimeStepsTakenBySolver"},{"StudyStep",particleStep()},
            {"Nd",get("density")+"[1/m^3]"},{"mg",get("molar")+"[kg/mol]"},
            {"u_src","userdef"},{"T_src","userdef"},{"T",get("temperature")+"[K]"}
        };
        String[][] child = {
            {"Specify","CrossSection"},{"xsec",get("area")+"[m^2]"},{"StudyStep",particleStep()},
            {"NumberDensitySpecification","FromParent"},{"MolarMassSpecification","FromParent"}
        };
        String[] flow = get("flow").split(",");
        if (build) {
            var col = pt.create("coll1","Collisions",3);
            col.label(get("gas_name"));
            col.selection().all();
            for (var pair : parent) col.set(pair[0],pair[1]);
            col.set("u",flow);
            col.set("CountAllCollisions",true);
            if (get("collision_clock")!=null) {
                col.set("caux_mslast","1");
                col.set("daux_mslast","t/1[s]");
            }
            var el = col.create("ela1","Elastic");
            el.label(get("gas_model"));
            for (var pair : child) el.set(pair[0],pair[1]);
            el.set("CountCollisions",true);
            if (custom) col.set("i","ms_collision_i");
        }
        var col = pt.feature("coll1");
        var el = col.feature("ela1");
        if (get("collision_clock")!=null && (!"1".equals(col.getString("caux_mslast"))
                || !"t/1[s]".equals(col.getString("daux_mslast"))
                || !"FromParent".equals(el.getString("NewValueOfAuxiliaryDependentVariable_mslast"))))
            throw new IllegalStateException("Collision time recorder differs");
        if (custom && !"ms_collision_i".equals(col.getString("i")))
            throw new IllegalStateException("Collision random arguments differ");
        if (!col.isActive() || !el.isActive() || !"Collisions".equals(col.getType())
                || !get("gas_name").equals(col.label()) || !get("gas_model").equals(el.label())
                || !"Elastic".equals(el.getType()) || col.feature().tags().length!=1
                || !Arrays.equals(col.selection().entities(),pt.feature("ef1").selection().entities())
                || !Arrays.equals(flow,col.getStringArray("u"))
                || !col.getBoolean("CountAllCollisions") || !el.getBoolean("CountCollisions"))
            throw new IllegalStateException("Collision domain, flow or counting differs");
        for (var pair : parent) if (!pair[1].equals(col.getString(pair[0])))
            throw new IllegalStateException("Background gas differs: "+pair[0]);
        for (var pair : child) if (!pair[1].equals(el.getString(pair[0])))
            throw new IllegalStateException("Elastic model differs: "+pair[0]);
    }

    private static void releases(ModelNode c, boolean build) throws Exception {
        var pt = c.physics("cpt");
        if (build) {
            pt.prop("StoreParticleReleaseStatistics").set("StoreParticleReleaseStatistics",true);
            pt.prop("StoreParticleStatusData").set("StoreParticleStatusData",true);
            pt.prop("ReuseParticleDegreesOfFreedom").set("ReuseParticleDegreesOfFreedom","NoneParticle");
        }
        if (!pt.prop("StoreParticleReleaseStatistics").getBoolean("StoreParticleReleaseStatistics")
                || !pt.prop("StoreParticleStatusData").getBoolean("StoreParticleStatusData")
                || !"NoneParticle".equals(pt.prop("ReuseParticleDegreesOfFreedom").getString("ReuseParticleDegreesOfFreedom")))
            throw new IllegalStateException("Missing particle status or reused slots");
        String[] times = get("release_times").split(",");
        String[] groups = get("birth").split("[|]");
        if (times.length != groups.length) throw new IllegalStateException("Release times and tables differ");
        for (int i=0; i<times.length; i++) {
            String tag = "rel"+(i+1);
            if (build) {
                Path file = Path.of(tag+".txt");
                Files.writeString(file,groups[i].replace(";","\n").replace(",","\t")+"\n");
                var rel = pt.create(tag,"ReleaseFromDataFile",-1);
                rel.label("Release at "+times[i]+" s (model time)");
                rel.set("ReleasedParticleProperties","pp1");
                rel.set("TimeDistributionFunction","ListOfValues");
                rel.set("FileDiscard",false);
                rel.set("Filename",file.toString());
                rel.set("icolp","0");
                rel.set("VelocitySpecification","SpecifyVelocity");
                rel.set("InitialVelocity","FromFile");
                rel.set("icolv","3");
                rel.set("rt",times[i]);
                rel.set("StudyStep",particleStep());
                rel.importData();
            }
            var rel = pt.feature(tag);
            if (!rel.isActive() || !"pp1".equals(rel.getString("ReleasedParticleProperties"))
                    || !"ListOfValues".equals(rel.getString("TimeDistributionFunction"))
                    || rel.getBoolean("FileDiscard") || !"0".equals(rel.getString("icolp"))
                    || !"3".equals(rel.getString("icolv")) || !"FromFile".equals(rel.getString("InitialVelocity"))
                    || !"SpecifyVelocity".equals(rel.getString("VelocitySpecification"))
                    || Double.parseDouble(times[i]) != Double.parseDouble(rel.getString("rt"))
                    || !particleStep().equals(rel.getString("StudyStep")))
                throw new IllegalStateException("Particle release differs: "+tag);
        }
    }

    private static void magnetic(ModelNode c, boolean build) {
        var pt = c.physics("cpt");
        String[] b = {"ms_bx_T*1[T]", "ms_by_T*1[T]", "ms_bz_T*1[T]"};
        if (build && get("par.ms_bx_T") != null) {
            var force = pt.create("mf1","MagneticForce",3);
            force.selection().all();
            force.set("B",b);
            force.set("StudyStep",particleStep());
        }
        int count = 0;
        for (String tag : pt.feature().tags()) {
            var f = pt.feature(tag);
            if (!"MagneticForce".equals(f.getType()) || !f.isActive()) continue;
            count++;
            if (!particleStep().equals(f.getString("StudyStep")) || !Arrays.equals(f.getStringArray("B"),b)
                    || !Arrays.equals(f.selection().entities(),pt.feature("ef1").selection().entities()))
                throw new IllegalStateException("Magnetic force differs");
        }
        if (count != (get("par.ms_bx_T") == null ? 0 : 1))
            throw new IllegalStateException("Magnetic force count differs");
    }

    // An explicit velocity state keeps the Lorentz term out of the mass matrix.
    private static String formulation() {
        return get("par.ms_bx_T")==null ? "Newtonian" : "NewtonianFirstOrder";
    }

    private static String particleStep() { return get("particle_only")==null ? "std1/time" : "std2/time"; }
    private static String particleSolution() { return get("particle_only")==null ? "sol1" : "sol3"; }

    private static void integrator(Model m, boolean build) {
        var trace = m.sol(particleSolution()).feature(get("particle_only")==null ? "t2" : "t1");
        if (build) {
            trace.set("odesolvertype","explicit");
            trace.set("timemethodexp","rk");
            trace.set("rkmethod","dopri5");
            trace.set("tstepsdopri5","strict");
            trace.set("maxstepconstraintdopri5","const");
            trace.set("maxstepdopri5",get("step"));
            trace.set("rtol",RTOL);
        }
        if (!"explicit".equals(trace.getString("odesolvertype")) || trace.getDouble("rtol") != RTOL
                || !"dopri5".equals(trace.getString("rkmethod")) || !"rk".equals(trace.getString("timemethodexp"))
                || !"strict".equals(trace.getString("tstepsdopri5"))
                || !"const".equals(trace.getString("maxstepconstraintdopri5"))
                || number("step") != Double.parseDouble(trace.getString("maxstepdopri5")))
            throw new IllegalStateException("Particle solver differs");
    }

    private static String outputTimes(String step) {
        return "time".equals(step) ? p.getProperty("particle_times", get("times")) : get("times");
    }

    private static String driveName(String name) {
        // Parameter suffixes (e.g. _peak_v) belong to their input variable.
        while (name.startsWith("ms_u") && !p.containsKey("input."+name))
            name = name.substring(0,name.lastIndexOf('_'));
        return get("input."+name);
    }

    private static void build(Model m, int count, String input) throws Exception {
        int n = Integer.parseInt(p.getProperty("bodies","0"));
        if (n==0) gaps(m,count);
        ModelNode c = m.component("comp1");
        if (n>0) vacuum(c,n);
        int[][] faces = n>0 ? surfaces(c,n) : null;
        c.variable().create("drive");
        c.variable("drive").label("Drive channels");
        // Properties enumeration loses the installed order emitted by the adapters.
        for (String row : input.split("\\R")) {
            String key = row.substring(0,row.indexOf('='));
            String name = key.substring(key.indexOf('.')+1);
            String path = java.util.Objects.toString(driveName(name),"");
            if (key.startsWith("par.")) m.param().set(name,get(key),path);
            if (key.startsWith("var.")) c.variable("drive").set(name,get(key),path);
            if (key.startsWith("table.")) {
                var f = m.func().create(name,"Interpolation");
                f.label("Waveform "+path+" ("+name+")");
                f.set("source","table");
                f.set("funcname",name);
                f.set("table",Arrays.stream(get(key).split(";")).map(s -> s.split(",")).toArray(String[][]::new));
                f.set("interp","linear");
                f.set("extrap","const");
            }
        }
        c.physics().create("es","Electrostatics","geom1");
        for (int i=0; i<count; i++) {
            String tag = (n>0 ? "group" : "plate")+i;
            if (n>0) {
                var face = c.selection().create(tag,"Explicit");
                face.label(get("label."+tag));
                face.geom("geom1",2);
                face.set(groupFaces(faces,tag));
            }
            var bc = c.physics("es").create(tag,"ElectricPotential",2);
            bc.label(get("label."+tag));
            bc.selection().named(tag);
            bc.set("V0",get(tag));
        }
        c.mesh().create("mesh1");
        var mesh = c.mesh("mesh1");
        if (get("mesh_expr")==null) mesh.autoMeshSize(Integer.parseInt(p.getProperty("mesh","8")));
        else {
            mesh.automatic(false);
            // Converting an automatic sequence materializes its own FreeTet. It would
            // consume every domain before the size expression gets a chance to act.
            for (String tag: mesh.feature().tags())
                if ("FreeTet".equals(mesh.feature(tag).getType())) mesh.feature().remove(tag);
            // The global minimum cuts off a finer Size Expression on long instruments.
            var global = mesh.feature("size");
            double floor = global.getDouble("hmin");
            System.out.println("MSDESIGN_COMSOL_DEFAULT_HMIN_M="+floor);
            if (floor>number("mesh_min_cap")) {
                global.set("custom","on");
                global.set("hmin",get("mesh_min_cap"));
            }
            mesh.create("target","SizeExpression");
            var size = mesh.feature("target");
            size.label("Joint volume resolution (m)");
            size.set("evaltype","grid");
            size.set("gridtype","cellsize");
            size.set("cellsize",get("mesh_cell"));
            size.set("sizeexpr",get("mesh_expr"));
            mesh.create("volume","FreeTet");
            checkMesh(c);
        }
        c.mesh("mesh1").run();
        if (get("operation").equals("static-solve")) {
            m.study().create("std1");
            m.study("std1").setGenPlots(false);
            m.study("std1").create("field","Stationary");
            m.study("std1").feature("field").label("Static electrode response");
            return;
        }
        c.physics().create("cpt","ChargedParticleTracing","geom1");
        var pt = c.physics("cpt");
        pt.prop("Formulation").set("Formulation",formulation());
        pt.prop("RelativisticCorrection").set("RelativisticCorrection",false);
        pt.feature("pp1").set("ParticleSpecies","UserDefined");
        pt.feature("pp1").set("mp",get("mass")+"[kg]");
        pt.feature("pp1").set("Z",get("charge"));
        var force = pt.create("ef1","ElectricForce",3);
        force.selection().all();
        if (get("half_turn")!=null) force.label("Electric Force (PPR then 180 degrees about the box centerline, parallel to z)");
        else if (get("recover")!=null) force.label("Electric Force (PPR)");
        force.set("E",electricField(true));
        m.study().create("std1");
        var study = m.study("std1");
        study.setGenPlots(false);
        study.create("field","Transient");
        study.feature("field").label("Electrode fields");
        study.create("time","Transient");
        study.feature("time").label("Trace in stored fields");
        for (String step : new String[]{"field","time"}) {
            var feature = study.feature(step);
            feature.setSolveFor("/physics/es",step.equals("field"));
            feature.setSolveFor("/physics/cpt",step.equals("time"));
            feature.set("tlist",outputTimes(step));
            feature.set("rtolactive",true);
            feature.set("rtol",RTOL);
        }
        force.set("StudyStep",particleStep());
        pt.feature("pp1").set("StudyStep",particleStep());
        magnetic(c,true);
        releases(c,true);
        if (n>0) walls(c,faces,true);
        else interfaces(c,count,true);
        bath(c,true);
        study.createAutoSequences("sol");
        var time = m.sol("sol1").feature("t1");
        time.set("odesolvertype","implicit");
        time.set("timemethod","bdf");
        time.set("tstepsbdf","manual");
        time.set("timestepbdf",get("times"));
        time.set("consistent","bweuler");
        // A finite initialization interval otherwise shifts manual field steps past switches.
        time.set("bwinitstepfrac",1e-14);
        time.set("tout","tsteps");
        time.set("bdforder","1");
        time.set("storeudot",false);
        time.set("rtol",RTOL);
        time.create("msfc","FullyCoupled");
        time.feature("msfc").set("linsolver","dDef");
        // A periodic electric potential may vanish at a scaling update.
        // Keep its tolerance scale fixed across RF zero crossings.
        time.set("ewtrescale",false);
        integrator(m,true);
        m.result().dataset().create("fdata","Solution");
        m.result().dataset("fdata").label("Electrode fields");
        m.result().dataset("fdata").set("solution","sol2");
        m.result().dataset().create("pdata","Particle");
        m.result().dataset("pdata").label("Particle motion");
        m.result().dataset("pdata").set("solution","sol1");
    }

    private static void solve(Model m, boolean savedMesh) throws Exception {
        boolean trace = "on".equals(get("particle_only"));
        if (trace) {
            var c = m.component("comp1");
            var pt = c.physics("cpt");
            if (get("density")!=null || m.sol("sol2").isEmpty() || m.study().tags().length!=1)
                throw new IllegalStateException("Require an original uncoupled field");
            // Reusing the old particle solver also reuses a mesh with the old particle DOFs.
            m.study().create("std2");
            var study = m.study("std2");
            study.label("Trace only in stored electrode fields");
            study.setGenPlots(false);
            study.create("time","Transient");
            var step = study.feature("time");
            step.setSolveFor("/physics/es",false);
            step.setSolveFor("/physics/cpt",true);
            step.set("tlist",outputTimes("time"));
            step.set("rtolactive",true);
            step.set("rtol",RTOL);
            for (int i=1; i<=get("release_times").split(",").length; i++) pt.feature().remove("rel"+i);
            for (String tag : pt.feature().tags()) {
                var feature = pt.feature(tag);
                if (feature.hasProperty("StudyStep") && "std1/time".equals(feature.getString("StudyStep")))
                    feature.set("StudyStep",particleStep());
            }
            releases(c,true);
            study.createAutoSequences("sol");
            integrator(m,true);
            m.result().dataset("pdata").set("solution",particleSolution());
        }
        var mesh = m.component("comp1").mesh("mesh1");
        double[][] vertices = savedMesh ? mesh.getVertex() : null;
        int[][] cells = savedMesh ? mesh.getElem("tet") : null;
        if (savedMesh) {
            if (!trace && !mesh.isLocked()) {
                meshSettings(m.component("comp1"));
                mesh.lockMesh();
            }
            if ((!trace && !mesh.isLocked()) || !Arrays.deepEquals(vertices,mesh.getVertex())
                    || !Arrays.deepEquals(cells,mesh.getElem("tet")))
                throw new IllegalStateException("Locking changed the source mesh");
            if (!trace) {
                var direct = m.sol("sol1").feature("t1").feature("dDef");
                System.out.println("MSDESIGN_COMSOL_PREVIOUS_DIRECT="+direct.getString("linsolver"));
                direct.set("linsolver",get("mesh_solver"));
                m.sol("sol1").clearSolutionData();
                m.sol("sol2").clearSolutionData();
            }
        }
        System.out.println("MSDESIGN_COMSOL_SOLVE_START");
        System.out.flush();
        // Automatic electrostatic plots follow the final particle step, not the stored field.
        m.sol(particleSolution()).runAll(false);
        if (savedMesh) {
            if (!Arrays.deepEquals(vertices,mesh.getVertex()) || !Arrays.deepEquals(cells,mesh.getElem("tet")))
                throw new IllegalStateException("Solver comparison changed the mesh");
        } else plots(m,true);
        m.save("drive.mph");
        System.out.println("MSDESIGN_COMSOL_SAVED=drive.mph");
        System.out.flush();
    }

    private static void plots(Model m, boolean create) {
        plot(m,create,"potential","Electric potential","fdata","Multislice","V");
        plot(m,create,"field","Electric field norm (raw)","fdata","Multislice","es.normE");
        if (get("half_turn")!=null) {
            plot(m,create,"sourceZ","Axial field before rotation (PPR)","fdata","Multislice",recovered("es.Ez"));
        }
        if (useRecovery()) {
            plot(m,create,"forceZ","Axial field used for force","fdata","Multislice",electricField(false)[2]);
        }
        if (!get("operation").startsWith("static-")) plot(m,create,"tracks","Particle trajectories","pdata","ParticleTrajectories",null);
    }

    private static void plot(Model m, boolean create, String tag, String label, String dataset,
                             String type, String expr) {
        if (create) {
            m.result().create(tag,"PlotGroup3D");
            var group = m.result(tag);
            group.label(label);
            group.set("data",dataset);
            group.create("view",type);
            if (expr!=null) group.feature("view").set("expr",expr);
            return;
        }
        var group = m.result(tag);
        var view = group.feature("view");
        if (!dataset.equals(group.getString("data")) || !"parent".equals(view.getString("data"))
                || !type.equals(view.getType()) || (expr!=null && !expr.equals(view.getString("expr"))))
            throw new IllegalStateException("Plot does not use the measured data: "+tag);
    }

    private static String samplePoint(String axis, int i, boolean opposite) {
        double center = numbers(get("origin"))[i]+numbers(get("size"))[i]/2;
        String c = "("+center+"[m])";
        // Round the displacement once so the two queries coincide exactly on the axis.
        String offset = center == 0 ? axis : "("+axis+"-"+c+")";
        String delta = "round("+offset+"/1e-15[m])*1e-15[m]";
        if (center == 0) return opposite ? "-"+delta : delta;
        return c + (opposite ? "-" : "+") + delta;
    }

    // The raw derivative has two or more traces on a shared element face.
    // Recover it in the source solution, before either spatial lookup.
    private static String recovered(String component) {
        return "ppr("+component+")";
    }

    private static boolean useRecovery() {
        if (get("recover")!=null && !"ppr".equals(get("recover"))) throw new IllegalArgumentException("Invalid field recovery");
        return get("half_turn")!=null || get("recover")!=null;
    }

    private static String[] electricField(boolean particle) {
        String[] field = {"es.Ex","es.Ey","es.Ez"};
        for (int i=0; i<3; i++) {
            String v = useRecovery() ? recovered(field[i]) : field[i];
            if (get("half_turn")!=null) {
                if (!"z".equals(get("half_turn"))) throw new IllegalArgumentException("Invalid half turn");
                v = "(comp1.at3("+samplePoint("x",0,false)+","+samplePoint("y",1,false)+",z,"+v+")"
                    +(i==2 ? "+" : "-")
                    +"comp1.at3("+samplePoint("x",0,true)+","+samplePoint("y",1,true)+",z,"+v+"))/2";
            }
            field[i] = particle ? "withsol('sol2',"+v+",setval(t,t))" : v;
        }
        return field;
    }

    private static void checkMesh(ModelNode c) {
        var mesh = c.mesh("mesh1");
        var s = mesh.feature("target");
        double floor = mesh.feature("size").getDouble("hmin");
        System.out.println("MSDESIGN_COMSOL_HMIN_M="+floor);
        if (get("mesh_min_cap")!=null && !(floor>=0 && floor<=number("mesh_min_cap")))
            throw new IllegalStateException("Global minimum clips requested mesh resolution");
        if (!Arrays.equals(mesh.feature().tags(),new String[]{"size","target","volume"})
                || mesh.isAutomatic() || !s.isActive() || !mesh.feature("volume").isActive()
                || !"grid".equals(s.getString("evaltype")) || !"cellsize".equals(s.getString("gridtype"))
                || number("mesh_cell")!=Double.parseDouble(s.getString("cellsize"))
                || !get("mesh_expr").equals(s.getString("sizeexpr")))
            throw new IllegalStateException("Spatial resolution differs");
    }

    private static void meshSettings(ModelNode c) {
        var mesh = c.mesh("mesh1");
        if (get("mesh_expr")==null) {
            if (mesh.autoMeshSize()!=Double.parseDouble(p.getProperty("mesh","8")))
                throw new IllegalStateException("Mesh level differs");
        } else checkMesh(c);
    }

    // Measure actual tetrahedra, grouping by centroid. Do not equate Size with a hard error bound.
    private static String meshEvidence(ModelNode c) {
        var mesh = c.mesh("mesh1");
        if (mesh.isLocked() != (get("mesh_solver")!=null))
            throw new IllegalStateException("Unexpected mesh lock state");
        if (!mesh.isLocked()) meshSettings(c);
        if (get("mesh_expr")==null) return "[]";
        double[][] boxes=Arrays.stream(get("mesh_regions").split(";")).filter(x->!x.isEmpty())
                .map(DriveRun::numbers).toArray(double[][]::new);
        int[] counts = new int[1+boxes.length];
        double[] maxima = new double[counts.length];
        double[][] v=mesh.getVertex();
        int total=mesh.getNumElem("tet");
        for (int first=0; first<total; first+=16384) {
            int[][] tet=mesh.getElem("tet",first,Math.min(16384,total-first));
            for (int i=0;i<tet[0].length;i++) {
                double edge=0;
                double[] center=new double[3];
                for (int j=0;j<4;j++) {
                    for (int a=0;a<3;a++) center[a]+=v[a][tet[j][i]]*.25;
                    for (int k=0;k<j;k++) {
                        double d2=0;
                        for (int a=0;a<3;a++) {
                            double d=v[a][tet[j][i]]-v[a][tet[k][i]];
                            d2+=d*d;
                        }
                        edge=Math.max(edge,d2);
                    }
                }
                for (int b=0;b<counts.length;b++) {
                    boolean inside=true;
                    if (b>0) for (int a=0;a<3;a++)
                        inside &= center[a]>=boxes[b-1][a] && center[a]<=boxes[b-1][a+3];
                    if (inside) { counts[b]++; maxima[b]=Math.max(maxima[b],edge); }
                }
            }
        }
        String[] result=new String[counts.length];
        for (int i=0;i<counts.length;i++) result[i]="["+counts[i]+","+Math.sqrt(maxima[i])+"]";
        return Arrays.toString(result);
    }

    private static String sampleFields(Model m, int n, int count) {
        String[] probes = n>0 ? get("probes").split(";") : null;
        double[] edges = n>0 ? null : numbers(get("edges"));
        double[][] points = new double[3][n>0 ? probes.length : 2*count-1];
        for (int i=0; i<points[0].length; i++) {
            double[] v = n>0 ? numbers(probes[i]) : new double[]{number("width")/2,number("width")/2,(edges[i/2]+edges[(i+1)/2])/2};
            for (int k=0;k<3;k++) points[k][i]=v[k];
        }
        var interp = m.result().numerical().create("fields","Interp");
        interp.set("data","fdata");
        if ("field-read".equals(get("operation"))) interp.set("ext",0.);
        interp.set("coord",points);
        String[] probesExpr = {"V/1[V]","es.Ex/1[V/m]","es.Ey/1[V/m]","es.Ez/1[V/m]"};
        if (useRecovery()) {
            probesExpr = Arrays.copyOf(probesExpr,get("half_turn")==null ? 7 : 10);
            String[] components = electricField(false);
            for (int i=0; i<3; i++) {
                probesExpr[i+4] = recovered("es.E"+"xyz".charAt(i))+"/1[V/m]";
                if (probesExpr.length==10) probesExpr[i+7] = "("+components[i]+")/1[V/m]";
            }
        }
        interp.set("expr",probesExpr);
        return Arrays.deepToString(interp.getData());
    }

    private static void read(Model m, int count) throws Exception {
        ModelNode c = m.component("comp1");
        for (String key : p.stringPropertyNames()) {
            String name = key.substring(key.indexOf('.')+1);
            String path = driveName(name);
            if (key.startsWith("par.") && (Double.parseDouble(m.param().get(name)) != number(key)
                    || (path!=null && !path.equals(m.param().descr(name))))
                || key.startsWith("var.") && (!get(key).equals(c.variable("drive").get(name))
                    || (path!=null && !path.equals(c.variable("drive").descr(name)))))
                throw new IllegalStateException("Drive setting differs: "+name);
            if (key.startsWith("table.")) {
                var f = m.func(name);
                String[][] values = f.getStringMatrix("table");
                String[] rows = get(key).split(";");
                if (!"linear".equals(f.getString("interp")) || !"const".equals(f.getString("extrap"))
                        || values.length != rows.length) throw new IllegalStateException(name);
                for (int i=0; i<rows.length; i++) {
                    String[] pair = rows[i].split(",");
                    for (int j=0; j<2; j++) if (Double.parseDouble(pair[j]) != Double.parseDouble(values[i][j]))
                        throw new IllegalStateException("Sample differs: "+name+" "+i);
                }
            }
        }
        int n = Integer.parseInt(p.getProperty("bodies","0"));
        int[][] faces = n>0 ? surfaces(c,n) : null;
        String meshData=meshEvidence(c);
        for (int i=0; i<count; i++) {
            String tag = (n>0 ? "group" : "plate")+i;
            var bc = c.physics("es").feature(tag);
            if (!bc.isActive() || !get("label."+tag).equals(bc.label()) || !get(tag).equals(bc.getString("V0"))
                    || (n>0 ? !Arrays.equals(groupFaces(faces,tag),bc.selection().entities()) : bc.selection().entities().length!=1)
                    || !Arrays.equals(bc.selection().entities(),c.selection(tag).entities(2)))
                throw new IllegalStateException("Electrode differs: "+tag);
        }
        if (get("operation").startsWith("static-")) {
            if (!"sol1".equals(m.result().dataset("fdata").getString("solution"))
                    || !Arrays.equals(c.physics().tags(),new String[]{"es"}))
                throw new IllegalStateException("Expected one stationary electrostatic solution");
            plots(m,false);
            Files.writeString(Path.of("static.json"),"{\"field\":"+sampleFields(m,n,count)
                +",\"faces\":"+Arrays.deepToString(faces)+",\"mesh_edges_m\":"+meshData+"}");
            return;
        }
        var dataset = m.result().dataset("fdata");
        if (!"Solution".equals(dataset.getType()) || !"sol2".equals(dataset.getString("solution"))
                || m.sol("sol2").isEmpty())
            throw new IllegalStateException("Missing stored field solution");
        if (m.sol("sol2").getSolutioninfo().getOuterSolnum().length>1)
            throw new IllegalStateException("Select one physical operating point before field extraction");
        if ("field-read".equals(get("operation"))) {
            Files.writeString(Path.of("drive.json"),"{\"field_time_s\":"+Arrays.toString(m.sol("sol2").getPVals())
                +",\"field\":"+sampleFields(m,n,count)+",\"faces\":"+Arrays.deepToString(faces)
                +",\"mesh_edges_m\":"+meshData+"}");
            return;
        }
        if (n>0) walls(c,faces,false);
        else interfaces(c,count,false);
        var pt = c.physics("cpt");
        magnetic(c,false);
        releases(c,false);
        bath(c,false);
        if (!formulation().equals(pt.prop("Formulation").getString("Formulation"))
                || pt.prop("RelativisticCorrection").getBoolean("RelativisticCorrection")
                || !particleStep().equals(pt.feature("pp1").getString("StudyStep"))
                || !pt.feature("pp1").isActive() || !"UserDefined".equals(pt.feature("pp1").getString("ParticleSpecies"))
                || !Arrays.equals(pt.feature("ef1").selection().entities(),
                c.physics("es").selection().entities()) || !pt.feature("ef1").isActive())
            throw new IllegalStateException("Particle species or force differs");
        for (String step : new String[]{"field","time"}) {
            var feature = m.study(step.equals("time") && get("particle_only")!=null ? "std2" : "std1").feature(step);
            if (feature.solveFor("/physics/es") != step.equals("field")
                    || feature.solveFor("/physics/cpt") != step.equals("time")
                    || !feature.getBoolean("rtolactive") || feature.getDouble("rtol") != RTOL
                    || !outputTimes(step).equals(feature.getString("tlist")))
                throw new IllegalStateException("Study physics, output times or tolerance differ: "+step);
        }
        plots(m,false);
        var field = m.sol("sol1").feature("t1");
        if (get("mesh_solver")!=null && (!"dDef".equals(field.feature("msfc").getString("linsolver"))
                || !get("mesh_solver").equals(field.feature("dDef").getString("linsolver"))))
            throw new IllegalStateException("Direct field solver differs");
        if (field.getDouble("rtol") != RTOL || !"implicit".equals(field.getString("odesolvertype")) || !"bdf".equals(field.getString("timemethod"))
                || !"manual".equals(field.getString("tstepsbdf"))
                || !get("times").equals(field.getString("timestepbdf"))
                || !"1".equals(field.getString("bdforder")) || !"tsteps".equals(field.getString("tout"))
                || field.getBoolean("ewtrescale") != "on".equals(p.getProperty("field_rescale","on"))
                || field.getBoolean("storeudot") || field.getDouble("bwinitstepfrac") != 1e-14)
            throw new IllegalStateException("Field integration or storage differs");
        integrator(m,false);
        if (!particleStep().equals(pt.feature("ef1").getString("StudyStep"))
                || !(get("mass")+"[kg]").equals(pt.feature("pp1").getString("mp"))
                || !get("charge").equals(pt.feature("pp1").getString("Z"))
                || !Arrays.equals(electricField(true),pt.feature("ef1").getStringArray("E"))
                || !"Particle".equals(m.result().dataset("pdata").getType())
                || !particleSolution().equals(m.result().dataset("pdata").getString("solution")))
            throw new IllegalStateException("Particle force, solver or dataset differs");
        var fieldData = sampleFields(m,n,count);
        var ev = m.result().numerical().create("track","Particle");
        ev.set("data","pdata");
        String[] expr = {"cpt.pidx","qx/1[m]","qy/1[m]","qz/1[m]","cpt.vx/1[m/s]","cpt.vy/1[m/s]","cpt.vz/1[m/s]",
                         "cpt.fs","cpt.st/1[s]","cpt.mp/1[kg]","cpt.Z","mswall","msclock","cpt.rti/1[s]"};
        if (get("density")!=null) {
            expr = Arrays.copyOf(expr,get("collision_clock")==null ? 15 : 16);
            expr[14] = "cpt.coll1.Nc";
            if (expr.length==16) expr[15] = "mslast";
        }
        if (n==0) expr = new String[]{expr[0],expr[1],expr[2],expr[3],expr[4],expr[5],expr[6],
                                       expr[7],expr[9],expr[10],expr[13]};
        double[][][] tracks = new double[expr.length][][];
        for (int i=0; i<expr.length; i++) {
            ev.set("expr",expr[i]);
            tracks[i] = ev.getReal();
        }
        ev.set("expr","cpt.releaseindex");
        double[][] index = ev.getReal();
        int slot=0, release=0;
        for (String group : get("birth").split("[|]")) {
            release++;
            for (String row : group.split(";")) {
                if (slot >= index.length) throw new IllegalStateException("Missing particle slots");
                double[] at = index[slot++];
                if (at[at.length-1] != release) throw new IllegalStateException("Release node differs: "+slot);
            }
        }
        if (index.length != slot) throw new IllegalStateException("Unexpected particle slots");
        String result=Arrays.deepToString(tracks).replace("NaN","null"); // Undefined before release.
        Files.writeString(Path.of("drive.json"),"{\"time_s\":"+Arrays.toString(m.sol(particleSolution()).getPVals())
            +",\"field_time_s\":"+Arrays.toString(m.sol("sol2").getPVals())
            +",\"field\":"+fieldData+",\"faces\":"+Arrays.deepToString(faces)
            +",\"mesh_edges_m\":"+meshData+",\"track\":"+result+"}");
    }

    public static void main(String[] args) throws Exception {
        String input = Files.readString(Path.of("input.properties"));
        p.load(new java.io.StringReader(input));
        int count = Integer.parseInt(get("count"));
        Model m;
        if ("drive-solve".equals(get("operation"))) {
            m = ModelUtil.create("Drive");
            build(m,count,input);
        } else {
            long start = System.nanoTime();
            m = ModelUtil.loadCopy("Drive",p.getProperty("input_path", "input.mph"));
            System.out.println("MSDESIGN_COMSOL_LOAD_NS="+(System.nanoTime()-start));
            if (get("operation").endsWith("-solve") && get("mesh_solver")==null && get("particle_only")==null)
                build(m,count,input);
        }
        if ("static-solve".equals(get("operation"))) {
            System.out.println("MSDESIGN_COMSOL_SOLVE_START");
            System.out.flush();
            m.study("std1").run();
            m.result().dataset().create("fdata","Solution");
            m.result().dataset("fdata").set("solution","sol1");
            plots(m,true);
            m.save("static.mph");
            System.out.println("MSDESIGN_COMSOL_SAVED=static.mph");
        } else if (get("operation").endsWith("-solve")) solve(m,get("mesh_solver")!=null || get("particle_only")!=null);
        read(m,count);
        // This one-shot process owns the model. Explicit removal can crash 6.4 during cleanup.
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }
}
