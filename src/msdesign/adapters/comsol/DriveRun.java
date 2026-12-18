import com.comsol.model.Model;
import com.comsol.model.ModelNode;
import com.comsol.model.util.ModelUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

/** Transient vacuum gaps. Sample solved V and E independently of the imposed functions. */
public class DriveRun {
    private static final Properties p = new Properties();
    private static String get(String key) { return p.getProperty(key); }
    private static double number(String key) { return Double.parseDouble(get(key)); }

    private static void build(Model m, int count) throws Exception {
        m.component().create("comp1", true);
        ModelNode c = m.component("comp1");
        c.geom().create("geom1", 3);
        var g = c.geom("geom1");
        g.lengthUnit("m");
        double width = number("width"), gap = number("gap");
        for (int i=1; i<count; i++) {
            var b = g.create("gap"+i,"Block");
            b.set("size", new double[]{width,width,gap});
            b.set("pos", new double[]{0,0,(i-1)*gap});
        }
        g.run();
        c.variable().create("drive");
        for (String key : p.stringPropertyNames()) {
            String name = key.substring(key.indexOf('.')+1);
            if (key.startsWith("par.")) m.param().set(name,get(key));
            if (key.startsWith("var.")) c.variable("drive").set(name,get(key));
            if (key.startsWith("table.")) {
                var f = m.func().create(name,"Interpolation");
                f.set("source","table");
                f.set("funcname",name);
                f.set("table",Arrays.stream(get(key).split(";")).map(s -> s.split(",")).toArray(String[][]::new));
                f.set("interp","linear");
                f.set("extrap","const");
            }
        }
        c.physics().create("es","Electrostatics","geom1");
        for (int i=0; i<count; i++) {
            String tag = "plate"+i;
            var face = c.selection().create(tag,"Box");
            face.geom("geom1",2);
            face.set("entitydim",2);
            face.set("condition","inside");
            face.set("zmin",(i-1e-5)*gap);
            face.set("zmax",(i+1e-5)*gap);
            if (face.entities(2).length != 1) throw new IllegalStateException(tag);
            var bc = c.physics("es").create(tag,"ElectricPotential",2);
            bc.label(get("label."+tag));
            bc.selection().named(tag);
            bc.set("V0",get(tag));
        }
        c.mesh().create("mesh1");
        c.mesh("mesh1").autoMeshSize(8);
        c.mesh("mesh1").run();
        c.physics().create("cpt","ChargedParticleTracing","geom1");
        var pt = c.physics("cpt");
        pt.feature("pp1").set("mp",get("mass")+"[kg]");
        pt.feature("pp1").set("Z",get("charge"));
        var force = pt.create("ef1","ElectricForce",3);
        force.selection().all();
        force.set("E",forceField());
        Path file = Path.of("births.txt");
        Files.writeString(file,get("birth").replace(",","\t")+"\n");
        var rel = pt.create("rel1","ReleaseFromDataFile",-1);
        rel.set("Filename",file.toString());
        rel.set("icolp","0");
        rel.set("VelocitySpecification","SpecifyVelocity");
        rel.set("InitialVelocity","FromFile");
        rel.set("icolv","3");
        rel.set("rt","0");
        rel.importData();
        m.study().create("std1");
        var study = m.study("std1");
        study.create("field","Transient");
        study.feature("field").label("Electrode fields");
        study.feature("field").activate("cpt",false);
        study.feature("field").set("tlist",get("times"));
        study.create("time","Transient");
        study.feature("time").label("Trace in stored fields");
        study.feature("time").activate("es",false);
        study.feature("time").set("tlist",get("times"));
        pt.feature("pp1").set("StudyStep","std1/time");
        rel.set("StudyStep","std1/time");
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
        time.set("rtol",1e-8);
        time.create("msfc","FullyCoupled");
        time.feature("msfc").set("linsolver","dDef");
        var trace = m.sol("sol1").feature("t2");
        trace.set("odesolvertype","explicit");
        trace.set("timemethodexp","rk");
        trace.set("rkmethod","dopri5");
        trace.set("tstepsdopri5","strict");
        trace.set("maxstepconstraintdopri5","const");
        trace.set("maxstepdopri5",get("step"));
        trace.set("rtol",1e-8);
        m.result().dataset().create("fdata","Solution");
        m.result().dataset("fdata").label("Electrostatic solution used by Electric Force");
        m.result().dataset("fdata").set("solution","sol2");
        m.result().dataset().create("pdata","Particle");
        m.result().dataset("pdata").set("solution","sol1");
        System.out.println("MSDESIGN_COMSOL_SOLVE_START");
        System.out.flush();
        m.sol("sol1").runAll(true);
        m.save("drive.mph");
    }

    private static String[] forceField() {
        String[] field = {"es.Ex","es.Ey","es.Ez"};
        for (int i=0; i<3; i++) field[i] = "withsol('sol2',"+field[i]+",setval(t,t))";
        return field;
    }

    private static void read(Model m, int count) throws Exception {
        ModelNode c = m.component("comp1");
        for (String key : p.stringPropertyNames()) {
            String name = key.substring(key.indexOf('.')+1);
            if (key.startsWith("par.") && Double.parseDouble(m.param().get(name)) != number(key)
                || key.startsWith("var.") && !get(key).equals(c.variable("drive").get(name)))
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
        for (int i=0; i<count; i++) {
            String tag = "plate"+i;
            var bc = c.physics("es").feature(tag);
            if (!bc.isActive() || !get("label."+tag).equals(bc.label()) || !get(tag).equals(bc.getString("V0"))
                    || bc.selection().entities().length != 1
                    || !Arrays.equals(bc.selection().entities(),c.selection(tag).entities(2)))
                throw new IllegalStateException("Electrode differs: "+tag);
        }
        var pt = c.physics("cpt");
        var rel = pt.feature("rel1");
        if (!rel.isActive() || !pt.feature("ef1").isActive() || !"0".equals(rel.getString("icolp"))
                || !"3".equals(rel.getString("icolv")) || !"FromFile".equals(rel.getString("InitialVelocity"))
                || !"0".equals(rel.getString("rt")) || !"std1/time".equals(rel.getString("StudyStep")))
            throw new IllegalStateException("Particle release or force is not configured as requested");
        var field = m.sol("sol1").feature("t1");
        if (!"implicit".equals(field.getString("odesolvertype")) || !"bdf".equals(field.getString("timemethod"))
                || !"manual".equals(field.getString("tstepsbdf"))
                || !"1".equals(field.getString("bdforder")) || !"tsteps".equals(field.getString("tout"))
                || field.getBoolean("storeudot") || field.getDouble("bwinitstepfrac") != 1e-14)
            throw new IllegalStateException("Field integration or storage differs");
        var trace = m.sol("sol1").feature("t2");
        if (!(get("mass")+"[kg]").equals(pt.feature("pp1").getString("mp"))
                || !get("charge").equals(pt.feature("pp1").getString("Z"))
                || !Arrays.equals(forceField(),pt.feature("ef1").getStringArray("E"))
                || !"sol2".equals(m.result().dataset("fdata").getString("solution"))
                || !"sol1".equals(m.result().dataset("pdata").getString("solution"))
                || !"explicit".equals(trace.getString("odesolvertype")) || !"rk".equals(trace.getString("timemethodexp"))
                || !"dopri5".equals(trace.getString("rkmethod"))
                || !"strict".equals(trace.getString("tstepsdopri5"))
                || !"const".equals(trace.getString("maxstepconstraintdopri5"))
                || number("step") != Double.parseDouble(trace.getString("maxstepdopri5")))
            throw new IllegalStateException("Particle force, solver or dataset differs");
        double[][] points = new double[3][2*count-1];
        for (int i=0; i<points[0].length; i++) {
            points[0][i] = points[1][i] = number("width")/2;
            points[2][i] = i*number("gap")/2;
        }
        var interp = m.result().numerical().create("fields","Interp");
        interp.set("data","fdata");
        interp.set("coord",points);
        interp.set("expr",new String[]{"V/1[V]","es.Ex/1[V/m]","es.Ey/1[V/m]","es.Ez/1[V/m]"});
        var ev = m.result().numerical().create("track","Particle");
        ev.set("data","pdata");
        String[] expr = {"qx/1[m]","qy/1[m]","qz/1[m]","cpt.vx/1[m/s]","cpt.vy/1[m/s]","cpt.vz/1[m/s]"};
        double[][] track = new double[expr.length][];
        for (int i=0; i<expr.length; i++) {
            ev.set("expr",expr[i]);
            double[][] rows = ev.getReal();
            if (rows.length != 1) throw new IllegalStateException("Expected one reference ion");
            track[i] = rows[0];
        }
        Files.writeString(Path.of("drive.json"),"{\"time_s\":"+Arrays.toString(m.sol("sol1").getPVals())
            +",\"field_time_s\":"+Arrays.toString(m.sol("sol2").getPVals())
            +",\"field\":"+Arrays.deepToString(interp.getData())+",\"track\":"+Arrays.deepToString(track)+"}");
    }

    public static void main(String[] args) throws Exception {
        try (var r = Files.newBufferedReader(Path.of("input.properties"))) { p.load(r); }
        int count = Integer.parseInt(get("count"));
        Model m;
        if ("drive-solve".equals(get("operation"))) {
            m = ModelUtil.create("Drive");
            build(m,count);
        } else {
            long start = System.nanoTime();
            m = ModelUtil.loadCopy("Drive",Path.of("input.mph").toString());
            System.out.println("MSDESIGN_COMSOL_LOAD_NS="+(System.nanoTime()-start));
        }
        read(m,count);
        ModelUtil.remove("Drive");
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }
}
