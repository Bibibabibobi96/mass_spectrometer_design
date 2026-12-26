import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Properties;

/** Stationary A_phi, with rectangular sections in the laboratory r,z plane. */
public final class MagneticRun {
    private static final Properties input = new Properties();

    private static void log(String message) {
        System.out.println("MSDESIGN_COMSOL_" + message);
        System.out.flush();
    }

    private static String parameter(Model m, String name, String unit, boolean create) {
        if (create) m.param().set(name, input.getProperty(name) + (unit.isEmpty() ? "" : "[" + unit + "]"));
        double expected = Double.parseDouble(input.getProperty(name));
        if (m.param().evaluate(name) != expected) throw new IllegalStateException("Changed " + name);
        return name;
    }

    private static void configure(Model m, boolean create) {
        var c = m.component("comp1");
        var g = c.geom("geom1");
        int count = Integer.parseInt(input.getProperty("count"));
        for (String key : new String[]{"radius", "bottom", "top"}) parameter(m, key, "m", create);
        if (create) {
            g.axisymmetric(true);
            g.lengthUnit("m");
            var air = g.create("air", "Rectangle");
            air.label("Air cylinder");
            air.set("pos", new String[]{"0", "bottom"});
            air.set("size", new String[]{"radius", "top-bottom"});
        }
        for (int i=1; i<=count; i++) {
            String p = "ms"+i+"_";
            for (String key : new String[]{"r0", "r1", "z0", "z1"}) parameter(m, p+key, "m", create);
            if (create) {
                var part = g.create("part"+i, "Rectangle");
                part.label(input.getProperty(p+"kind")+" "+i);
                part.set("pos", new String[]{p+"r0",p+"z0"});
                part.set("size", new String[]{p+"r1-"+p+"r0", p+"z1-"+p+"z0"});
                part.set("selresult", "on");
            }
        }
        if (create) {
            g.run();
            c.physics().create("mf", "InductionCurrents", "geom1");
        }
        var mf = c.physics("mf");
        if (create) mf.prop("ShapeProperty").set("order_magneticvectorpotential","3");
        if (!g.isAxisymmetric() || !"m".equals(g.lengthUnit()) || !"InductionCurrents".equals(mf.getType())
                || !"outofplane".equals(mf.prop("components").getString("components")))
            throw new IllegalStateException("Expected axisymmetric A_phi");
        var assigned = new HashSet<Integer>();
        for (int i=1; i<=count; i++) {
            String p = "ms"+i+"_", kind = input.getProperty(p+"kind");
            String selection = "geom1_part"+i+"_dom", tag = "solid"+i;
            boolean permanent = kind.equals("permanent"), coil = kind.equals("winding");
            String mu = coil ? "1" : parameter(m, p+"mu_r", "", create);
            if (create) mf.create(tag, "AmperesLawSolid", 2);
            var solid = mf.feature(tag);
            String suffix = permanent ? "_crel_BH_RemanentFluxDensity" : "";
            if (create) {
                solid.label(kind+" "+i+" - magnetic properties");
                solid.selection().named(selection);
                solid.set("sigma_mat","userdef");
                solid.set("sigma","0");
                solid.set("epsilonr_mat","userdef");
                solid.set("epsilonr","1");
                if (permanent) solid.set("ConstitutiveRelationBH", "RemanentFluxDensity");
                solid.set("mur"+suffix+"_mat","userdef");
                solid.set("mur"+suffix,mu);
            }
            int[] ids = solid.selection().entities();
            if (!solid.isActive() || ids.length != 1 || !assigned.add(ids[0])
                    || !Arrays.equals(ids,c.selection(selection).entities())
                    || !Arrays.asList(solid.getStringArray("mur"+suffix)).contains(mu))
                throw new IllegalStateException("Check magnetic material "+i);
            if (permanent) {
                String br = parameter(m, p+"remanence_t","T",create);
                if (create) {
                    solid.set("normBr"+suffix+"_mat","userdef");
                    solid.set("normBr"+suffix,"abs("+br+")");
                    solid.set("e"+suffix,new String[]{"0","0","if("+br+">=0,1,-1)"});
                }
                if (!"RemanentFluxDensity".equals(solid.getString("ConstitutiveRelationBH"))
                        || !("abs("+br+")").equals(solid.getString("normBr"+suffix)))
                    throw new IllegalStateException("Check remanence "+i);
            } else if (coil) {
                String n = parameter(m,p+"turns","",create), current = parameter(m,p+"current_a","A",create);
                String j = n+"*"+current+"/(("+p+"r1-"+p+"r0)*("+p+"z1-"+p+"z0))";
                if (create) mf.create("coil"+i,"ExternalCurrentDensity",2);
                var winding = mf.feature("coil"+i);
                if (create) {
                    winding.label("Winding "+i+" - azimuthal current density");
                    winding.selection().named(selection);
                    winding.set("Je", new String[]{"0",j,"0"});
                }
                if (!winding.isActive() || !Arrays.equals(ids,winding.selection().entities())
                        || !j.equals(winding.getStringArray("Je")[1]))
                    throw new IllegalStateException("Check winding "+i);
            }
        }
    }

    private static double[][] sample(Model m) {
        if (!input.containsKey("probes")) return new double[0][];
        String[] pairs = input.getProperty("probes").split(";");
        double[][] points = new double[2][pairs.length], rows = new double[pairs.length][4];
        for (int i=0; i<pairs.length; i++) {
            String[] pair = pairs[i].split(",");
            for (int j=0; j<2; j++) points[j][i] = rows[i][j] = Double.parseDouble(pair[j]);
        }
        var read = m.result().numerical().create("field","Interp");
        read.set("data","dset1");
        read.set("expr",new String[]{"mf.Br","mf.Bz"});
        read.set("unit",new String[]{"T","T"});
        read.set("coord",points);
        double[][][] values = read.getData();
        for (int j=0; j<2; j++) {
            if (values[j].length!=1 || values[j][0].length!=pairs.length)
                throw new IllegalStateException("Unexpected magnetic solution shape");
            for (int i=0; i<pairs.length; i++) rows[i][j+2]=values[j][0][i];
        }
        return rows;
    }

    public static void main(String[] args) throws IOException {
        try (var stream = Files.newInputStream(Path.of("input.properties"))) { input.load(stream); }
        Model m;
        switch (input.getProperty("operation")) {
            case "magnetic-solve":
                m = ModelUtil.create("MSDesign");
                m.component().create("comp1",true);
                m.component("comp1").geom().create("geom1",2);
                configure(m,true);
                m.component("comp1").mesh().create("mesh1");
                m.component("comp1").mesh("mesh1").autoMeshSize(Integer.parseInt(input.getProperty("mesh")));
                m.component("comp1").mesh("mesh1").run();
                m.study().create("std1");
                m.study("std1").create("stat","Stationary");
                log("SOLVE_START");
                m.study("std1").run();
                m.result().create("flux","PlotGroup2D");
                var plot = m.result("flux");
                plot.label("Magnetic flux density (T)");
                plot.set("data","dset1");
                plot.create("field","Surface");
                plot.feature("field").set("expr","mf.normB");
                plot.feature("field").set("unit","T");
                m.save("magnetic.mph");
                log("SAVED=magnetic.mph");
                break;
            case "magnetic-read":
                long start=System.nanoTime();
                m=ModelUtil.loadCopy("MSDesign",input.getProperty("input_path","input.mph"));
                log("LOAD_NS="+(System.nanoTime()-start));
                configure(m,false);
                break;
            default: throw new IllegalArgumentException("Unknown magnetic operation");
        }
        var c = m.component("comp1");
        Files.writeString(Path.of("magnetic.json"),
            "{\"mesh\":"+(int)c.mesh("mesh1").autoMeshSize()+",\"triangles\":"+c.mesh("mesh1").getNumElem("tri")
            +",\"order\":"+c.physics("mf").prop("ShapeProperty").getString("order_magneticvectorpotential")
            +",\"bounds\":"+Arrays.toString(c.geom("geom1").getBoundingBox())
            +",\"rz_m_Brz_T\":"+Arrays.deepToString(sample(m))+"}\n");
        log("COMPLETE");
    }
}
