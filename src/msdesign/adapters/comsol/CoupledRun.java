import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

/** Bound thermal emitter, particle-field interaction and existing final-time evaluation. */
public class CoupledRun {
    public static void main(String[] args) throws Exception {
        Properties p = new Properties();
        try (var in = Files.newBufferedReader(Path.of("input.properties"))) { p.load(in); }
        long start = System.nanoTime();
        Model m = ModelUtil.loadCopy("Coupled", "input.mph");
        System.out.println("MSDESIGN_COMSOL_LOAD_NS="+(System.nanoTime()-start));
        var study = m.study("std1");
        var step = study.feature("bcpt");
        var c = m.component("comp1");
        var pt = c.physics("cpt");
        var coupling = c.multiphysics("epfi1");
        var emission = pt.feature("te1");
        var force = pt.feature("ef1");
        int iterations = Integer.parseInt(p.getProperty("iterations"));
        String coefficient = p.getProperty("emission")+"[A/(m^2*K^2)]";
        boolean solve = "coupled-solve".equals(p.getProperty("operation"));
        if (solve) {
            m.param().set("A0",coefficient);
            step.set("iter",iterations);
        } else if (!"coupled-read".equals(p.getProperty("operation")))
            throw new IllegalArgumentException("Expected a coupled study or read");
        if (!"BidirectionallyCoupledParticleTracing".equals(step.getType())
                || step.getInt("iter") != iterations || !coefficient.equals(m.param().get("A0"))
                || !coupling.isActive() || !"ElectricParticleFieldInteraction".equals(coupling.getType())
                || !"cpt".equals(coupling.getString("ChargeDensitySource_physics"))
                || !"es".equals(coupling.getString("ChargeDensityDestination_physics"))
                || !emission.isActive() || !"ThermionicEmission".equals(emission.getType())
                || !"A0".equals(emission.getString("Ath")) || !force.isActive()
                || !"root.comp1.es.Ex".equals(force.getString("E_src")))
            throw new IllegalStateException("Thermal emission or field coupling differs");
        var ev = m.result().numerical("gev1");
        var ds = m.result().dataset("part1");
        if (!"EvalGlobal".equals(ev.getType()) || !"part1".equals(ev.getString("data"))
                || !"sol1".equals(ds.getString("solution")) || !"Particle".equals(ds.getType())
                || !Arrays.equals(ev.getStringArray("expr"),new String[]{"cpt.pcnt1.It","minop1(V,y)","minop1(V)"}))
            throw new IllegalStateException("Current or potential dataset differs");
        var table = m.result().table(ev.getString("table"));
        String[] units = {"A","m","V"};
        if (solve) {
            // Study.run() does not replace a template's tables or cached plots.
            m.result().clearStoredPlotData();
            for (String tag : m.result().table().tags()) m.result().table(tag).clearTableData();
            ev.set("unit",units);
            System.out.println("MSDESIGN_COMSOL_SOLVE_START");
            System.out.flush();
            study.run();
            try {
                ev.setResult();
            } finally {
                m.save("coupled.mph");
                System.out.println("MSDESIGN_COMSOL_SAVED=coupled.mph");
                System.out.flush();
            }
        }
        double[][] q = ev.getReal();
        if (q.length!=3 || Arrays.stream(q).anyMatch(a -> a.length!=1 || !Double.isFinite(a[0])))
            throw new IllegalStateException("Expected one final evaluation");
        double[][] rows = table.getReal();
        if (!Arrays.equals(units,ev.getStringArray("unit")) || rows.length!=1 || rows[0].length<3)
            throw new IllegalStateException("Missing final SI table");
        for (int i=0; i<3; ++i)
            if (rows[0][rows[0].length-3+i]!=q[i][0])
                throw new IllegalStateException("Stored table differs from the saved solution");
        Files.writeString(Path.of("coupled.json"),"{\"current_a\":"+q[0][0]+",\"minimum_y_m\":"+q[1][0]
            +",\"minimum_v\":"+q[2][0]+"}");
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }
}
