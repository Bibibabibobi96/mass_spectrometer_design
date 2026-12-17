import com.comsol.model.Model;
import com.comsol.model.ModelNode;
import com.comsol.model.NumericalFeature;
import com.comsol.model.util.ModelUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.io.PrintWriter;
import java.util.Arrays;
import java.util.Base64;
import java.nio.charset.StandardCharsets;
import java.util.Properties;

public final class TerminalRun {
    private static final String[] AUX = {"mswall", "msclock"};

    public static void main(String[] args) throws Exception {
        Properties p = new Properties();
        try (var reader = Files.newBufferedReader(Path.of("input.properties"))) { p.load(reader); }
        Model m = ModelUtil.loadCopy("terminal", "input.mph");
        try {
            boolean solve = "particle-solve".equals(p.getProperty("operation"));
            String physics = p.getProperty("physics_id");
            ModelNode c = m.component(p.getProperty("component"));
            var pt = c.physics(physics);
            int count = Integer.parseInt(p.getProperty("walls"));
            if (solve) {
                pt.prop("StoreParticleStatusData").set("StoreParticleStatusData", true);
                if (count > 0) for (String name : AUX) {
                    var aux = pt.create(name, "AuxiliaryField", -1);
                    aux.label(name.equals("mswall") ? "Last wall number" : "Last wall time (s)");
                    aux.comments(p.getProperty("binding"));
                    aux.set("fieldVariableName", name);
                    aux.set("R", "0");
                    aux.set("Integrate", "WithRespectToTime");
                    aux.set("StudyStep", p.getProperty("study") + "/" + p.getProperty("step"));
                }
            }
            if (!pt.prop("StoreParticleStatusData").getBoolean("StoreParticleStatusData"))
                throw new IllegalStateException("Particle status was not stored");
            if (count > 0 && !pt.feature("mswall").comments().equals(p.getProperty("binding")))
                throw new IllegalStateException("Particle/wall binding differs from the solved model");
            for (int i=1; i<=count; i++) {
                String[] fields = p.getProperty("wall"+i).split(",");
                var wall = pt.feature(fields[0]);
                String label = new String(Base64.getDecoder().decode(p.getProperty("label"+i)), StandardCharsets.UTF_8);
                if (solve) wall.label(label);
                if (!wall.isActive() || !label.equals(wall.label()))
                    throw new IllegalStateException("Inactive or mismatched wall " + fields[0]);
                int[] actual = wall.selection().entities();
                Arrays.sort(actual);
                int[] expected = Arrays.stream(fields).skip(2).mapToInt(Integer::parseInt).toArray();
                if (!wall.getString("WallCondition").equals(fields[1]) || !Arrays.equals(actual, expected))
                    throw new IllegalStateException("Wall selection or action differs " + fields[0]);
                for (String aux : AUX) {
                    String value = aux.equals("mswall") ? Integer.toString(i) : "t/1[s]";
                    if (solve) {
                        wall.set("caux_"+aux, "1");
                        wall.set("daux_"+aux, value);
                    }
                    if (!"1".equals(wall.getString("caux_"+aux)) || !value.equals(wall.getString("daux_"+aux)))
                        throw new IllegalStateException("Wall evidence differs " + fields[0]);
                }
            }
            if (solve) {
                String study = p.getProperty("study");
                m.study(study).createAutoSequences("sol");
                String sol = p.getProperty("solution");
                m.result().dataset().create(p.getProperty("dataset"), "Particle");
                m.result().dataset(p.getProperty("dataset")).set("solution", sol);
                System.out.println("MSDESIGN_COMSOL_SOLVE_START");
                System.out.flush();
                m.sol(sol).runAll(true);
                m.save("particles.mph");
            } else {
                read(m, p, physics, count);
            }
        } finally { ModelUtil.remove("terminal"); }
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }

    private static void read(Model m, Properties p, String pt, int walls) throws Exception {
        String solution = p.getProperty("solution"), dataset = p.getProperty("dataset");
        var data = m.result().dataset(dataset);
        if (!"Particle".equals(data.getType()) || !solution.equals(data.getString("solution")))
            throw new IllegalStateException("Particle dataset or solution differs");
        double[] times = m.sol(solution).getPVals();
        if (times.length < 2) throw new IllegalStateException("Missing particle interval");
        m.result().numerical().create("msends", "Particle");
        NumericalFeature ev = m.result().numerical("msends");
        ev.set("data", dataset);
        String[] expr = {pt+".pidx","qx/1[m]","qy/1[m]","qz/1[m]",pt+".vx/1[m/s]",pt+".vy/1[m/s]",
                         pt+".vz/1[m/s]",pt+".fs",pt+".st/1[s]",pt+".mp/1[kg]",pt+".Z",AUX[0],AUX[1]};
        ev.set("innerinput", "manual");
        ev.set("solnum", new int[]{1,times.length});
        double[][][] a = new double[walls == 0 ? 11 : expr.length][][];
        for (int j=0;j<a.length;j++) {
            ev.set("expr", expr[j]);
            a[j] = ev.getReal();
            if (a[j].length == 0 || a[j].length != a[0].length || a[j][0].length != 2)
                throw new IllegalStateException("Particle population or times differ");
        }
        try (PrintWriter out = new PrintWriter("terminal.json", "UTF-8")) {
            out.print("{\"binding\":\""+p.getProperty("binding")+"\",\"first_s\":"+times[0]+",\"last_s\":"+times[times.length-1]+",\"frames\":[");
            for (int k=0;k<2;k++) {
                out.print(k==0 ? "[" : ",[");
                for (int i=0;i<a[0].length;i++) {
                    out.print(i==0 ? "[" : ",[");
                    for (int j=0;j<a.length;j++) {
                        if (j>0) out.print(",");
                        double v = a[j][i][k];
                        out.print(Double.isFinite(v) ? Double.toString(v) : "null");
                    }
                    out.print("]");
                }
                out.print("]");
            }
            out.println("]}");
            if (out.checkError()) throw new java.io.IOException("Terminal output incomplete");
        }
    }
}
