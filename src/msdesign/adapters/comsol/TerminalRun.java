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
        long start = System.nanoTime();
        Model m = ModelUtil.loadCopy("terminal", p.getProperty("input_path", "input.mph"));
        System.out.println("MSDESIGN_COMSOL_LOAD_NS=" + (System.nanoTime() - start));
        boolean solve = "particle-solve".equals(p.getProperty("operation"));
        String physics = p.getProperty("physics_id");
        ModelNode c = m.component(p.getProperty("component"));
        var pt = c.physics(physics);
        int count = Integer.parseInt(p.getProperty("walls"));
        String[][] hits = new String[count+1][];
        if (!"NoneParticle".equals(pt.prop("ReuseParticleDegreesOfFreedom").getString("ReuseParticleDegreesOfFreedom")))
            throw new IllegalStateException("Particle slot reuse invalidates terminal evidence");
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
        if (count > 0) for (String name : AUX) {
            var aux = pt.feature(name);
            if (!aux.isActive() || !name.equals(aux.getString("fieldVariableName"))
                    || !"0".equals(aux.getString("R")) || !"WithRespectToTime".equals(aux.getString("Integrate"))
                    || !aux.comments().equals(p.getProperty("binding")))
                throw new IllegalStateException("Particle/wall evidence differs "+name);
        }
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
            if (!"Wall".equals(wall.getType()) || !"NoneCondition".equals(wall.getString("PrimaryParticleCondition"))
                    || !wall.getString("WallCondition").equals(fields[1]) || !Arrays.equals(actual, expected))
                throw new IllegalStateException("Wall selection or action differs " + fields[0]);
            if (fields[1].equals("Disappear")) {
                hits[i] = accumulators(c, p, fields[0], i, solve);
                continue;
            }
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
            m.result().clearStoredPlotData();
            for (String tag : m.result().table().tags()) m.result().table(tag).clearTableData();
            String study = p.getProperty("study");
            m.study(study).createAutoSequences("sol");
            String sol = p.getProperty("solution");
            m.result().dataset().create(p.getProperty("dataset"), "Particle");
            m.result().dataset(p.getProperty("dataset")).set("solution", sol);
            System.out.println("MSDESIGN_COMSOL_SOLVE_START");
            System.out.flush();
            m.sol(sol).runAll(true);
            m.save("particles.mph");
            System.out.println("MSDESIGN_COMSOL_SAVED=particles.mph");
            System.out.flush();
        } else {
            read(m, p, physics, hits);
        }
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }

    // Particle variables are discarded on Disappear. Each wall element instead keeps
    // an independent count and the exact sum of distinct powers of two per block.
    private static String[] accumulators(ModelNode c, Properties p, String tag, int number, boolean solve) {
        String physics = p.getProperty("physics_id");
        var wall = c.physics(physics).feature(tag);
        String[] blocks = p.getProperty("blocks").split(" ");
        String[] expr = new String[blocks.length+2];
        expr[0] = "dom";
        for (int j=1; j<expr.length; j++) {
            String id = "mshit"+j, name = id+"_"+number;
            String value = j==1 ? "1" : p.getProperty("mask"+blocks[j-2]);
            if (solve) {
                var a = wall.create(id, "BoundaryAccumulator", 2);
                a.label(j==1 ? "Disappear count" : "Disappear slots from "+blocks[j-2]);
                a.set("AccumulatorType","Count");
                a.set("AccumulateOver","ParticleWallInteractions");
                a.set("ParticleSelection","ReleaseFeature");
                a.set("ReleaseFeature","All");
                a.set("ComputeSmoothedAccumulatedVariable",false);
                a.set("AccumulatedVariableName",name);
                a.set("R",value);
                a.set("StudyStep",p.getProperty("study")+"/"+p.getProperty("step"));
            }
            var a = wall.feature(id);
            if (!a.isActive() || !"BoundaryAccumulator".equals(a.getType())
                    || !"Count".equals(a.getString("AccumulatorType"))
                    || !"ParticleWallInteractions".equals(a.getString("AccumulateOver"))
                    || !"ReleaseFeature".equals(a.getString("ParticleSelection"))
                    || !"All".equals(a.getString("ReleaseFeature")) || a.getBoolean("ComputeSmoothedAccumulatedVariable")
                    || !name.equals(a.getString("AccumulatedVariableName")) || !value.equals(a.getString("R")))
                throw new IllegalStateException("Disappearance evidence differs "+tag);
            expr[j] = physics+"."+tag+"."+id+"."+name;
        }
        return expr;
    }

    private static void writeHits(Model m, Properties p, String[][] hits, int last, PrintWriter out) {
        if (!p.containsKey("blocks")) return;
        var ds = m.result().dataset().create("msfaces","Solution");
        ds.set("solution",p.getProperty("solution"));
        var c = m.component(p.getProperty("component"));
        String sep = "";
        for (int i=1; i<hits.length; i++) if (hits[i]!=null) {
            var wall = c.physics(p.getProperty("physics_id")).feature(p.getProperty("wall"+i).split(",")[0]);
            var eval = m.result().numerical().create("mse"+i,"Eval");
            eval.set("data","msfaces");
            eval.selection().geom(wall.selection().geom(),2);
            eval.selection().set(wall.selection().entities());
            eval.set("expr",hits[i]);
            eval.set("solnum",new int[]{last});
            eval.set("smooth","none");
            eval.set("pattern","gauss");
            eval.set("gporder",1);
            double[][][] data = eval.getData();
            String[] blocks = p.getProperty("blocks").split(" ");
            for (int k=0;k<data[0][0].length;k++) {
                long count = exact(data[1][0][k]);
                if (count==0) continue;
                out.print(sep+"["+i+","+exact(data[0][0][k])+","+count);
                for (int j=0; j<blocks.length; j++) {
                    long bits = exact(data[j+2][0][k]);
                    while (bits!=0) {
                        out.print(","+(Long.parseLong(blocks[j])+Long.numberOfTrailingZeros(bits)));
                        bits &= bits-1;
                        count--;
                    }
                }
                if (count!=0) throw new IllegalStateException("Disappearance count mismatch");
                out.print("]");
                sep = ",";
            }
        }
    }

    private static long exact(double v) {
        if (v<0 || v>=(1L<<48) || v!=(long)v)
            throw new IllegalStateException("Invalid boundary accumulator");
        return (long)v;
    }

    private static void read(Model m, Properties p, String pt, String[][] hits) throws Exception {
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
        double[][][] a = new double[hits.length == 1 ? 11 : expr.length][][];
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
            out.print("],\"disappear\":[");
            writeHits(m, p, hits, times.length, out);
            out.println("]}");
            if (out.checkError()) throw new java.io.IOException("Terminal output incomplete");
        }
    }
}
