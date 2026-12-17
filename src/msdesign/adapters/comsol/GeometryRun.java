import com.comsol.model.GeomSequence;
import com.comsol.model.GeomFeature;
import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

public final class GeometryRun {
    private static final String TAG = "MSDesignGeometry";

    public static void main(String[] args) throws IOException {
        Path work = Path.of(".");
        Properties inputs = new Properties();
        try (Reader reader = Files.newBufferedReader(work.resolve("input.properties"))) {
            inputs.load(reader);
        }
        try {
            Model model;
            switch (inputs.getProperty("operation")) {
                case "geometry-build":
                    model = build(inputs);
                    model.save(work.resolve("geometry.mph").toString());
                    break;
                case "geometry-read":
                    long start = System.nanoTime();
                    model = ModelUtil.loadCopy(TAG, work.resolve("input.mph").toString());
                    System.out.println("MSDESIGN_COMSOL_LOAD_NS=" + (System.nanoTime() - start));
                    break;
                default:
                    throw new IllegalArgumentException("Expected a geometry build or a cold read.");
            }
            writeGeometry(model, work.resolve("geometry.csv"));
        } finally {
            if (Arrays.asList(ModelUtil.tags()).contains(TAG)) {
                ModelUtil.remove(TAG);
            }
        }
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }

    private static Model build(Properties p) {
        Model model = ModelUtil.create(TAG);
        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 3);
        GeomSequence geom = model.component("comp1").geom("geom1");
        geom.lengthUnit("m");
        int count = Integer.parseInt(p.getProperty("bodies"));
        for (int i = 0; i < count; i++) {
            String prefix = "b" + i + ".";
            String body = "body" + i;
            String shape = p.getProperty(prefix + "shape");
            double x = number(p, prefix + "x");
            double y = number(p, prefix + "y");
            double z = number(p, prefix + "z");
            double h = number(p, prefix + "h");
            int bore = Integer.parseInt(p.getProperty(prefix + "bore"));
            int cuts = Integer.parseInt(p.getProperty(prefix + "cuts"));
            double angle = number(p, prefix + "angle");
            String local = angle == 0 ? body : "local" + i;
            String outer = bore + cuts == 0 ? local : "outer" + i;
            profile(geom, outer, shape, x, y, z, h, number(p, prefix + "rx"), number(p, prefix + "ry"));
            if (bore + cuts > 0) {
                String[] tools = new String[bore + cuts];
                if (bore == 1) {
                    tools[0] = "bore" + i;
                    double overshoot = h * 0.1;
                    profile(geom, tools[0], shape, x, y, z - overshoot, h + 2 * overshoot,
                            number(p, prefix + "ix"), number(p, prefix + "iy"));
                }
                for (int j = 0; j < cuts; j++) {
                    String c = prefix + "cut" + j + ".";
                    String tool = "cut" + i + "_" + j;
                    tools[j + bore] = tool;
                    geom.create(tool, "Block");
                    GeomFeature cut = geom.feature(tool);
                    cut.set("pos", new double[]{number(p, c + "px"), number(p, c + "py"), number(p, c + "pz")});
                    cut.set("size", new double[]{number(p, c + "sx"), number(p, c + "sy"), number(p, c + "sz")});
                }
                geom.create(local, "Difference");
                geom.feature(local).selection("input").set(outer);
                geom.feature(local).selection("input2").set(tools);
            }
            if (angle != 0) {
                geom.create(body, "Rotate");
                GeomFeature rotation = geom.feature(body);
                rotation.selection("input").set(local);
                rotation.set("pos", new double[]{x, y, z});
                rotation.set("axistype", "cartesian");
                rotation.set("axis", new double[]{number(p, prefix + "ax"), number(p, prefix + "ay"),
                                                   number(p, prefix + "az")});
                rotation.set("rot", angle);
            }
            String group = p.getProperty(prefix + "group");
            String groupTag = "group_" + group;
            if (!Arrays.asList(geom.selection().tags()).contains(groupTag)) {
                geom.selection().create(groupTag, "CumulativeSelection");
            }
            GeomFeature electrode = geom.feature(body);
            electrode.label(p.getProperty(prefix + "name") + "," + group);
            electrode.set("selresult", "on");
            electrode.set("selresultshow", "dom");
            electrode.set("contributeto", groupTag);
        }
        geom.feature("fin").set("action", "assembly");
        geom.feature("fin").set("createpairs", false);
        geom.run();
        return model;
    }

    private static void profile(GeomSequence geom, String tag, String shape, double x, double y,
                                double z, double h, double rx, double ry) {
        geom.create(tag, shape);
        GeomFeature feature = geom.feature(tag);
        if ("ECone".equals(shape)) {
            feature.set("pos", new double[]{x, y, z});
            feature.set("semiaxes", new double[]{rx, ry});
            feature.set("rat", 1.0);
            feature.set("h", h);
        } else if ("Cylinder".equals(shape) || "Cone".equals(shape)) {
            if ("Cone".equals(shape)) {
                feature.set("specifytop", "radius");
                feature.set("rtop", ry);
            }
            feature.set("pos", new double[]{x, y, z});
            feature.set("r", rx);
            feature.set("h", h);
        } else if ("Block".equals(shape)) {
            feature.set("pos", new double[]{x - rx, y - ry, z});
            feature.set("size", new double[]{2 * rx, 2 * ry, h});
        } else {
            throw new IllegalArgumentException("Unknown electrode profile: " + shape);
        }
    }

    private static double number(Properties p, String key) {
        return Double.parseDouble(p.getProperty(key));
    }

    private static void writeGeometry(Model model, Path output) throws IOException {
        GeomSequence geom = model.component("comp1").geom("geom1");
        try (BufferedWriter writer = Files.newBufferedWriter(output)) {
            writer.write("length_unit,domains,xmin,xmax,ymin,ymax,zmin,zmax\n");
            writer.write(geom.lengthUnit() + "," + geom.getNDomains());
            for (double value : geom.getBoundingBox()) {
                writer.write("," + value);
            }
            writer.write("\nfeature,name,group,domain,volume_m3,group_domains\n");
            for (String tag : geom.feature().tags()) {
                if (tag.matches("body[0-9]+")) {
                    String label = geom.feature(tag).label();
                    String group = label.split(",", -1)[1];
                    int[] ids = model.component("comp1").selection("geom1_" + tag + "_dom").entities(3);
                    if (ids.length != 1) {
                        throw new IllegalStateException("Expected one domain for " + tag);
                    }
                    var measure = model.component("comp1").measure();
                    measure.selection().geom(3).set(ids);
                    int[] groupIds = model.component("comp1")
                            .selection("geom1_group_" + group + "_dom").entities(3);
                    String domains = Arrays.toString(groupIds).replaceAll("[^0-9,]", "").replace(',', ' ');
                    writer.write(tag + "," + label + "," + ids[0] + "," + measure.getVolume()
                            + "," + domains + "\n");
                }
            }
        }
    }
}
