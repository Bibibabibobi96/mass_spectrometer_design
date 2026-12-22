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
        writeGeometry(model, work.resolve("geometry.json"), inputs);
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }

    private static Model build(Properties p) {
        Model model = ModelUtil.create(TAG);
        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 3);
        GeomSequence geom = model.component("comp1").geom("geom1");
        geom.lengthUnit("m");
        geom.comments(p.getProperty("definition"));
        int count = Integer.parseInt(p.getProperty("bodies"));
        for (int i = 0; i < count; i++) {
            String prefix = "b" + i + ".";
            String group = "group_" + p.getProperty(prefix + "group");
            if (!Arrays.asList(geom.selection().tags()).contains(group)) {
                geom.selection().create(group, "CumulativeSelection");
                geom.selection(group).label("Potential "+p.getProperty(prefix+"group_label"));
            }
            selected(geom, "body" + i, p, prefix).set("contributeto", group);
        }
        for (int i = 0; i < Integer.parseInt(p.getProperty("grids")); i++) {
            selected(geom, "grid" + i, p, "g" + i + ".");
        }
        geom.feature("fin").set("action", "assembly");
        geom.feature("fin").set("createpairs", false);
        geom.run();
        return model;
    }

    private static GeomFeature selected(GeomSequence g, String tag, Properties p, String k) {
        buildShape(g, tag, p, k);
        GeomFeature f = g.feature(tag);
        f.comments(p.getProperty(k+"name") + "," + p.getProperty(k+"group"));
        f.label((tag.startsWith("body") ? "Electrode " : "Grid ")+p.getProperty(k+"label"));
        f.set("selresult", "on");
        f.set("selresultshow", "all");
        return f;
    }

    private static double[] values(Properties p, String key) {
        return Arrays.stream(p.getProperty(key).split(" ")).mapToDouble(Double::parseDouble).toArray();
    }

    private static void buildShape(GeomSequence g, String tag, Properties p, String k) {
        String kind = p.getProperty(k+"shape");
        double angle = number(p, k+"angle");
        double[] xyz = {number(p, k+"x"), number(p, k+"y"), number(p, k+"z")};
        boolean move = xyz[0] != 0 || xyz[1] != 0 || xyz[2] != 0;
        String rotated = move ? tag+"r" : tag;
        String local = angle == 0 ? rotated : tag+"s";
        if (kind.equals("Union") || kind.equals("Difference") || kind.equals("Intersection")) {
            String[] children = new String[Integer.parseInt(p.getProperty(k+"count"))];
            for (int j=0; j<children.length; j++) {
                children[j] = tag+"c"+j;
                buildShape(g, children[j], p, k+j+".");
            }
            g.create(local, kind);
            GeomFeature op = g.feature(local);
            op.set("intbnd", false);
            if (kind.equals("Difference")) {
                op.selection("input").set(children[0]);
                op.selection("input2").set(Arrays.copyOfRange(children, 1, children.length));
            } else {
                op.selection("input").set(children);
            }
        } else if (kind.equals("Extrude") || kind.equals("Revolve")) {
            String wp = tag+"p";
            g.create(wp, "WorkPlane");
            if (kind.equals("Revolve")) g.feature(wp).set("quickplane", "xz");
            profile(g.feature(wp).geom(), p, k);
            g.create(local, kind);
            GeomFeature feature = g.feature(local);
            feature.selection("input").set(wp);
            if (kind.equals("Revolve")) {
                feature.set("angtype", "full");
                feature.set("axis", new double[]{0, 1});
            } else {
                feature.set("distance", number(p, k+"h"));
            }
        } else if (kind.equals("Rectangle") || kind.equals("Circle")) {
            g.create(local, "WorkPlane");
            GeomSequence plane = g.feature(local).geom();
            plane.create("aperture", kind);
            if (kind.equals("Circle")) {
                plane.feature("aperture").set("r", number(p, k+"r"));
            } else {
                double[] w = values(p, k+"widths");
                plane.feature("aperture").set("base", "center");
                plane.feature("aperture").set("size", new double[]{2*w[0], 2*w[1]});
            }
        } else {
            g.create(local, kind);
            GeomFeature f = g.feature(local);
            if (kind.equals("Helix")) {
                for (String prop : new String[]{"rmaj", "rmin", "turns", "axialpitch"}) {
                    f.set(prop, number(p, k+prop));
                }
                f.set("chirality", p.getProperty(k+"chirality"));
                f.set("endcaps", "perpspine");
            } else if (kind.equals("Import")) {
                f.set("filename", new String(java.util.Base64.getDecoder().decode(p.getProperty(k+"file")),
                        java.nio.charset.StandardCharsets.UTF_8));
                f.set("unit", "current");
                f.set("check", "on");
                for (String prop : new String[]{"deletedetails", "simplify", "fixerrors", "healedges", "minimizetol",
                                                "fillholes", "keepbnd", "knit"}) f.set(prop, "off");
            } else {
                double a = number(p, k+"rx"), b = number(p, k+"ry"), h = number(p, k+"h");
                if (kind.equals("Block")) {
                    f.set("pos", new double[]{-a, -b, 0});
                    f.set("size", new double[]{2*a, 2*b, h});
                } else {
                    f.set("h", h);
                    if (kind.equals("ECone")) {
                        f.set("semiaxes", new double[]{a, b});
                        f.set("rat", 1.0);
                    } else {
                        f.set("r", a);
                        if (kind.equals("Cone")) {
                            f.set("specifytop", "radius");
                            f.set("rtop", b);
                        }
                    }
                }
            }
        }
        if (angle != 0) {
            g.create(rotated, "Rotate");
            GeomFeature r = g.feature(rotated);
            r.selection("input").set(local);
            r.set("axistype", "cartesian");
            r.set("axis", values(p, k+"axis"));
            r.set("rot", angle);
        }
        if (move) {
            g.create(tag, "Move");
            g.feature(tag).selection("input").set(rotated);
            g.feature(tag).set("displ", xyz);
        }
    }

    private static void profile(GeomSequence g, Properties p, String k) {
        String[] edges = new String[Integer.parseInt(p.getProperty(k+"segments"))];
        for (int i=0; i<edges.length; i++) {
            double[] v = values(p, k+"curve"+i);
            int n = (v.length-1)/2;
            edges[i] = "edge"+i;
            g.create(edges[i], n == 2 ? "LineSegment" : n == 3 ? "QuadraticBezier" : "CubicBezier");
            GeomFeature f = g.feature(edges[i]);
            if (n == 2) {
                f.set("specify1", "coord");
                f.set("specify2", "coord");
                f.set("coord1", new double[]{v[0], v[1]});
                f.set("coord2", new double[]{v[2], v[3]});
            } else {
                double[][] controls = new double[2][n];
                for (int j=0; j<n; j++) {
                    controls[0][j] = v[2*j];
                    controls[1][j] = v[2*j+1];
                }
                f.set("p", controls);
                if (n == 3) f.set("w", new double[]{1, v[6], 1});
            }
        }
        g.create("profile", "ConvertToSolid");
        g.feature("profile").selection("input").set(edges);
    }

    private static double number(Properties p, String key) {
        return Double.parseDouble(p.getProperty(key));
    }

    // On a bounded face swept by straight lines each coordinate reaches its extrema
    // on the boundary. Use the actual finalized edges, never the rendering mesh.
    private static double[] edgeBounds(GeomSequence geom, int[] edges) {
        if (edges.length == 0) throw new IllegalStateException("Missing bounding edges");
        double[] box = new double[6];
        for (int j = 0; j < 6; j++) box[j] = j % 2 == 0 ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
        for (int edge : edges) {
            double[] r = geom.edgeParamRange(edge);
            // Bracket stationary points, then solve for the actual parameter on the edge.
            double[] t = new double[17];
            for (int i = 0; i < t.length; i++) t[i] = r[0] + (r[1]-r[0])*i/(t.length-1);
            t[t.length-1] = r[1];
            double[][] x = geom.edgeX(edge, t);
            double[][] d = geom.edgeDX(edge, t);
            for (int axis = 0; axis < 3; axis++) {
                for (int i = 0; i < t.length; i++) {
                    extend(box, axis, x[i][axis]);
                    if (i == 0 || d[i-1][axis]*d[i][axis] >= 0) continue;
                    double lo = t[i-1], hi = t[i];
                    for (int n = 0; n < 36; n++) {
                        double mid = (lo+hi)/2;
                        double slope = geom.edgeDX(edge, new double[]{mid})[0][axis];
                        if (slope*d[i-1][axis] > 0) lo = mid;
                        else hi = mid;
                    }
                    extend(box, axis, geom.edgeX(edge, new double[]{(lo+hi)/2})[0][axis]);
                }
            }
        }
        return box;
    }

    private static void extend(double[] box, int axis, double value) {
        box[2*axis] = Math.min(box[2*axis], value);
        box[2*axis+1] = Math.max(box[2*axis+1], value);
    }

    private static void writeGeometry(Model model, Path output, Properties inputs) throws IOException {
        var comp = model.component("comp1");
        GeomSequence geom = comp.geom("geom1");
        String definition = geom.comments();
        if (definition == null || definition.isEmpty()) definition = geom.label();  // Earlier MPH files stored the digest in the label.
        if (!"m".equals(geom.lengthUnit()) || !definition.matches("[0-9a-f]{64}")) {
            throw new IllegalStateException("Missing SI geometry or definition binding.");
        }
        try (BufferedWriter writer = Files.newBufferedWriter(output)) {
            writer.write("{\"length_unit\":\"m\",\"domains\":" + geom.getNDomains()
                    + ",\"kernel_bounds_m\":" + Arrays.toString(geom.getBoundingBox())
                    + ",\"definition\":\"" + definition + "\",\"features\":{");
            String separator = "";
            double[][] vertices = null;
            var tags = Arrays.asList(geom.feature().tags());
            for (String tag : tags) {
                if (!tag.matches("(body|grid)[0-9]+")) continue;
                var feature = geom.feature(tag);
                String binding = feature.comments();
                if (binding == null || binding.isEmpty()) binding = feature.label();
                if (!binding.matches("[A-Za-z0-9_]+,[A-Za-z0-9_]+")) {
                    throw new IllegalStateException("Invalid electrode or grid label.");
                }
                String[] pair = binding.split(",");
                int[] faces = comp.selection("geom1_" + tag + "_bnd").entities(2);
                writer.write(separator + "\"" + tag + "\":{\"name\":\"" + pair[0] + "\",\"group\":\""
                        + pair[1] + "\",\"boundaries\":" + Arrays.toString(faces));
                var measure = comp.measure();
                String prefix = tag.charAt(0) + tag.substring(4);
                if (tag.startsWith("body")) {
                    int[] ids = comp.selection("geom1_" + tag + "_dom").entities(3);
                    if (ids.length != 1) {
                        throw new IllegalStateException("Expected one domain for " + tag);
                    }
                    measure.selection().geom(3).set(ids);
                    // Inspect the native primitive before our Rotate and Move nodes, also on cold reads.
                    GeomFeature f = geom.feature(tags.contains(tag+"s") ? tag+"s" : tags.contains(tag+"r") ? tag+"r" : tag);
                    String type = f.getType();
                    if (type.equals("Cylinder") || type.equals("Cone") || type.equals("ECone")) {
                        double[] radii;
                        if (type.equals("ECone")) {
                            if (f.getDouble("rat") != 1.) throw new IllegalStateException("Expected an elliptic cylinder");
                            radii = f.getDoubleArray("semiaxes");
                        } else {
                            double a = f.getDouble("r");
                            radii = new double[]{a, type.equals("Cone") ? f.getDouble("rtop") : a};
                        }
                        writer.write(",\"primitive\":\"" + type + "\",\"dimensions_m\":"
                                + Arrays.toString(new double[]{radii[0], radii[1], f.getDouble("h")}));
                    }
                    if (inputs.containsKey(prefix+".edge_hull") && !type.equals("Intersection"))
                        throw new IllegalStateException("Expected an intersection");
                    int[] groupIds = comp.selection("geom1_group_" + pair[1] + "_dom").entities(3);
                    writer.write(",\"domain\":" + ids[0] + ",\"volume_m3\":" + measure.getVolume()
                            + ",\"group_domains\":" + Arrays.toString(groupIds));
                } else {
                    measure.selection().geom(2).set(faces);
                    writer.write(",\"area_m2\":" + measure.getArea());
                }
                if (inputs.containsKey(prefix + ".vertices_m")) {
                    if (vertices == null) vertices = geom.getVertexCoord();
                    int[] points = comp.selection("geom1_" + tag + "_pnt").entities(0);
                    double[][] xyz = new double[points.length][3];
                    for (int i=0; i<points.length; i++) for (int j=0; j<3; j++)
                        xyz[i][j] = vertices[j][points[i]-1];
                    writer.write(",\"vertices_m\":" + Arrays.deepToString(xyz));
                }
                if (inputs.containsKey(prefix + ".edge_check")) {
                    int[] edges = comp.selection("geom1_" + tag + "_edg").entities(1);
                    writer.write(",\"edge_bounds_m\":" + Arrays.toString(edgeBounds(geom, edges)));
                    if (inputs.containsKey(prefix + ".edge_hull")) {
                        int count = Integer.parseInt(inputs.getProperty(prefix + ".edge_hull"));
                        writer.write(",\"edge_samples_m\":[");
                        for (int j=0; j<edges.length; ++j) {
                            int edge = edges[j];
                            double[] r = geom.edgeParamRange(edge);
                            double[] t = new double[count+1];
                            for (int i=0; i<t.length-1; ++i) t[i] = r[0] + (r[1]-r[0])*i/(t.length-1);
                            t[t.length-1] = r[1];
                            if (j>0) writer.write(",");
                            writer.write(Arrays.deepToString(geom.edgeX(edge, t)));
                        }
                        writer.write("]");
                    }
                }
                // Preserve both raw enclosures for diagnostics.
                String[] objects = geom.feature(tag).objectNames();
                if (objects.length != 1) throw new IllegalStateException("Expected one object for " + tag);
                double[] box = geom.obj(objects[0]).getBoundingBox();
                writer.write(",\"kernel_bounds_m\":" + Arrays.toString(box)
                        + ",\"sample_bounds_m\":" + Arrays.toString(measure.getBoundingBox()) + "}");
                separator = ",";
            }
            writer.write("}}\n");
        }
    }
}
