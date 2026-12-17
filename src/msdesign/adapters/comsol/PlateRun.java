import com.comsol.model.Model;
import com.comsol.model.ModelNode;
import com.comsol.model.NumericalFeature;
import com.comsol.model.util.ModelUtil;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

public final class PlateRun {
    private static final String TAG = "MSDesign";
    private static final String COMPONENT = "comp1";
    private static final String GEOMETRY = "geom1";

    public static void main(String[] args) throws IOException {
        Path work = Path.of(".");
        Properties inputs = new Properties();
        try (Reader reader = Files.newBufferedReader(work.resolve("input.properties"))) {
            inputs.load(reader);
        }
        try {
            switch (inputs.getProperty("operation")) {
                case "plate-solve":
                    solvePlate(work, inputs);
                    break;
                case "plate-read":
                    Model plate = load(work);
                    writePlate(work, plate);
                    break;
                default:
                    throw new IllegalArgumentException("Unknown MSDesign COMSOL operation.");
            }
        } finally {
            if (Arrays.asList(ModelUtil.tags()).contains(TAG)) {
                ModelUtil.remove(TAG);
            }
        }
        log("MSDESIGN_COMSOL_COMPLETE");
    }

    private static void log(String message) {
        System.out.println(message);
        System.out.flush();
    }

    private static void elapsed(String stage, long start) {
        log("MSDESIGN_COMSOL_" + stage + "_NS=" + (System.nanoTime() - start));
    }

    private static Model load(Path work) throws IOException {
        long start = System.nanoTime();
        Model model = ModelUtil.loadCopy(TAG, work.resolve("input.mph").toString());
        elapsed("LOAD", start);
        return model;
    }

    private static void solvePlate(Path work, Properties inputs) throws IOException {
        long start = System.nanoTime();
        Model model = ModelUtil.create(TAG);
        model.component().create(COMPONENT, true);
        ModelNode component = model.component(COMPONENT);
        component.geom().create(GEOMETRY, 3);
        component.geom(GEOMETRY).lengthUnit("m");
        model.param().set("gap", inputs.getProperty("gap_m") + "[m]");
        model.param().set("plateWidth", inputs.getProperty("width_m") + "[m]");
        model.param().set("leftVoltage", inputs.getProperty("left_v") + "[V]");
        model.param().set("rightVoltage", inputs.getProperty("right_v") + "[V]");
        component.geom(GEOMETRY).create("box1", "Block");
        component.geom(GEOMETRY).feature("box1").set("size", new String[]{"gap", "plateWidth", "plateWidth"});
        component.geom(GEOMETRY).run();

        component.physics().create("es", "Electrostatics", GEOMETRY);
        // The native Free Space domain supplies vacuum permittivity.
        selectPlate(component, "leftFace", "-gap*1e-5", "gap*1e-5");
        selectPlate(component, "rightFace", "gap*(1-1e-5)", "gap*(1+1e-5)");
        addPotential(component, "left", "leftFace", "leftVoltage");
        addPotential(component, "right", "rightFace", "rightVoltage");

        component.mesh().create("mesh1");
        component.mesh("mesh1").autoMeshSize(Integer.parseInt(inputs.getProperty("mesh_level")));
        component.mesh("mesh1").run();
        model.study().create("std1");
        model.study("std1").create("stat", "Stationary");
        model.study("std1").createAutoSequences("sol");
        model.sol("sol1").feature("s1").feature("fc1").set("linsolver", "dDef");
        log("MSDESIGN_COMSOL_LINEAR_SOLVER=Direct");
        elapsed("PREPARE", start);

        start = System.nanoTime();
        log("MSDESIGN_COMSOL_SOLVE_START");
        model.sol("sol1").runAll(true);
        elapsed("SOLVE", start);
        start = System.nanoTime();
        model.save(work.resolve("plate.mph").toString());
        elapsed("MODEL_WRITE", start);
        writePlate(work, model);
    }

    private static void selectPlate(ModelNode component, String tag, String min, String max) {
        component.selection().create(tag, "Box");
        component.selection(tag).geom(GEOMETRY, 2);
        component.selection(tag).set("entitydim", 2);
        component.selection(tag).set("condition", "inside");
        component.selection(tag).set("xmin", min);
        component.selection(tag).set("xmax", max);
        if (component.selection(tag).entities(2).length != 1) {
            throw new IllegalStateException("Expected one boundary in " + tag);
        }
    }

    private static void addPotential(ModelNode component, String tag, String selection, String voltage) {
        component.physics("es").create(tag, "ElectricPotential", 2);
        component.physics("es").feature(tag).selection().named(selection);
        component.physics("es").feature(tag).set("V0", voltage);
    }

    private static int plateFace(ModelNode component, String tag) {
        var node = component.physics("es").feature(tag);
        int[] faces = node.selection().entities(2);
        if (!node.isActive() || !node.getString("V0").equals(tag + "Voltage") || faces.length != 1
                || !Arrays.equals(faces, component.selection(tag + "Face").entities(2)))
            throw new IllegalStateException("Mismatch in native voltage or selection " + tag);
        return faces[0];
    }

    private static void writePlate(Path work, Model model) throws IOException {
        long start = System.nanoTime();
        ModelNode component = model.component(COMPONENT);
        double length = model.param().evaluate("gap");
        double width = model.param().evaluate("plateWidth");
        double[][] points = {
            {length * 0.2, length * 0.5, length * 0.8},
            {width * 0.3, width * 0.5, width * 0.7},
            {width * 0.7, width * 0.5, width * 0.3}
        };
        NumericalFeature interpolation = model.result().numerical().create("msdInterp", "Interp");
        interpolation.set("data", "dset1");
        interpolation.set("coord", points);
        interpolation.set("expr", new String[]{"V", "es.Ex", "es.Ey", "es.Ez"});
        interpolation.set("unit", new String[]{"V", "V/m", "V/m", "V/m"});
        double[][][] data = interpolation.getData();
        double[] bounds = component.geom(GEOMETRY).getBoundingBox();
        int left = plateFace(component, "left");
        int right = plateFace(component, "right");
        int elements = component.mesh("mesh1").getNumElem("tet");
        elapsed("EXTRACT", start);
        start = System.nanoTime();
        try (BufferedWriter writer = Files.newBufferedWriter(work.resolve("plate.csv"), StandardCharsets.UTF_8)) {
            writer.write("x_m,y_m,z_m,potential_v,ex_v_m,ey_v_m,ez_v_m\n");
            for (int i = 0; i < points[0].length; i++) {
                writer.write(points[0][i] + "," + points[1][i] + "," + points[2][i] + ","
                    + data[0][0][i] + "," + data[1][0][i] + "," + data[2][0][i] + "," + data[3][0][i] + "\n");
            }
        }
        try (BufferedWriter writer = Files.newBufferedWriter(work.resolve("plate-info.csv"), StandardCharsets.UTF_8)) {
            writer.write("length_unit,xmin,xmax,ymin,ymax,zmin,zmax,left_face,right_face,tetrahedra,mesh_level,left_v,right_v\n");
            writer.write(component.geom(GEOMETRY).lengthUnit() + ",");
            for (double bound : bounds) {
                writer.write(bound + ",");
            }
            writer.write(left + "," + right + "," + elements + "," + (int) component.mesh("mesh1").autoMeshSize() + ","
                + model.param().evaluate("leftVoltage") + "," + model.param().evaluate("rightVoltage") + "\n");
        }
        elapsed("EXTRACT_WRITE", start);
    }
}
