import com.comsol.model.Model;
import com.comsol.model.ModelNode;
import com.comsol.model.NumericalFeature;
import com.comsol.model.util.ModelUtil;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.zip.ZipFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;

public final class ModelRun {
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
                case "particle-read":
                    Model particle = load(work);
                    writeParticles(work, particle, inputs);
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
        component.material().create("mat1", "Common");
        component.material("mat1").propertyGroup("def").set(
            "relpermittivity", new String[]{"1", "0", "0", "0", "1", "0", "0", "0", "1"}
        );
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

    private static void writeParticles(Path work, Model model, Properties inputs) throws IOException {
        String solution = inputs.getProperty("solution");
        String dataset = inputs.getProperty("dataset");
        if (!"Particle".equals(model.result().dataset(dataset).getType())) {
            throw new IllegalArgumentException("Expected a Particle dataset.");
        }
        if (!solution.equals(model.result().dataset(dataset).getString("solution"))) {
            throw new IllegalArgumentException("Particle dataset does not refer to the specified solution.");
        }
        double[] times = model.sol(solution).getPVals();
        if (times.length == 0) {
            throw new IllegalStateException("No stored solution times.");
        }
        for (int i = 0; i < times.length; i++) {
            if (!Double.isFinite(times[i]) || (i > 0 && times[i] <= times[i - 1])) {
                throw new IllegalStateException("Stored solution times must increase strictly.");
            }
        }

        // A fixed cohort in a 3-D time-dependent particle solution. Xmesh uses
        // zero-based indices, while getUBlock uses inclusive one-based endpoints.
        var solver = model.sol(solution);
        var mesh = solver.xmeshInfo();
        String field = "comp1.q" + inputs.getProperty("physics_id");
        int fieldIndex = Arrays.asList(mesh.fieldNames()).indexOf(field);
        if (fieldIndex < 0) throw new IllegalArgumentException("Missing particle field " + field);
        var dofs = mesh.dofs();
        String[] names = dofs.dofNames();
        int[] index = dofs.nameInds();
        int first = 0;
        while (first < index.length && !names[index[first]].equals("comp1.qx")) first++;
        int length = mesh.fieldNDofs()[fieldIndex];
        if (length <= 0 || length % 3 != 0 || first + length > index.length)
            throw new IllegalArgumentException("Expected 3-D particle triples");
        for (int j = 0; j < length; j++) {
            if (!names[index[first+j]].equals("comp1.q" + "xyz".charAt(j%3)))
                throw new IllegalArgumentException("Particle unknowns are not interleaved XYZ");
        }
        int particles = length / 3;
        int window = Integer.parseInt(inputs.getProperty("window"));
        long extractNs = 0L, writeNs = 0L;
        int block = Integer.parseInt(inputs.getProperty("block_frames", "0"));
        try (ZipFile archive = block == 0 ? null : new ZipFile(work.resolve("input.mph").toFile());
             BufferedWriter writer = Files.newBufferedWriter(work.resolve("particles.csv"), StandardCharsets.UTF_8)) {
            writer.write("window,solution_index,time_s,slot,particle_id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s\n");
            double[] lastQ = null, lastV = null;
            for (int base=0, number=0; base<times.length; base+=window, number++) {
                int begin = Math.max(0,base-1);
                int end = Math.min(times.length,base+window);
                long start = System.nanoTime();
                double[][] q = new double[end-begin][], v = new double[end-begin][];
                if (archive != null) {
                    // Explicit 6.4 fixed-cohort layout only. Check both ends of every
                    // block against COMSOL before emitting any of its rows.
                    byte[] bytes;
                    try (var stream = archive.getInputStream(archive.getEntry("solutionblock"+(number+2)+".mphbin"))) {
                        bytes = stream.readAllBytes();
                    }
                    var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
                    int frames = end-base;
                    // Version 31, optional UTF-32 object label, one five-byte flag per frame.
                    int labelBytes = 4*buffer.getInt(12);
                    if (buffer.getInt(104+labelBytes)!=31 || buffer.getInt(121+labelBytes)!=frames)
                        throw new IOException("Unexpected SolutionBlock header");
                    buffer.position(125+labelBytes+5*frames);
                    for (double[][] values : new double[][][]{q,v}) {
                        if (buffer.getInt()!=frames) throw new IOException("Unexpected block size");
                        for (int i=base; i<end; i++) {
                            if (buffer.get()!=1 || buffer.getInt()!=length) throw new IOException("Unexpected particle layout");
                            double[] row = new double[length];
                            for (int j=0; j<length; j++) row[j]=buffer.getDouble();
                            values[i-begin]=row;
                        }
                    }
                    for (int i : new int[]{base, end-1}) {
                        if (!Arrays.equals(q[i-begin],solver.getUBlock(i+1,first+1,first+length))
                            || !Arrays.equals(v[i-begin],solver.getUDotBlock(i+1,first+1,first+length)))
                            throw new IOException("Stored block disagrees with COMSOL at " + (i+1));
                    }
                    if (base>0) { q[0]=lastQ; v[0]=lastV; }
                    lastQ=q[q.length-1];
                    lastV=v[v.length-1];
                } else for (int i=begin; i<end; i++) {
                    q[i-begin] = solver.getUBlock(i+1,first+1,first+length);
                    v[i-begin] = solver.getUDotBlock(i+1,first+1,first+length);
                }
                extractNs += System.nanoTime()-start;
                start = System.nanoTime();
                for (int i=begin; i<end; i++) {
                    String prefix = number + "," + (i+1) + "," + times[i] + ",";
                    double[] pos = q[i-begin], vel = v[i-begin];
                    for (int slot=0; slot<particles; slot++) {
                        int j = 3*slot;
                        // Release order is verified against the independent source file.
                        writer.write(prefix + slot + "," + (slot+1) + "," + pos[j] + "," + pos[j+1] + ","
                            + pos[j+2] + "," + vel[j] + "," + vel[j+1] + "," + vel[j+2] + "\n");
                    }
                }
                writer.flush();
                writeNs += System.nanoTime()-start;
                if (number % 10 == 0) log("MSDESIGN_COMSOL_STORED_TIMES=" + end);
            }
        }
        Files.writeString(work.resolve("particles-info.csv"), "time_rows,particle_slots,window_samples\n"
            + times.length + "," + particles + "," + window + "\n", StandardCharsets.UTF_8);
        log("MSDESIGN_COMSOL_EXTRACT_NS=" + extractNs);
        log("MSDESIGN_COMSOL_WRITE_NS=" + writeNs);
    }
}
