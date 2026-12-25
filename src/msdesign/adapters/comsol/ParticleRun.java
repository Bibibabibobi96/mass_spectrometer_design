import com.comsol.model.Model;
import com.comsol.model.NumericalFeature;
import com.comsol.model.util.ModelUtil;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.Reader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Properties;
import java.util.zip.ZipFile;

public final class ParticleRun {
    public static void main(String[] args) throws IOException {
        Path work = Path.of(".");
        Properties inputs = new Properties();
        try (Reader reader = Files.newBufferedReader(work.resolve("input.properties"))) {
            inputs.load(reader);
        }
        if (!"particle-read".equals(inputs.getProperty("operation")))
            throw new IllegalArgumentException("Expected a particle read");
        long start = System.nanoTime();
        Model model = ModelUtil.loadCopy("samples", inputs.getProperty("input_path", "input.mph"));
        System.out.println("MSDESIGN_COMSOL_LOAD_NS=" + (System.nanoTime() - start));
        writeParticles(work, model, inputs);
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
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

        int window = Integer.parseInt(inputs.getProperty("window"));
        int particles;
        try (BufferedWriter writer = Files.newBufferedWriter(work.resolve("particles.jsonl"), StandardCharsets.UTF_8)) {
            writer.write("[\"window\",\"solution_index\",\"time_s\",\"slot\",\"particle_id\","
                +"\"x_m\",\"y_m\",\"z_m\",\"vx_m_s\",\"vy_m_s\",\"vz_m_s\"]\n");
            particles = inputs.containsKey("block_frames")
                ? storedBlocks(Path.of(inputs.getProperty("input_path", "input.mph")), model, solution, inputs.getProperty("physics_id"), times, window, writer)
                : evaluate(model, dataset, inputs.getProperty("physics_id"), times, window, writer);
        }
        Files.writeString(work.resolve("particles-info.json"),
            "{\"time_rows\":"+times.length+",\"particle_slots\":"+particles+",\"window_samples\":"+window
            +",\"id_basis\":\""+(inputs.containsKey("block_frames") ? "release_slot" : "pidx")+"\"}\n");
    }

    private static void state(BufferedWriter writer, String prefix, int slot, String id,
                              double... values) throws IOException {
        writer.write("["+prefix+slot+","+id);
        for (double v : values) {
            if (Double.isInfinite(v)) throw new IOException("Infinite particle state");
            writer.write(","+(Double.isNaN(v) ? "null" : Double.toString(v)));
        }
        writer.write("]\n");
    }

    private static int evaluate(Model model, String dataset, String pt, double[] times,
                                int window, BufferedWriter writer) throws IOException {
        model.result().numerical().create("mssamples", "Particle");
        NumericalFeature ev = model.result().numerical("mssamples");
        ev.set("data", dataset);
        ev.set("innerinput", "manual");
        String[] expressions = {pt+".pidx", "qx/1[m]", "qy/1[m]", "qz/1[m]",
                                pt+".vx/1[m/s]", pt+".vy/1[m/s]", pt+".vz/1[m/s]"};
        int particles = 0;
        for (int base=0, number=0; base<times.length; base+=window, number++) {
            int begin = Math.max(0,base-1), end = Math.min(times.length,base+window);
            int[] frames = new int[end-begin];
            for (int i=0; i<frames.length; i++) frames[i] = begin+i+1;
            ev.set("solnum", frames);
            double[][][] data = new double[expressions.length][][];
            for (int j=0; j<expressions.length; j++) {
                ev.set("expr", expressions[j]);
                data[j] = ev.getReal();
                if (particles == 0) particles = data[j].length;
                if (particles == 0 || data[j].length != particles || data[j][0].length != frames.length)
                    throw new IllegalStateException("Particle population or times differ");
            }
            for (int i=0; i<frames.length; i++) {
                String prefix = number + "," + frames[i] + "," + times[begin+i] + ",";
                for (int slot=0; slot<particles; slot++) {
                    double id = data[0][slot][i];
                    if (!Double.isNaN(id) && (id < 1 || id >= (1L<<53) || id != (long)id))
                        throw new IllegalStateException("Invalid pidx");
                    state(writer, prefix, slot, Double.isNaN(id) ? "null" : Long.toString((long)id),
                        data[1][slot][i], data[2][slot][i], data[3][slot][i],
                        data[4][slot][i], data[5][slot][i], data[6][slot][i]);
                }
            }
        }
        return particles;
    }

    private static int storedBlocks(Path modelFile, Model model, String solution, String physics,
                                    double[] times, int window, BufferedWriter writer) throws IOException {
        // A fixed cohort in a 3-D time-dependent particle solution. Xmesh uses
        // zero-based indices, while getUBlock uses inclusive one-based endpoints.
        var solver = model.sol(solution);
        var mesh = solver.xmeshInfo();
        String field = "comp1.q" + physics;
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
        long extractNs = 0L, writeNs = 0L;
        try (ZipFile archive = new ZipFile(modelFile.toFile())) {
            double[] lastQ = null, lastV = null;
            for (int base=0, number=0; base<times.length; base+=window, number++) {
                int begin = Math.max(0,base-1);
                int end = Math.min(times.length,base+window);
                long start = System.nanoTime();
                double[][] q = new double[end-begin][], v = new double[end-begin][];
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
                extractNs += System.nanoTime()-start;
                start = System.nanoTime();
                for (int i=begin; i<end; i++) {
                    String prefix = number + "," + (i+1) + "," + times[i] + ",";
                    double[] pos = q[i-begin], vel = v[i-begin];
                    for (int slot=0; slot<particles; slot++) {
                        int j = 3*slot;
                        // Release order is verified against the independent source file.
                        state(writer, prefix, slot, Integer.toString(slot+1),
                            pos[j], pos[j+1], pos[j+2], vel[j], vel[j+1], vel[j+2]);
                    }
                }
                writer.flush();
                writeNs += System.nanoTime()-start;
                if (number % 10 == 0) System.out.println("MSDESIGN_COMSOL_STORED_TIMES=" + end);
            }
        }
        System.out.println("MSDESIGN_COMSOL_EXTRACT_NS=" + extractNs);
        System.out.println("MSDESIGN_COMSOL_WRITE_NS=" + writeNs);
        return particles;
    }
}
