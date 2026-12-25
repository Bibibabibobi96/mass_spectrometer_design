import com.comsol.model.util.ModelUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/** Derive a new file without running any geometry, mesh or solution sequence. */
public final class ModelRun {
    public static void main(String[] args) throws Exception {
        Properties p = new Properties();
        try (var reader = Files.newBufferedReader(Path.of("input.properties"))) {
            p.load(reader);
        }
        boolean design = "design-copy".equals(p.getProperty("operation"));
        if (!design && !"model-copy".equals(p.getProperty("operation")))
            throw new IllegalArgumentException("Expected an explicit model delivery");
        long start = System.nanoTime();
        var model = ModelUtil.loadCopy("Delivery", p.getProperty("input_path", "input.mph"));
        System.out.println("MSDESIGN_COMSOL_LOAD_NS=" + (System.nanoTime()-start));
        model.excludeComputedDataInMph(design);
        if (model.excludeComputedDataInMph() != design)
            throw new IllegalStateException("Model saving preferences differ");
        start = System.nanoTime();
        model.save(design ? "design.mph" : "copy.mph", true);
        System.out.println("MSDESIGN_COMSOL_MODEL_WRITE_NS=" + (System.nanoTime()-start));
        System.out.println("MSDESIGN_COMSOL_COMPLETE");
    }
}
