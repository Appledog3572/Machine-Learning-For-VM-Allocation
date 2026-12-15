package vmalloc;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.GZIPInputStream;

/**
 * Host classifier of ml_prediction/host_ml.py: a random forest (scikit-learn) that gives
 * P(actual host load &gt; 85% in this slot) from the 22 {@link HostFeatures}. The trees are read from the text
 * export written by ml_prediction/cloudsim_migration_ref.py (export-model); predict() reproduces
 * RandomForestClassifier.predict_proba(X)[:, 1] bit for bit (same comparisons, same summation order).
 */
public final class HostClassifier {
    private final int[][] feature;
    private final double[][] threshold;
    private final int[][] left, right;
    private final double[][] p1;
    private final String[] featureNames;
    private final String source;

    private HostClassifier(List<int[]> f, List<double[]> t, List<int[]> l, List<int[]> r, List<double[]> p,
                           String[] names, String source) {
        this.feature = f.toArray(new int[0][]);
        this.threshold = t.toArray(new double[0][]);
        this.left = l.toArray(new int[0][]);
        this.right = r.toArray(new int[0][]);
        this.p1 = p.toArray(new double[0][]);
        this.featureNames = names;
        this.source = source;
    }

    public static HostClassifier load(Path file) throws IOException {
        try (InputStream raw = Files.newInputStream(file);
             InputStream in = file.toString().endsWith(".gz") ? new GZIPInputStream(raw) : raw;
             BufferedReader br = new BufferedReader(new InputStreamReader(in, StandardCharsets.US_ASCII))) {
            List<int[]> fs = new ArrayList<>(), ls = new ArrayList<>(), rs = new ArrayList<>();
            List<double[]> ts = new ArrayList<>(), ps = new ArrayList<>();
            String[] names = null;
            int expectTrees = -1;
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isEmpty() || line.startsWith("#")) continue;
                String[] a = line.trim().split("\\s+");
                switch (a[0]) {
                    case "features" -> {
                        int n = Integer.parseInt(a[1]);
                        names = new String[n];
                        System.arraycopy(a, 2, names, 0, n);
                    }
                    case "trees" -> expectTrees = Integer.parseInt(a[1]);
                    case "tree" -> {
                        int n = Integer.parseInt(a[1]);
                        int[] f = new int[n], l = new int[n], r = new int[n];
                        double[] t = new double[n], p = new double[n];
                        for (int i = 0; i < n; i++) {
                            String[] b = br.readLine().trim().split("\\s+");
                            f[i] = Integer.parseInt(b[0]);
                            t[i] = Double.parseDouble(b[1]);
                            l[i] = Integer.parseInt(b[2]);
                            r[i] = Integer.parseInt(b[3]);
                            p[i] = Double.parseDouble(b[4]);
                        }
                        fs.add(f); ts.add(t); ls.add(l); rs.add(r); ps.add(p);
                    }
                    default -> throw new IOException(file + ": unexpected line: " + line);
                }
            }
            if (names == null || !java.util.Arrays.equals(names, HostFeatures.NAMES))
                throw new IOException(file + ": feature list does not match HostFeatures.NAMES");
            if (expectTrees != fs.size()) throw new IOException(file + ": expected " + expectTrees + " trees, read " + fs.size());
            return new HostClassifier(fs, ts, ls, rs, ps, names, file.getFileName().toString());
        }
    }

    public int trees() { return feature.length; }

    public String name() { return source; }

    /** P(overload) for one feature row (float32, as in Python). */
    public double predict(float[] x) {
        if (x.length != featureNames.length) throw new IllegalArgumentException("expected " + featureNames.length + " features");
        double acc = 0.0;
        for (int t = 0; t < feature.length; t++) {
            int[] f = feature[t];
            double[] thr = threshold[t];
            int i = 0;
            while (f[i] >= 0) i = (double) x[f[i]] <= thr[i] ? left[t][i] : right[t][i];
            acc += p1[t][i];
        }
        return acc / feature.length;
    }
}
