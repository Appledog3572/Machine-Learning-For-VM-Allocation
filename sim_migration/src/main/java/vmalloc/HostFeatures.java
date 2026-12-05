package vmalloc;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The 22 host features of ml_prediction/host_ml.py (Ctx.feats), from the actual load of the host's VMs in the
 * 12 slots before slot s (history only, nothing from slot s itself). Computed in double the way numpy does
 * (pairwise sums for 1-D reductions, row-by-row sums across VMs) and returned as float32, which is what the
 * classifier receives in Python.
 */
public final class HostFeatures {
    public static final String[] NAMES = {"agg_last", "agg_mean", "agg_max", "agg_min", "agg_std", "agg_max3", "delta1",
            "slope3", "slope12", "headroom", "sum_vm_max", "sum_vm_p75", "peak_gap", "max_vm_rise", "frac_rising",
            "max_vm_share", "vm_util_last", "frac_hot_vms", "n_vms", "pe_frac", "frac_new", "mean_corr"};
    private static final int W = 12;
    private static final double THR = Policies.THRESHOLD;

    private final Trace trace;
    private final Map<String, Trace.VmSpec> vms = new HashMap<>();
    private final int s0; // first slot of workload.csv (Python: wl.time_slot.min())

    public HostFeatures(Trace trace) {
        this.trace = trace;
        int first = Integer.MAX_VALUE;
        for (Trace.VmSpec v : trace.vms()) {
            vms.put(v.id(), v);
            var series = trace.series(v.id());
            if (!series.isEmpty()) first = Math.min(first, series.firstKey());
        }
        this.s0 = first;
    }

    /** Features of a host holding {@code members} (in resident order) at slot {@code s}. */
    public float[] compute(List<String> members, int s, double cap, int hostPes) {
        int n = members.size();
        if (n == 0) throw new IllegalArgumentException("no members");
        if (s - W < s0) throw new IllegalStateException("slot " + s + " has less than 12 slots of history");
        double[][] h = new double[n][W];
        double[] vcap = new double[n];
        int pesSum = 0, fresh = 0;
        for (int i = 0; i < n; i++) {
            Trace.VmSpec v = vms.get(members.get(i));
            var series = trace.series(v.id());
            for (int j = 0; j < W; j++) h[i][j] = series.getOrDefault(s - W + j, 0.0); // missing rows are 0, as in Ctx.X
            vcap[i] = v.capacityMips();
            pesSum += v.pes();
            if (v.startSlot() >= s - 5) fresh++;
        }
        double[] agg = new double[W];
        for (int j = 0; j < W; j++) {
            double acc = h[0][j];
            for (int i = 1; i < n; i++) acc += h[i][j];
            agg[j] = acc / cap;
        }
        double last = agg[W - 1];
        double mean = pairwiseSum(agg) / W;
        double[] dev = new double[W];
        for (int j = 0; j < W; j++) dev[j] = (agg[j] - mean) * (agg[j] - mean);
        double std = Math.sqrt(pairwiseSum(dev) / W);
        double slope12 = 0;
        for (int j = 0; j < W; j++) slope12 += (j - 5.5) * agg[j];
        slope12 /= 143.0; // sum((j - 5.5)^2) for j = 0..11

        double[] vmax = new double[n], p75 = new double[n], lastVm = new double[n];
        double maxRise = Double.NEGATIVE_INFINITY, maxLast = Double.NEGATIVE_INFINITY;
        int rising = 0, hot = 0;
        for (int i = 0; i < n; i++) {
            double m = h[i][0];
            for (int j = 1; j < W; j++) m = Math.max(m, h[i][j]);
            vmax[i] = m;
            double[] sorted = h[i].clone();
            Arrays.sort(sorted);
            p75[i] = sorted[8] + (sorted[9] - sorted[8]) * 0.25; // numpy percentile 75, linear: index 8.25
            lastVm[i] = h[i][W - 1];
            maxRise = Math.max(maxRise, (h[i][W - 1] - h[i][W - 4]) / cap);
            if (h[i][W - 1] > h[i][W - 3]) rising++;
            maxLast = Math.max(maxLast, h[i][W - 1]);
            if (h[i][W - 1] / vcap[i] > THR) hot++;
        }
        double sm = pairwiseSum(vmax) / cap;
        double[] f = new double[22];
        f[0] = last;
        f[1] = mean;
        f[2] = max(agg, 0, W);
        f[3] = min(agg);
        f[4] = std;
        f[5] = max(agg, W - 3, W);
        f[6] = last - agg[W - 2];
        f[7] = (agg[W - 1] - agg[W - 3]) / 2;
        f[8] = slope12;
        f[9] = THR - last;
        f[10] = sm;
        f[11] = pairwiseSum(p75) / cap;
        f[12] = sm - last;
        f[13] = maxRise;
        f[14] = (double) rising / n;
        f[15] = maxLast / cap;
        f[16] = pairwiseSum(lastVm) / pairwiseSum(vcap);
        f[17] = (double) hot / n;
        f[18] = n;
        f[19] = (double) pesSum / hostPes;
        f[20] = (double) fresh / n;
        f[21] = meanCorrelation(h);
        float[] out = new float[22];
        for (int i = 0; i < 22; i++) out[i] = (float) f[i];
        return out;
    }

    /** Mean pairwise Pearson correlation over VMs whose history is not constant (std &gt; 1e-9); 0 if fewer than 2. */
    private static double meanCorrelation(double[][] h) {
        int n = h.length;
        double[][] c = new double[n][];
        int k = 0;
        for (double[] row : h) {
            double mean = pairwiseSum(row) / W;
            double[] d = new double[W];
            double[] sq = new double[W];
            for (int j = 0; j < W; j++) { d[j] = row[j] - mean; sq[j] = d[j] * d[j]; }
            if (Math.sqrt(pairwiseSum(sq) / W) > 1e-9) c[k++] = d;
        }
        if (k < 2) return 0.0;
        double[] ss = new double[k];
        for (int i = 0; i < k; i++) ss[i] = dot(c[i], c[i]) * (1.0 / (W - 1));
        double[] pairs = new double[k * (k - 1) / 2];
        int p = 0;
        for (int i = 0; i < k; i++)
            for (int j = i + 1; j < k; j++) {
                double r = dot(c[i], c[j]) * (1.0 / (W - 1));
                r = r / Math.sqrt(ss[i]) / Math.sqrt(ss[j]);
                pairs[p++] = Math.max(-1.0, Math.min(1.0, r));
            }
        return pairwiseSum(pairs) / pairs.length;
    }

    private static double dot(double[] a, double[] b) {
        double acc = 0;
        for (int i = 0; i < a.length; i++) acc += a[i] * b[i];
        return acc;
    }

    private static double max(double[] a, int from, int to) {
        double m = a[from];
        for (int i = from + 1; i < to; i++) m = Math.max(m, a[i]);
        return m;
    }

    private static double min(double[] a) {
        double m = a[0];
        for (int i = 1; i < a.length; i++) m = Math.min(m, a[i]);
        return m;
    }

    /** numpy's pairwise summation (blocks of 8 accumulators; plain loop below 8 elements). */
    static double pairwiseSum(double[] a) {
        return pairwise(a, 0, a.length);
    }

    private static double pairwise(double[] a, int off, int n) {
        if (n < 8) {
            double res = 0.0;
            for (int i = 0; i < n; i++) res += a[off + i];
            return res;
        }
        if (n <= 128) {
            double[] r = new double[8];
            for (int j = 0; j < 8; j++) r[j] = a[off + j];
            int i;
            for (i = 8; i < n - (n % 8); i += 8)
                for (int j = 0; j < 8; j++) r[j] += a[off + i + j];
            double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for (; i < n; i++) res += a[off + i];
            return res;
        }
        int n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise(a, off, n2) + pairwise(a, off + n2, n - n2);
    }
}
