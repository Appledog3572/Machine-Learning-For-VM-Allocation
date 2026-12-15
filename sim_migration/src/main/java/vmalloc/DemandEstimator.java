package vmalloc;

import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/**
 * Source of CPU-demand estimates used at placement time.
 * Contract: {@code estimate(vm, t)} may only use information available up to slot t-1.
 */
public interface DemandEstimator {
    String name();

    /** Estimated total demand (MIPS, all cores) of {@code vmId} in slot {@code targetSlot}. */
    double estimate(String vmId, int targetSlot);

    /** "Carry the previous slot forward": reads only workload slot t-1. */
    final class PreviousSlot implements DemandEstimator {
        private final Trace trace;
        public PreviousSlot(Trace trace) { this.trace = trace; }
        @Override public String name() { return "previous-slot"; }
        @Override public double estimate(String vmId, int t) { return trace.actualMips(vmId, t - 1); }
    }

    /** Another estimator times a constant, e.g. "prev*1.3" = previous slot x 1.3 (fixed headroom). */
    final class Scaled implements DemandEstimator {
        private final DemandEstimator base;
        private final double k;
        public Scaled(DemandEstimator base, double k) { this.base = base; this.k = k; }
        @Override public String name() { return base.name() + "*" + k; }
        @Override public double estimate(String vmId, int t) { return base.estimate(vmId, t) * k; }
    }

    /**
     * Estimator from a command-line spec: "prev", "prev*&lt;k&gt;" (previous slot times k), or a path to a prediction
     * CSV (vm_id,target_time_slot,predicted_cpu_mips).
     */
    static DemandEstimator parse(String spec, Trace trace) throws IOException {
        if (spec.equals("prev")) return new PreviousSlot(trace);
        if (spec.startsWith("prev*")) return new Scaled(new PreviousSlot(trace), Double.parseDouble(spec.substring(5)));
        return new PredictionCsv(Path.of(spec));
    }

    /** Predictions from C: CSV with columns vm_id,target_time_slot,predicted_cpu_mips. */
    final class PredictionCsv implements DemandEstimator {
        private final Map<String, Double> table = new HashMap<>();
        public PredictionCsv(Path csv) throws IOException {
            for (String[] r : Trace.rows(csv, 3))
                table.put(r[0] + "#" + Integer.parseInt(r[1]), Double.parseDouble(r[2]));
        }
        @Override public String name() { return "prediction-csv"; }
        @Override public double estimate(String vmId, int t) {
            Double v = table.get(vmId + "#" + t);
            if (v == null) throw new IllegalStateException("prediction CSV has no row for " + vmId + " target slot " + t);
            return v;
        }
    }
}
