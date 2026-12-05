package vmalloc;

import java.util.Optional;
import vmalloc.PlacementPolicy.HostView;
import vmalloc.PlacementPolicy.Request;

/**
 * Reference policies so the pipeline runs end to end. D owns the "real" versions; swap them in by
 * implementing {@link PlacementPolicy} and registering in {@link #byName}.
 */
public final class Policies {
    private Policies() { }

    public static final double THRESHOLD = 0.85;

    public static PlacementPolicy byName(String name, Trace trace, DemandEstimator mlEstimator) {
        return switch (name) {
            case "first-fit" -> new FirstFit();
            case "best-fit" -> new BestFit();
            case "load-prev" -> new EstimatedLoad("load-prev", new DemandEstimator.PreviousSlot(trace));
            case "load-ml" -> {
                if (mlEstimator == null) throw new IllegalArgumentException("policy load-ml needs --predictions <csv>");
                yield new EstimatedLoad("load-ml", mlEstimator);
            }
            default -> throw new IllegalArgumentException("unknown policy '" + name
                    + "' (first-fit | best-fit | load-prev | load-ml)");
        };
    }

    /** First host in fixed order that is feasible. */
    static final class FirstFit implements PlacementPolicy {
        @Override public String name() { return "first-fit"; }
        @Override public Optional<HostView> choose(Request r) { return r.candidates().stream().findFirst(); }
    }

    /** Traditional best fit: least nominal CPU left after placement; ties go to host order. */
    static final class BestFit implements PlacementPolicy {
        @Override public String name() { return "best-fit"; }
        @Override public Optional<HostView> choose(Request r) {
            HostView best = null;
            for (HostView h : r.candidates())
                if (best == null || h.freeMips() < best.freeMips()) best = h;
            return Optional.ofNullable(best);
        }
    }

    /**
     * Estimated-load rule: among candidates whose estimated load after placement is at most 85%,
     * take the one closest to 85%; if all exceed 85%, take the lowest; ties go to host order.
     */
    static final class EstimatedLoad implements PlacementPolicy {
        private final String name;
        private final DemandEstimator est;
        EstimatedLoad(String name, DemandEstimator est) { this.name = name; this.est = est; }
        @Override public String name() { return name; }
        @Override public DemandEstimator estimator() { return est; }
        @Override public Optional<HostView> choose(Request r) {
            double mine = est.estimate(r.vm().id(), r.slot());
            HostView bestUnder = null, lowest = null;
            double bestUnderRatio = -1, lowestRatio = Double.MAX_VALUE;
            for (HostView h : r.candidates()) {
                double load = mine;
                for (Trace.VmSpec res : h.residents()) load += est.estimate(res.id(), r.slot());
                double ratio = load / h.capacityMips();
                if (ratio <= THRESHOLD && ratio > bestUnderRatio) { bestUnder = h; bestUnderRatio = ratio; }
                if (ratio < lowestRatio) { lowest = h; lowestRatio = ratio; }
            }
            return Optional.ofNullable(bestUnder != null ? bestUnder : lowest);
        }
    }
}
