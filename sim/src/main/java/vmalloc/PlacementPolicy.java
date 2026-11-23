package vmalloc;

import java.util.List;
import java.util.Optional;

/**
 * Shared policy entry point. The simulator supplies feasible candidates (CloudSim's own capacity
 * check on PEs / RAM / BW / storage already applied); the policy only orders and selects.
 * Candidates arrive in fixed host order (hosts.csv order).
 */
public interface PlacementPolicy {
    String name();

    /** Estimator this policy uses, or null if it uses none. Used for logging the estimate. */
    default DemandEstimator estimator() { return null; }

    /** @return the chosen host, or empty to reject the VM. */
    Optional<HostView> choose(Request request);

    /** One host as seen by a policy. */
    record HostView(Trace.HostSpec spec, double reservedMips, long freeRamMib, List<Trace.VmSpec> residents) {
        public String id() { return spec.id(); }
        public double capacityMips() { return spec.capacityMips(); }
        /** Nominal capacity not yet reserved by resident VMs. */
        public double freeMips() { return capacityMips() - reservedMips; }
    }

    /** Placement request at time slot {@code slot} (= floor(clock / 300)). */
    record Request(Trace.VmSpec vm, int slot, List<HostView> candidates) { }
}
