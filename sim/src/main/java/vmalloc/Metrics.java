package vmalloc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import vmalloc.Simulator.Placement;

/**
 * Project metrics, computed from placements and the actual workload (never from predictions):
 * high-load ratio = (host, slot) pairs with actual demand > 85% of capacity / all (host, slot) pairs;
 * avg hosts in use = mean over slots of hosts holding at least one VM; failure rate = rejected / arrivals.
 * The slot range is [min start_slot, max end_slot).
 */
public record Metrics(int vms, int rejected, List<HostSlot> hostSlots, int highLoadSlots, double avgHostsInUse) {
    public record HostSlot(String hostId, int slot, double demandMips, double capacityMips, int vmCount, boolean highLoad) { }

    public double failureRate() { return vms == 0 ? 0 : (double) rejected / vms; }
    public double highLoadRatio() { return hostSlots.isEmpty() ? 0 : (double) highLoadSlots / hostSlots.size(); }

    public static Metrics compute(Simulator.Result r) {
        Trace t = r.trace();
        Map<String, String> hostOf = new HashMap<>();
        int rejected = 0;
        for (Placement p : r.placements()) {
            if (p.hostId() == null) rejected++; else hostOf.put(p.vmId(), p.hostId());
        }
        int first = t.vms().stream().mapToInt(Trace.VmSpec::startSlot).min().orElse(0);
        int last = t.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);
        List<HostSlot> out = new ArrayList<>();
        long inUse = 0;
        int slots = Math.max(0, last - first);
        for (int s = first; s < last; s++) {
            for (Trace.HostSpec h : t.hosts()) {
                double demand = 0;
                int n = 0;
                for (Trace.VmSpec v : t.vms())
                    if (h.id().equals(hostOf.get(v.id())) && v.startSlot() <= s && s < v.endSlot()) {
                        demand += t.actualMips(v.id(), s);
                        n++;
                    }
                if (n > 0) inUse++;
                out.add(new HostSlot(h.id(), s, demand, h.capacityMips(), n, demand > Policies.THRESHOLD * h.capacityMips()));
            }
        }
        int high = (int) out.stream().filter(HostSlot::highLoad).count();
        return new Metrics(t.vms().size(), rejected, out, high, slots == 0 ? 0 : (double) inUse / slots);
    }
}
