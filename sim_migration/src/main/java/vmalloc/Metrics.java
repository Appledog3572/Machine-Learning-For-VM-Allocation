package vmalloc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import vmalloc.Simulator.Placement;

/**
 * Project metrics, computed from placements and the actual workload (never from predictions):
 * high-load ratio = (host, slot) pairs with actual demand > 85% of capacity / all (host, slot) pairs;
 * avg hosts in use = mean over slots of hosts holding at least one VM; failure rate = rejected / arrivals.
 * The slot range is [min start_slot, max end_slot).
 *
 * <p>With migration, a VM counts in slot s on the host it was on at mid-slot (s * 300 + 150 s): the host it was
 * placed on, or the target of its last migration finished by then. Without migration this is the placement host,
 * exactly as before.</p>
 */
public record Metrics(int vms, int rejected, List<HostSlot> hostSlots, int highLoadSlots, double avgHostsInUse,
                      int migrations) {
    public record HostSlot(String hostId, int slot, double demandMips, double capacityMips, int vmCount, boolean highLoad) { }

    public Metrics(int vms, int rejected, List<HostSlot> hostSlots, int highLoadSlots, double avgHostsInUse) {
        this(vms, rejected, hostSlots, highLoadSlots, avgHostsInUse, 0);
    }

    public double failureRate() { return vms == 0 ? 0 : (double) rejected / vms; }
    public double highLoadRatio() { return hostSlots.isEmpty() ? 0 : (double) highLoadSlots / hostSlots.size(); }

    public static Metrics compute(Simulator.Result r) {
        Trace t = r.trace();
        Map<String, String> hostOf = new HashMap<>();
        int rejected = 0;
        for (Placement p : r.placements()) {
            if (p.hostId() == null) rejected++; else hostOf.put(p.vmId(), p.hostId());
        }
        // Host timeline of VMs that migrated: time -> host from that time on.
        Map<String, TreeMap<Double, String>> moved = new HashMap<>();
        for (Simulator.Event e : r.events()) {
            if (!e.event().equals("migrated")) continue;
            moved.computeIfAbsent(e.vmId(), id -> {
                TreeMap<Double, String> m = new TreeMap<>();
                m.put(Double.NEGATIVE_INFINITY, hostOf.get(id));
                return m;
            }).put(e.time(), e.hostId());
        }
        int first = t.vms().stream().mapToInt(Trace.VmSpec::startSlot).min().orElse(0);
        int last = t.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);
        List<HostSlot> out = new ArrayList<>();
        long inUse = 0;
        int slots = Math.max(0, last - first);
        for (int s = first; s < last; s++) {
            double mid = s * (double) Trace.SLOT_SECONDS + Trace.SLOT_SECONDS / 2.0;
            for (Trace.HostSpec h : t.hosts()) {
                double demand = 0;
                int n = 0;
                for (Trace.VmSpec v : t.vms()) {
                    TreeMap<Double, String> m = moved.get(v.id());
                    String at = m == null ? hostOf.get(v.id()) : m.floorEntry(mid).getValue();
                    if (h.id().equals(at) && v.startSlot() <= s && s < v.endSlot()) {
                        demand += t.actualMips(v.id(), s);
                        n++;
                    }
                }
                if (n > 0) inUse++;
                out.add(new HostSlot(h.id(), s, demand, h.capacityMips(), n, demand > Policies.THRESHOLD * h.capacityMips()));
            }
        }
        int high = (int) out.stream().filter(HostSlot::highLoad).count();
        return new Metrics(t.vms().size(), rejected, out, high, slots == 0 ? 0 : (double) inUse / slots,
                r.migrations().size());
    }
}
