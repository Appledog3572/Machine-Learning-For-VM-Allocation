package vmalloc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * The same slot loop without CloudSim: departures, arrivals (placed by the same {@link PlacementPolicy} code),
 * then {@link Migrator}, then the high-load count of the slot. Used as a fast cross-check of the CloudSim run
 * ({@link Simulator}) and of the Python study (ml_prediction/host_ml.py run()), which follows the same steps.
 */
public final class LogicSim {
    /**
     * @param highLoadSlots      (host, slot) pairs with actual demand &gt; 85%, demand summed in resident order
     *                           (the order Python uses)
     * @param highLoadFileOrder  the same count with demand summed in vms.csv order (the order {@link Metrics} uses);
     *                           differs only when a sum lands within rounding error of the 85% line
     */
    public record Result(String policy, int vms, int rejected, int hostSlots, int highLoadSlots, int highLoadFileOrder,
                         int migrations, double avgHostsInUse, List<Migrator.Move> moves, Map<String, String> placedOn) {
        public double highLoadRatio() { return hostSlots == 0 ? 0 : (double) highLoadSlots / hostSlots; }
    }

    private LogicSim() { }

    public static Result run(Trace trace, PlacementPolicy policy, Migrator.Config cfg) {
        Migrator mig = new Migrator(trace, cfg, policy.estimator());
        Map<String, Trace.VmSpec> spec = new HashMap<>();
        for (Trace.VmSpec v : trace.vms()) spec.put(v.id(), v);
        List<Trace.VmSpec> ordered = new ArrayList<>(trace.vms());
        ordered.sort((a, b) -> Integer.compare(a.startSlot(), b.startSlot())); // stable, as in Simulator
        Map<Integer, List<Trace.VmSpec>> arrivals = new HashMap<>();
        for (Trace.VmSpec v : ordered) arrivals.computeIfAbsent(v.startSlot(), x -> new ArrayList<>()).add(v);
        int first = trace.vms().stream().mapToInt(Trace.VmSpec::startSlot).min().orElse(0);
        int last = trace.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);

        int rejected = 0, hostSlots = 0, high = 0, highFile = 0;
        long used = 0;
        List<Migrator.Move> moves = new ArrayList<>();
        Map<String, String> placedOn = new LinkedHashMap<>();
        for (int s = first; s < last; s++) {
            mig.departures(s);
            for (Trace.VmSpec v : arrivals.getOrDefault(s, List.of())) {
                Map<String, List<String>> res = mig.residents();
                List<PlacementPolicy.HostView> views = new ArrayList<>();
                for (Trace.HostSpec h : trace.hosts()) {
                    if (mig.freePes(h.id()) < v.pes() || mig.freeRam(h.id()) < v.ramMib()) continue;
                    List<Trace.VmSpec> residents = new ArrayList<>();
                    double reserved = 0;
                    for (String r : res.get(h.id())) {
                        residents.add(spec.get(r));
                        reserved += spec.get(r).capacityMips();
                    }
                    views.add(new PlacementPolicy.HostView(h, reserved, mig.freeRam(h.id()), residents));
                }
                Optional<PlacementPolicy.HostView> c = policy.choose(new PlacementPolicy.Request(v, s, views));
                if (c.isEmpty()) {
                    rejected++;
                } else {
                    mig.place(v.id(), c.get().id());
                    placedOn.put(v.id(), c.get().id());
                }
            }
            moves.addAll(mig.decide(s));
            Map<String, List<String>> res = mig.residents();
            for (Trace.HostSpec h : trace.hosts()) {
                List<String> members = res.get(h.id());
                double d = 0, dFile = 0;
                for (String r : members) d += trace.actualMips(r, s);
                for (Trace.VmSpec v : trace.vms()) if (members.contains(v.id())) dFile += trace.actualMips(v.id(), s);
                double line = Policies.THRESHOLD * h.capacityMips();
                if (d > line) high++;
                if (dFile > line) highFile++;
                hostSlots++;
                if (!members.isEmpty()) used++;
            }
        }
        return new Result(policy.name(), trace.vms().size(), rejected, hostSlots, high, highFile, moves.size(),
                last > first ? (double) used / (last - first) : 0, moves, placedOn);
    }
}
