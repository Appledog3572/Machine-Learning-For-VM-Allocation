package vmalloc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.cloudsimplus.allocationpolicies.VmAllocationPolicyAbstract;
import org.cloudsimplus.brokers.DatacenterBroker;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import vmalloc.PlacementPolicy.HostView;

/**
 * Builds the CloudSim Plus scenario from a {@link Trace} and runs it with one {@link PlacementPolicy}.
 * Simulation time 0 = slot 0; VM arrival = start_slot * 300 s, release = end_slot * 300 s.
 */
public final class Simulator {
    /** Outcome of one VM arrival. hostId is null when the VM could not be placed. */
    public record Placement(String vmId, int slot, double simTime, String hostId, double estimatedMips,
                            List<Candidate> candidates) { }

    /** A feasible host considered at placement time. estimatedLoadMips is NaN for policies without an estimator. */
    public record Candidate(String hostId, double reservedMips, double estimatedLoadMips) { }

    public record Event(double time, String event, String vmId, String hostId) { }

    public record Result(String policy, Trace trace, List<Placement> placements, List<Event> events,
                         List<SlotUtilizationModel.Sample> utilization) { }

    private static final long HOST_BW = 100_000, HOST_STORAGE = 10_000_000, VM_BW = 1_000, VM_STORAGE = 10_000;

    static final class TraceHost extends HostSimple {
        final Trace.HostSpec spec;
        TraceHost(Trace.HostSpec spec) {
            super(spec.ramMib(), HOST_BW, HOST_STORAGE, pes(spec));
            this.spec = spec;
        }
        private static List<Pe> pes(Trace.HostSpec s) {
            List<Pe> l = new ArrayList<>();
            for (int i = 0; i < s.pes(); i++) l.add(new PeSimple(s.mipsPerPe()));
            return l;
        }
    }

    static final class TraceVm extends VmSimple {
        final Trace.VmSpec spec;
        TraceVm(Trace.VmSpec spec) {
            super(spec.mipsPerPe(), spec.pes());
            this.spec = spec;
            setRam(spec.ramMib()).setBw(VM_BW).setSize(VM_STORAGE);
        }
    }

    /** Adapts a {@link PlacementPolicy} to CloudSim Plus' allocation-policy hook. */
    static final class Bridge extends VmAllocationPolicyAbstract {
        private final PlacementPolicy policy;
        final Map<String, Double> estimates = new HashMap<>();
        final Map<String, List<Candidate>> candidates = new HashMap<>();

        Bridge(PlacementPolicy policy) {
            this.policy = policy;
        }

        @Override
        protected Optional<Host> defaultFindHostForVm(Vm v) {
            TraceVm vm = (TraceVm) v;
            int slot = (int) Math.floor(vm.getSimulation().clock() / Trace.SLOT_SECONDS + 1e-9);
            List<Host> all = getHostList();
            List<HostView> views = new ArrayList<>();
            Map<HostView, Host> byView = new HashMap<>();
            for (Host h : all) {
                if (!h.isSuitableForVm(vm)) continue; // shared capacity check (PEs, MIPS, RAM, BW, storage)
                List<Trace.VmSpec> residents = new ArrayList<>();
                double reserved = 0;
                for (Vm r : h.<Vm>getVmList()) {
                    residents.add(((TraceVm) r).spec);
                    reserved += ((TraceVm) r).spec.capacityMips();
                }
                HostView view = new HostView(((TraceHost) h).spec, reserved, h.getRam().getAvailableResource(), residents);
                views.add(view);
                byView.put(view, h);
            }
            DemandEstimator est = policy.estimator();
            double mine = est == null ? Double.NaN : est.estimate(vm.spec.id(), slot);
            estimates.put(vm.spec.id(), mine);
            List<Candidate> cands = new ArrayList<>();
            for (HostView hv : views) {
                double load = mine;
                if (est != null) for (Trace.VmSpec res : hv.residents()) load += est.estimate(res.id(), slot);
                cands.add(new Candidate(hv.id(), hv.reservedMips(), load)); // load after placement, as estimated
            }
            candidates.put(vm.spec.id(), cands);
            return policy.choose(new PlacementPolicy.Request(vm.spec, slot, views)).map(byView::get);
        }
    }

    public static Result run(Trace trace, PlacementPolicy policy) {
        CloudSimPlus sim = new CloudSimPlus(0.001); // min gap between events; keeps events within 1 ms of slot edges
        List<Host> hosts = new ArrayList<>();
        for (Trace.HostSpec hs : trace.hosts()) hosts.add(new TraceHost(hs));
        Bridge bridge = new Bridge(policy);
        Datacenter dc = new DatacenterSimple(sim, hosts, bridge);
        dc.setSchedulingInterval(Trace.SLOT_SECONDS); // CPU model is re-read every slot
        DatacenterBroker broker = new DatacenterBrokerSimple(sim);

        List<Event> events = new ArrayList<>();
        List<SlotUtilizationModel.Sample> utilization = new ArrayList<>();
        Map<String, Placement> placed = new LinkedHashMap<>();

        List<Vm> vms = new ArrayList<>();
        List<Cloudlet> cloudlets = new ArrayList<>();
        // Stable arrival order: by start_slot, then vms.csv order (e.g. vm01..vm05 in the Azure case).
        List<Trace.VmSpec> ordered = new ArrayList<>(trace.vms());
        ordered.sort((a, b) -> Integer.compare(a.startSlot(), b.startSlot())); // stable sort keeps file order
        for (Trace.VmSpec s : ordered) {
            TraceVm vm = new TraceVm(s);
            double arrival = (double) s.startSlot() * Trace.SLOT_SECONDS;
            double lifetime = (double) (s.endSlot() - s.startSlot()) * Trace.SLOT_SECONDS;
            vm.setSubmissionDelay(arrival);
            vm.setLifeTime(lifetime);
            vm.addOnHostAllocationListener(i -> {
                String hid = ((TraceHost) i.getHost()).spec.id();
                placed.put(s.id(), new Placement(s.id(), s.startSlot(), i.getTime(), hid,
                        bridge.estimates.getOrDefault(s.id(), Double.NaN),
                        bridge.candidates.getOrDefault(s.id(), List.of())));
                events.add(new Event(i.getTime(), "placed", s.id(), hid));
            });
            vm.addOnHostDeallocationListener(i ->
                    events.add(new Event(i.getTime(), "released", s.id(), ((TraceHost) i.getHost()).spec.id())));
            vm.addOnCreationFailureListener(i -> {
                placed.putIfAbsent(s.id(), new Placement(s.id(), s.startSlot(), i.getTime(), null,
                        bridge.estimates.getOrDefault(s.id(), Double.NaN),
                        bridge.candidates.getOrDefault(s.id(), List.of())));
                events.add(new Event(i.getTime(), "rejected", s.id(), ""));
            });
            vms.add(vm);

            // Length is far larger than the lifetime so the Cloudlet never finishes by itself;
            // the lifetime (end_slot) ends it and the broker then destroys the idle VM.
            long length = (long) (s.capacityMips() * lifetime * 100);
            Cloudlet c = new CloudletSimple(length, s.pes());
            c.setVm(vm);
            c.setUtilizationModelCpu(new SlotUtilizationModel(trace, s, utilization));
            c.setLifeTime(lifetime);
            c.addOnStartListener(i -> c.getUtilizationOfCpu(i.getTime())); // first read: the arrival slot
            cloudlets.add(c);
        }
        broker.submitVmList(vms);
        broker.submitCloudletList(cloudlets);
        int lastEnd = trace.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);
        // Probe: at every clock tick read each running VM's CPU load through its Cloudlet's model, so the
        // first read of a slot is logged at the slot boundary (CloudSim itself only reads at the next update).
        sim.addOnClockTickListener(info -> {
            for (Vm v : broker.<Vm>getVmExecList()) v.getCpuPercentUtilization(info.getTime());
        });
        sim.terminateAt((lastEnd + 2.0) * Trace.SLOT_SECONDS);
        sim.start();

        events.sort((a, b) -> Double.compare(a.time(), b.time()));
        return new Result(policy.name(), trace, new ArrayList<>(placed.values()), events, utilization);
    }
}
