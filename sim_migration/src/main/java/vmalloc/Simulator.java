package vmalloc;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.cloudsimplus.allocationpolicies.VmAllocationPolicyAbstract;
import org.cloudsimplus.brokers.DatacenterBroker;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimEntity;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.core.events.SimEvent;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.hosts.HostSuitability;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.utilizationmodels.UtilizationModelFull;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import vmalloc.PlacementPolicy.HostView;

/**
 * Builds the CloudSim Plus scenario from a {@link Trace} and runs it with one {@link PlacementPolicy}.
 * Simulation time 0 = slot 0; VM arrival = start_slot * 300 s, release = end_slot * 300 s.
 *
 * <p>Optional VM migration ({@link #run(Trace, PlacementPolicy, Migrator.Config)}): once per slot, 1 s after the
 * slot boundary (after that slot's releases and arrivals), a controller entity asks {@link Migrator} which VMs to
 * move and performs each move with CloudSim's live migration ({@code Datacenter.requestVmMigration}), one at a
 * time (RAM / 50% of the target host's bandwidth, well under a second here). Without a migration config the run
 * is exactly the original one.</p>
 */
public final class Simulator {
    /** Outcome of one VM arrival. hostId is null when the VM could not be placed. */
    public record Placement(String vmId, int slot, double simTime, String hostId, double estimatedMips,
                            List<Candidate> candidates) { }

    /** A feasible host considered at placement time. estimatedLoadMips is NaN for policies without an estimator. */
    public record Candidate(String hostId, double reservedMips, double estimatedLoadMips) { }

    public record Event(double time, String event, String vmId, String hostId) { }

    /** One completed live migration: decided in {@code slot}, requested and finished at the given times. */
    public record Migration(int slot, double requestTime, double finishTime, String vmId, String fromHost, String toHost) { }

    /**
     * Health of a migration run. All of failed, residencyMismatches and late must be 0.
     * residencyMismatches = slots in which some host's VMs in CloudSim differed from the migrator's book-keeping;
     * late = slots that started while a previous slot's migration was still running.
     */
    public record MigrationStats(String config, int requested, int completed, int failed, int residencyMismatches, int late) { }

    /** migrations / migrationStats are empty / null when the run had no migration config. */
    public record Result(String policy, Trace trace, List<Placement> placements, List<Event> events,
                         List<SlotUtilizationModel.Sample> utilization, List<Migration> migrations,
                         MigrationStats migrationStats) {
        public Result(String policy, Trace trace, List<Placement> placements, List<Event> events,
                      List<SlotUtilizationModel.Sample> utilization) {
            this(policy, trace, placements, events, utilization, List.of(), null);
        }
    }

    private static final long HOST_BW = 100_000, HOST_STORAGE = 10_000_000, VM_BW = 1_000, VM_STORAGE = 10_000;
    /** The migration controller runs this many seconds after each slot boundary. */
    static final double MIGRATION_OFFSET_S = 1.0;
    /** With exact slots a VM leaves this many seconds before its end_slot boundary, so before that slot's arrivals. */
    static final double DEPART_EARLY_S = 1.0;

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
        MigrationController controller; // null: no migration
        /** Refuse any creation attempt outside the VM's arrival slot (see {@link #run(Trace, PlacementPolicy, Migrator.Config, boolean)}). */
        boolean exactSlots;

        Bridge(PlacementPolicy policy) {
            this.policy = policy;
        }

        @Override
        protected Optional<Host> defaultFindHostForVm(Vm v) {
            TraceVm vm = (TraceVm) v;
            int slot = (int) Math.floor(vm.getSimulation().clock() / Trace.SLOT_SECONDS + 1e-9);
            if (exactSlots && slot != vm.spec.startSlot()) return Optional.empty(); // a broker retry after a rejection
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

        /** Also called when a migration finishes (VM re-created on the target); the controller tells them apart. */
        @Override
        public HostSuitability allocateHostForVm(Vm vm, Host host) {
            if (controller != null && controller.isMigrating(((TraceVm) vm).spec.id())) releaseInMigrationPes((TraceHost) host, vm);
            HostSuitability r = super.allocateHostForVm(vm, host);
            if (controller != null && r.fully()) controller.onAllocated((TraceVm) vm, (TraceHost) host);
            return r;
        }
    }

    /**
     * Workaround for CloudSim Plus 8.5.7 with the hosts' default VmSchedulerSpaceShared: when a migration starts, the
     * target host marks the VM's PEs BUSY; when it finishes, the VM is re-created on the target without those PEs
     * being freed first, so the re-creation fails (and the VM is lost) whenever the target had exactly enough free
     * PEs. Free them just before the re-creation, which marks them BUSY again.
     */
    static void releaseInMigrationPes(TraceHost host, Vm vm) {
        List<Pe> busy = host.getBusyPeList();
        int n = (int) Math.min(vm.getPesNumber(), busy.size());
        host.setPeStatus(new ArrayList<>(busy.subList(0, n)), Pe.Status.FREE);
    }

    /**
     * CloudSim entity that runs {@link Migrator} once per slot and carries out its moves with live migration.
     * Book-keeping mirrors CloudSim: placements reported by the {@link Bridge}, releases at end_slot, moves
     * applied when decided; at every slot the CloudSim host VM lists are checked against it.
     */
    static final class MigrationController extends CloudSimEntity {
        private static final int TICK = 9_701, NEXT = 9_702; // custom tags (CloudSim reserves < 300 and 9600)
        private final Datacenter dc;
        private final Migrator migrator;
        private final List<TraceHost> hosts;
        private final Map<String, TraceHost> hostById = new HashMap<>();
        private final Map<String, TraceVm> vmById = new HashMap<>();
        private final Map<String, Integer> arrivalOrder = new HashMap<>();
        private final List<TraceVm> placedSinceTick = new ArrayList<>();
        private final Deque<Migrator.Move> queue = new ArrayDeque<>();
        private final Set<String> migrating = new HashSet<>();
        private final List<Event> events;
        private final List<Migration> done = new ArrayList<>();
        private final int firstSlot, lastSlot;
        private Migrator.Move inFlight;
        private double inFlightSince;
        private int requested, completed, failed, mismatches, late;

        MigrationController(CloudSimPlus sim, Datacenter dc, Trace trace, Migrator migrator, List<TraceHost> hosts,
                            List<TraceVm> vmsInArrivalOrder, List<Event> events) {
            super(sim);
            this.dc = dc;
            this.migrator = migrator;
            this.hosts = hosts;
            this.events = events;
            for (TraceHost h : hosts) hostById.put(h.spec.id(), h);
            for (int i = 0; i < vmsInArrivalOrder.size(); i++) {
                TraceVm v = vmsInArrivalOrder.get(i);
                vmById.put(v.spec.id(), v);
                arrivalOrder.put(v.spec.id(), i);
            }
            this.firstSlot = trace.vms().stream().mapToInt(Trace.VmSpec::startSlot).min().orElse(0);
            this.lastSlot = trace.vms().stream().mapToInt(Trace.VmSpec::endSlot).max().orElse(0);
            setName("MigrationController");
        }

        boolean isMigrating(String vmId) { return migrating.contains(vmId); }

        void onAllocated(TraceVm vm, TraceHost host) {
            if (migrating.contains(vm.spec.id())) return; // migration finishing on the target host
            placedSinceTick.add(vm);
        }

        @Override
        protected void startInternal() {
            if (firstSlot < lastSlot) schedule(firstSlot * (double) Trace.SLOT_SECONDS + MIGRATION_OFFSET_S, TICK, firstSlot);
        }

        @Override
        public void processEvent(SimEvent evt) {
            if (evt.getTag() == TICK) onTick((Integer) evt.getData());
            else if (evt.getTag() == NEXT) startNext();
        }

        private void onTick(int s) {
            if (inFlight != null || !queue.isEmpty()) late++;
            migrator.departures(s);
            placedSinceTick.sort((a, b) -> Integer.compare(arrivalOrder.get(a.spec.id()), arrivalOrder.get(b.spec.id())));
            for (TraceVm v : placedSinceTick) migrator.place(v.spec.id(), ((TraceHost) v.getHost()).spec.id());
            placedSinceTick.clear();
            if (!sameAsCloudSim()) mismatches++;
            queue.addAll(migrator.decide(s));
            startNext();
            if (s + 1 < lastSlot) schedule(Trace.SLOT_SECONDS, TICK, s + 1);
        }

        /** True when every host's VM set in CloudSim equals the migrator's book-keeping. */
        private boolean sameAsCloudSim() {
            Map<String, List<String>> book = migrator.residents();
            for (TraceHost h : hosts) {
                Set<String> real = new HashSet<>();
                for (Vm v : h.<Vm>getVmList()) real.add(((TraceVm) v).spec.id());
                if (!real.equals(new HashSet<>(book.get(h.spec.id())))) return false;
            }
            return true;
        }

        /** Starts the next queued move unless one is running (moves of one slot run one after another). */
        private void startNext() {
            while (inFlight == null && !queue.isEmpty()) {
                Migrator.Move m = queue.poll();
                TraceVm vm = vmById.get(m.vmId());
                TraceHost from = hostById.get(m.fromHost()), to = hostById.get(m.toHost());
                double now = getSimulation().clock();
                if (!vm.isCreated() || vm.getHost() != from) {
                    failed++;
                    events.add(new Event(now, "migration_failed", m.vmId(), m.toHost()));
                    continue;
                }
                migrating.add(m.vmId());
                dc.requestVmMigration(vm, to);
                if (!to.getVmsMigratingIn().contains(vm)) { // CloudSim refused (target lacked resources)
                    migrating.remove(m.vmId());
                    failed++;
                    events.add(new Event(now, "migration_failed", m.vmId(), m.toHost()));
                    continue;
                }
                requested++;
                inFlight = m;
                inFlightSince = now;
            }
        }

        /** Datacenter-level "migration finished" listener (called for successful and failed migrations). */
        void onMigrationFinished(Vm v, boolean ok, double now) {
            TraceVm vm = (TraceVm) v;
            String id = vm.spec.id();
            if (!migrating.remove(id)) return;
            if (ok) {
                // CloudSim Plus 8.5.7 re-creates the VM on the target host: its start time becomes now and its
                // finish time stays set, so the VM lifetime (end_slot) would never be reached. Re-arm it for the
                // time left (1 microsecond early so the release lands on the Cloudlet's end event itself).
                vm.setFinishTime(-1);
                double leave = (double) vm.spec.endSlot() * Trace.SLOT_SECONDS - DEPART_EARLY_S; // migration implies exact slots
                vm.setLifeTime(Math.max(leave - now - 1e-6, 1e-6));
                completed++;
                events.add(new Event(now, "migrated", id, ((TraceHost) vm.getHost()).spec.id()));
                done.add(new Migration(inFlight.slot(), inFlightSince, now, id, inFlight.fromHost(), inFlight.toHost()));
            } else {
                failed++;
                events.add(new Event(now, "migration_failed", id, inFlight.toHost()));
            }
            inFlight = null;
            schedule(0, NEXT);
        }

        MigrationStats stats() {
            return new MigrationStats(migrator.config().describe(), requested, completed, failed, mismatches, late);
        }

        List<Migration> migrations() { return done; }
    }

    public static Result run(Trace trace, PlacementPolicy policy) {
        return run(trace, policy, null, false);
    }

    /** Same as {@link #run(Trace, PlacementPolicy, Migrator.Config, boolean)} with exact slots whenever migration is on. */
    public static Result run(Trace trace, PlacementPolicy policy, Migrator.Config migration) {
        return run(trace, policy, migration, migration != null);
    }

    /**
     * @param migration  migration settings, or null for no migration
     * @param exactSlots true: slot semantics of the trace, as in the Python study: (1) VMs whose end_slot is s leave
     *                   before the arrivals of slot s are placed (they leave {@link #DEPART_EARLY_S} s early; otherwise
     *                   CloudSim places the arrivals at s * 300 s first, while the leaving VMs still hold their PEs);
     *                   (2) a VM that finds no host at its arrival stays rejected (otherwise CloudSim's broker keeps it
     *                   waiting and creates it whenever capacity frees up, possibly many slots after its start_slot);
     *                   (3) a running VM holds all its RAM and BW (CloudSim's default Cloudlet uses none).
     *                   false: the original behaviour (always used without migration unless asked for).
     */
    public static Result run(Trace trace, PlacementPolicy policy, Migrator.Config migration, boolean exactSlots) {
        CloudSimPlus sim = new CloudSimPlus(0.001); // min gap between events; keeps events within 1 ms of slot edges
        List<Host> hosts = new ArrayList<>();
        List<TraceHost> traceHosts = new ArrayList<>();
        for (Trace.HostSpec hs : trace.hosts()) {
            TraceHost h = new TraceHost(hs);
            hosts.add(h);
            traceHosts.add(h);
        }
        Bridge bridge = new Bridge(policy);
        bridge.exactSlots = exactSlots;
        Datacenter dc = new DatacenterSimple(sim, hosts, bridge);
        dc.setSchedulingInterval(Trace.SLOT_SECONDS); // CPU model is re-read every slot
        DatacenterBroker broker = new DatacenterBrokerSimple(sim);

        List<Event> events = new ArrayList<>();
        List<SlotUtilizationModel.Sample> utilization = new ArrayList<>();
        Map<String, Placement> placed = new LinkedHashMap<>();

        List<Vm> vms = new ArrayList<>();
        List<TraceVm> traceVms = new ArrayList<>();
        List<Cloudlet> cloudlets = new ArrayList<>();
        // Stable arrival order: by start_slot, then vms.csv order (e.g. vm01..vm05 in the Azure case).
        List<Trace.VmSpec> ordered = new ArrayList<>(trace.vms());
        ordered.sort((a, b) -> Integer.compare(a.startSlot(), b.startSlot())); // stable sort keeps file order
        MigrationController[] ctl = new MigrationController[1]; // set below when migration is on
        for (Trace.VmSpec s : ordered) {
            TraceVm vm = new TraceVm(s);
            double arrival = (double) s.startSlot() * Trace.SLOT_SECONDS;
            double lifetime = (double) (s.endSlot() - s.startSlot()) * Trace.SLOT_SECONDS - (exactSlots ? DEPART_EARLY_S : 0);
            vm.setSubmissionDelay(arrival);
            vm.setLifeTime(lifetime);
            vm.addOnHostAllocationListener(i -> {
                String hid = ((TraceHost) i.getHost()).spec.id();
                placed.put(s.id(), new Placement(s.id(), s.startSlot(), i.getTime(), hid,
                        bridge.estimates.getOrDefault(s.id(), Double.NaN),
                        bridge.candidates.getOrDefault(s.id(), List.of())));
                events.add(new Event(i.getTime(), "placed", s.id(), hid));
            });
            vm.addOnHostDeallocationListener(i -> {
                if (ctl[0] != null && ctl[0].isMigrating(s.id())) return; // leaving the source host of a migration
                events.add(new Event(i.getTime(), "released", s.id(), ((TraceHost) i.getHost()).spec.id()));
            });
            vm.addOnCreationFailureListener(i -> {
                if (exactSlots && placed.containsKey(s.id())) return; // later broker retries of a rejected VM
                placed.putIfAbsent(s.id(), new Placement(s.id(), s.startSlot(), i.getTime(), null,
                        bridge.estimates.getOrDefault(s.id(), Double.NaN),
                        bridge.candidates.getOrDefault(s.id(), List.of())));
                events.add(new Event(i.getTime(), "rejected", s.id(), ""));
            });
            vms.add(vm);
            traceVms.add(vm);

            // Length is far larger than the lifetime so the Cloudlet never finishes by itself;
            // the lifetime (end_slot) ends it and the broker then destroys the idle VM.
            long length = (long) (s.capacityMips() * lifetime * 100);
            Cloudlet c = new CloudletSimple(length, s.pes());
            c.setVm(vm);
            c.setUtilizationModelCpu(new SlotUtilizationModel(trace, s, utilization));
            if (exactSlots) {
                // VMs hold all their RAM / BW while running (as the placement check and Python assume). With CloudSim's
                // default (0% RAM in use) live migration corrupts the hosts' RAM accounting in CloudSim Plus 8.5.7, and the
                // migration time (RAM in use / 50% of the target's bandwidth) would be 0.
                c.setUtilizationModelRam(new UtilizationModelFull());
                c.setUtilizationModelBw(new UtilizationModelFull());
            }
            c.setLifeTime(lifetime);
            c.addOnStartListener(i -> c.getUtilizationOfCpu(i.getTime())); // first read: the arrival slot
            cloudlets.add(c);
        }
        if (migration != null) {
            ctl[0] = new MigrationController(sim, dc, trace, new Migrator(trace, migration, policy.estimator()),
                    traceHosts, traceVms, events);
            bridge.controller = ctl[0];
            MigrationController c = ctl[0];
            dc.addOnVmMigrationFinishListener(i -> c.onMigrationFinished(i.getVm(), i.isMigrationSuccessful(), i.getTime()));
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
        if (ctl[0] == null)
            return new Result(policy.name(), trace, new ArrayList<>(placed.values()), events, utilization);
        return new Result(policy.name(), trace, new ArrayList<>(placed.values()), events, utilization,
                List.copyOf(ctl[0].migrations()), ctl[0].stats());
    }
}
