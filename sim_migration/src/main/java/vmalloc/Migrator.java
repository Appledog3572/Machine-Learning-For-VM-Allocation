package vmalloc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Per-slot VM migration rule. Same rule, same order of operations and same tie-breaking as
 * ml_prediction/host_ml.py run(), so CloudSim and the Python study can be compared move by move.
 *
 * <p>Once per slot, after that slot's departures and arrivals:</p>
 * <ol>
 *   <li>Which hosts are overloaded. THRESHOLD: estimated load / capacity &gt; 85%, estimate = e(vm, s) summed over
 *       the host's VMs. CLASSIFIER: host classifier P(actual load &gt; 85% in this slot) &gt; tau.
 *       Hosts are handled from the highest score down; the list is fixed before any move of this slot.</li>
 *   <li>Each overloaded host moves at most one VM. A VM may move only if it arrived before this slot and did not
 *       move in the last {@code cooldown} slots.</li>
 *   <li>Which VM. THRESHOLD: the one with the smallest e among those whose removal brings the host to &le; 85%,
 *       otherwise the largest. CLASSIFIER: the smallest e among those whose removal gives P &le; tau, otherwise the
 *       one whose removal gives the lowest P.</li>
 *   <li>Target: another host with enough free PEs and RAM whose estimated load after adding the VM is &le; 85%
 *       (the placement policy's estimator, or e if the policy has none); the fullest such host. None: no move.</li>
 * </ol>
 * e(vm, s) = migration estimator(vm, s) &times; k. Pure logic, no CloudSim types: {@link Simulator} applies the
 * returned moves with {@code Datacenter.requestVmMigration}, and {@link LogicSim} applies them directly.
 */
public final class Migrator {
    public enum Mode { THRESHOLD, CLASSIFIER }

    /** Migration settings. {@code classifier} and {@code tau} are used in CLASSIFIER mode only. */
    public record Config(Mode mode, DemandEstimator estimator, double k, int cooldown,
                         HostClassifier classifier, double tau) {
        public Config {
            if (estimator == null) throw new IllegalArgumentException("migration estimator is required");
            if (mode == Mode.CLASSIFIER && classifier == null)
                throw new IllegalArgumentException("classifier mode needs a classifier model");
        }

        public String describe() {
            return mode == Mode.THRESHOLD
                    ? String.format(java.util.Locale.ROOT, "threshold(est=%s,k=%s,cooldown=%d)", estimator.name(), k, cooldown)
                    : String.format(java.util.Locale.ROOT, "classifier(tau=%s,est=%s,k=%s,cooldown=%d)", tau, estimator.name(), k, cooldown);
        }
    }

    /** One decided move: in slot {@code slot}, {@code vmId} goes from {@code fromHost} to {@code toHost}. */
    public record Move(int slot, String vmId, String fromHost, String toHost) { }

    private static final class HostState {
        final Trace.HostSpec spec;
        final double cap;
        int freePes;
        long freeRam;
        final List<String> res = new ArrayList<>(); // resident VMs in arrival / move-in order

        HostState(Trace.HostSpec spec) {
            this.spec = spec;
            this.cap = (double) spec.pes() * spec.mipsPerPe();
            this.freePes = spec.pes();
            this.freeRam = spec.ramMib();
        }
    }

    private final Config cfg;
    private final DemandEstimator targetEstimator; // null: use e()
    private final Trace trace;
    private final Map<String, Trace.VmSpec> vms = new HashMap<>();
    private final List<HostState> hosts = new ArrayList<>();
    private final Map<String, HostState> byId = new HashMap<>();
    private final Map<String, HostState> where = new HashMap<>();
    private final Map<String, Integer> lastMove = new HashMap<>();
    private final HostFeatures features;

    /**
     * @param cfg             migration settings, or null for book-keeping only (decide() then never moves anything)
     * @param targetEstimator estimator for the target-host check: the placement policy's estimator, or null to use
     *                        the migration estimate e (policies without an estimator, e.g. first-fit / best-fit)
     */
    public Migrator(Trace trace, Config cfg, DemandEstimator targetEstimator) {
        this.trace = trace;
        this.cfg = cfg;
        this.targetEstimator = targetEstimator;
        for (Trace.VmSpec v : trace.vms()) vms.put(v.id(), v);
        for (Trace.HostSpec h : trace.hosts()) {
            HostState st = new HostState(h);
            hosts.add(st);
            byId.put(h.id(), st);
        }
        this.features = cfg != null && cfg.mode() == Mode.CLASSIFIER ? new HostFeatures(trace) : null;
    }

    public Config config() { return cfg; }

    /** Registers a placement made by the placement policy (call in arrival order). */
    public void place(String vmId, String hostId) {
        Trace.VmSpec v = vms.get(vmId);
        HostState h = byId.get(hostId);
        if (v == null || h == null) throw new IllegalArgumentException("unknown VM or host: " + vmId + " @ " + hostId);
        if (where.containsKey(vmId)) throw new IllegalStateException(vmId + " placed twice");
        h.res.add(vmId);
        h.freePes -= v.pes();
        h.freeRam -= v.ramMib();
        where.put(vmId, h);
    }

    /** Removes the VMs whose end_slot is at or before {@code s} (host order, then resident order). */
    public void departures(int s) {
        for (HostState h : hosts) {
            List<String> gone = new ArrayList<>();
            for (String r : h.res) if (vms.get(r).endSlot() <= s) gone.add(r);
            for (String r : gone) remove(h, r);
        }
    }

    /** Current residents per host, in host order (for consistency checks and metrics). */
    public Map<String, List<String>> residents() {
        Map<String, List<String>> m = new LinkedHashMap<>();
        for (HostState h : hosts) m.put(h.spec.id(), List.copyOf(h.res));
        return m;
    }

    /** Free PEs / RAM a host has left in the migrator's book-keeping. */
    public int freePes(String hostId) { return byId.get(hostId).freePes; }
    public long freeRam(String hostId) { return byId.get(hostId).freeRam; }

    /** Decides this slot's moves and applies them to the book-keeping. */
    public List<Move> decide(int s) {
        if (cfg == null) return List.of();
        List<HostState> over = cfg.mode() == Mode.THRESHOLD ? overByEstimate(s) : overByClassifier(s);
        List<Move> moves = new ArrayList<>();
        for (HostState h : over) {
            List<String> cand = new ArrayList<>();
            for (String r : h.res)
                if (s - lastMove.getOrDefault(r, -99) >= cfg.cooldown() && vms.get(r).startSlot() < s) cand.add(r);
            if (cand.isEmpty()) continue;
            String vm = cfg.mode() == Mode.THRESHOLD ? pickByEstimate(h, cand, s) : pickByClassifier(h, cand, s);
            HostState dst = pickTarget(vm, s, h);
            if (dst != null) {
                moves.add(new Move(s, vm, h.spec.id(), dst.spec.id()));
                remove(h, vm);
                add(dst, vm);
                lastMove.put(vm, s);
            }
        }
        return moves;
    }

    // ------------------------------------------------------------------ rule pieces

    /** e(vm, s): migration estimate. */
    double e(String vm, int s) {
        return cfg.estimator().estimate(vm, s) * cfg.k();
    }

    /** Estimate used for the target check. */
    private double ep(String vm, int s) {
        return targetEstimator == null ? e(vm, s) : targetEstimator.estimate(vm, s);
    }

    /** Sum of e over the host's residents (optionally without one), plus an extra VM; Python's summation order. */
    private double load(HostState h, int s, String minus) {
        double acc = 0;
        for (String r : h.res) if (!r.equals(minus)) acc += e(r, s);
        return acc;
    }

    private double loadTarget(HostState h, int s, String extra) {
        double acc = 0;
        for (String r : h.res) acc += ep(r, s);
        return acc + ep(extra, s);
    }

    private List<HostState> overByEstimate(int s) {
        List<HostState> order = new ArrayList<>(hosts);
        Map<HostState, Double> ratio = new HashMap<>();
        for (HostState h : hosts) ratio.put(h, load(h, s, null) / h.cap);
        order.sort((a, b) -> Double.compare(-ratio.get(a), -ratio.get(b))); // stable: ties keep host order
        List<HostState> over = new ArrayList<>();
        for (HostState h : order) if (ratio.get(h) > Policies.THRESHOLD) over.add(h);
        return over;
    }

    private List<HostState> overByClassifier(int s) {
        List<HostState> occ = new ArrayList<>();
        for (HostState h : hosts) if (!h.res.isEmpty()) occ.add(h);
        Map<HostState, Double> p = new HashMap<>();
        for (HostState h : occ) p.put(h, prob(h.res, s, h));
        List<HostState> order = new ArrayList<>(occ);
        order.sort((a, b) -> Double.compare(-p.get(a), -p.get(b)));
        List<HostState> over = new ArrayList<>();
        for (HostState h : order) if (p.get(h) > cfg.tau()) over.add(h);
        return over;
    }

    private String pickByEstimate(HostState h, List<String> cand, int s) {
        String best = null;
        double bestE = 0;
        for (String r : cand) {
            if (load(h, s, r) / h.cap > Policies.THRESHOLD) continue;
            double v = e(r, s);
            if (best == null || v < bestE) { best = r; bestE = v; }
        }
        if (best != null) return best;
        String big = null;
        double bigE = 0;
        for (String r : cand) {
            double v = e(r, s);
            if (big == null || v > bigE) { big = r; bigE = v; }
        }
        return big;
    }

    private String pickByClassifier(HostState h, List<String> cand, int s) {
        double[] pp = new double[cand.size()];
        for (int i = 0; i < cand.size(); i++) {
            List<String> rest = new ArrayList<>(h.res);
            rest.remove(cand.get(i));
            pp[i] = rest.isEmpty() ? 0.0 : prob(rest, s, h);
        }
        String best = null;
        double bestE = 0;
        for (int i = 0; i < cand.size(); i++) {
            if (pp[i] > cfg.tau()) continue;
            double v = e(cand.get(i), s);
            if (best == null || v < bestE) { best = cand.get(i); bestE = v; }
        }
        if (best != null) return best;
        int arg = 0;
        for (int i = 1; i < pp.length; i++) if (pp[i] < pp[arg]) arg = i;
        return cand.get(arg);
    }

    private HostState pickTarget(String vm, int s, HostState exclude) {
        Trace.VmSpec v = vms.get(vm);
        HostState best = null;
        double bestR = -1.0;
        for (HostState h : hosts) {
            if (h == exclude || h.freePes < v.pes() || h.freeRam < v.ramMib()) continue;
            double r = loadTarget(h, s, vm) / h.cap;
            if (r <= Policies.THRESHOLD && (best == null || r > bestR)) { best = h; bestR = r; }
        }
        return best;
    }

    private double prob(List<String> members, int s, HostState h) {
        return cfg.classifier().predict(features.compute(members, s, h.cap, h.spec.pes()));
    }

    private void remove(HostState h, String vm) {
        Trace.VmSpec v = vms.get(vm);
        h.res.remove(vm);
        h.freePes += v.pes();
        h.freeRam += v.ramMib();
        where.remove(vm);
    }

    private void add(HostState h, String vm) {
        Trace.VmSpec v = vms.get(vm);
        h.res.add(vm);
        h.freePes -= v.pes();
        h.freeRam -= v.ramMib();
        where.put(vm, h);
    }

    Trace trace() { return trace; }
}
