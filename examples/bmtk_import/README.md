# Importing a BMTK point-neuron network and comparing it with NEST

This example imports the BMTK network `point_120cells` (120 cortical `nest:iaf_psc_delta`
nodes, 100 virtual spike-input nodes, 1469 + 1192 static edges with delay 1.5 ms, 3 s at
dt 0.1 ms) with SNNSonata, simulates it in SNNModels and compares the result with the
spikes that BMTK PointNet produced on NEST 3.10 (1176 spikes in 3 s). NEST and BMTK are not
run: the reference is the shipped `output/spikes.h5`.

Files:

- `run_point_120cells.jl`: the whole experiment (import report, latency probe, simulations,
  comparison, pass/fail table). The pass/fail criteria are written in its header, before the
  comparison code.
- `spike_statistics.jl`: rates, CV-ISI, spike-count correlations, spike coincidence.
- `nest_like_emulator.jl`: a plain-Julia re-implementation of the NEST `iaf_psc_delta`
  scheduling, used only to attribute differences (it is not NEST).
- `results_point_120cells.txt`: the output of the run described below.

Run, from the repository root, on the cores allowed on the shared machine:

```
taskset -c 0-3 nice -n 5 julia --project=. -t 2 examples/bmtk_import/run_point_120cells.jl \
    <network_dir> [<other_nest_spikes.h5>]
```

`<network_dir>` must contain `config.simulation.json` (with `node_sets_file` and dt 0.1),
`inputs/thalamus_spikes.h5` and `output/spikes.h5`. The optional second file is a second
NEST run of the same network (here the dt 0.001 ms run of the original BMTK config, 1197
spikes); it gives the difference between two NEST runs as a yardstick.

## Import

`validate_sonata` returns no problems, `read_circuit` reads both populations, and
`build_network` builds 3 populations (`cortex_100` with 80 excitatory neurons, `cortex_101`
with 40 inhibitory neurons, `thalamus` with 100 relays), 6 synapses (2661 synapses, as in the
files) and one spike stimulus. Nothing fails and nothing warns. The only log records are the
two `@info` lines saying that `nest:iaf_psc_delta` is mapped onto `IF` as an approximation.
Not signalled at all: the `membrane_potential` report of the simulation config is ignored
silently.

The template defaults reproduce the NEST defaults of `iaf_psc_delta` (the `dynamics_params`
files are `{}`): C_m 250 pF, tau_m 10 ms (gl 25 nS, R 0.04 GOhm), E_L = V_reset = -70 mV,
V_th -55 mV, t_ref 2 ms, `DeltaSynapse`. The weights become 5000, 3750 and 10500 pA, that is
2.0, 1.5 and 4.2 mV times C/dt = 2500, which is a jump of exactly the file weight in mV.
Inhibitory weights (-1.5) go to the `gaba` receptor with the sign removed.

The config as shipped needs the `node_sets_file`: without it the import fails with
`ArgumentError: unknown node set "thalamus"` (tested on a scratch copy of the config).

## Criteria fixed before the comparison

Candidate: SNNModels run with the template defaults and `v_init = -70` mV, no tuning, against
the NEST dt 0.1 ms spikes. Spike-by-spike agreement is not expected.

| | Criterion |
|---|---|
| P1 | total spikes within 10 % of NEST |
| P2 | mean rate of each node type (e, i) within 15 % of NEST |
| P3 | mean CV-ISI (nodes with at least 3 spikes) within 0.10 of NEST |
| P4 | Pearson correlation of per-node spike counts (120 nodes) with NEST at least 0.9 |
| P5 | mean pairwise spike-count correlation (100 ms bins) within 0.02 of NEST |
| P6 | correlation of the population PSTH (50 ms bins) with NEST at least 0.9 |

Equivalence is claimed only if all six pass.

## Result

| | NEST dt 0.1 | SNN base | SNN dt 0.05 | NEST dt 0.001 |
|---|---|---|---|---|
| total spikes | 1176 | 1177 (+0.1 %) | 1188 (+1.0 %) | 1197 (+1.8 %) |
| rate e / i (Hz) | 3.41 / 2.98 | 3.40 / 3.00 | 3.45 / 3.00 | 3.47 / 3.03 |
| mean CV-ISI (100 nodes) | 0.882 | 0.893 | 0.893 | 0.898 |
| pairwise count correlation | 0.0971 | 0.1074 | 0.1090 | 0.1103 |
| per-node count correlation with NEST dt 0.1 | | 0.996 | 0.997 | 0.998 |
| PSTH correlation with NEST dt 0.1 | | 0.981 | 0.986 | 0.989 |
| NEST spikes with an SNN spike of the same node within 1 ms | | 93.2 % | 95.9 % | 98.0 % |

Against the six criteria the base run passes all of them: P1 +0.1 %, P2 -0.1 % (e) and
+0.6 % (i), P3 +0.011, P4 0.996, P5 +0.010, P6 0.981. This shows that the rate, the
irregularity and the shared temporal structure of the activity agree at the level at which
two NEST runs with different dt agree (dt 0.001 against 0.1 differs by +1.8 % in total
spikes). It does not show spike-level equivalence: 6.8 % of the NEST spikes have no SNN
spike of the same node within 1 ms, against 2.0 % for NEST dt 0.001, and the mean timing
offset of the matched spikes is +0.11 ms (SNN later). The pairwise correlation is a few
hundredths too high in every variant, NEST dt 0.001 included, and it is the criterion with
the least margin (+0.010 of 0.02).

The network is not chaotic in this regime, which is why a deterministic comparison is
possible: a uniform random initial V in [E_L, E_L + 1 mV] gives exactly the same 1177 spikes
for three seeds, and a spread of 10 mV changes the total by at most 2 spikes. So the initial
potential is not a source of difference, and there is no ensemble noise to average over.

## Mismatches between SNNModels `IF` and NEST `iaf_psc_delta`

- Delay discretisation. The file delay 1.5 ms is 15 steps at dt 0.1 in both simulators, so
  the rounding rule (NEST nearest, SNNModels up) does not act here; it would for delays that
  are not multiples of dt. What differs is a delivery latency of one step: a spike stamped
  at step s with delay d changes V at step s + d in NEST and one step later in SNNModels.
  Measured on a single relay with a 100 mV jump: input at 10.00 ms, IF fires at 11.60 ms
  (1.60 ms, NEST convention 1.50 ms). Compensating delays and input by one step in the
  simulation gives 1174 spikes and 93.8 % coincidence, not a clear improvement, so this
  latency is not the only source of the spike-level difference.
- Relay latency of the virtual nodes. The `Identity` relay adds one more step, and the input
  time is rounded up to the grid as NEST does with `precise_times` (the BMTK default, see
  below). The relay latency changes only the spike times of the cortex, not the counts:
  the emulator with 0, 1 or 2 steps of input latency gives the same 1176 spikes.
- Refractory handling. Both hold V at reset for 20 steps (t_ref 2 ms) and discard input
  that arrives in that interval (NEST `refractory_input` is false by default; `DeltaSynapse`
  zeroes its buffers every step). Read in the sources, not isolated numerically.
- Integration scheme. NEST uses the exact propagator, SNNModels forward Euler: the decay per
  step is 0.990050 against 0.99 at dt 0.1. In the emulator this alone moves the total from
  1176 to 1179 spikes and the coincidence with NEST to 95.5 %.
- Initial V. Both start at E_L when `v_init = -70` is used (the SNNModels default would be
  uniform in [V_r, V_t]). SNNModels skips the first step of every neuron (`tabs` starts at 1).
  No measurable effect (see the jitter runs).
- Threshold test: NEST `V >= V_th`, SNNModels `v > Vt`; arithmetic precision: Float32 against
  Float64. The Float32 emulator gives the same spikes as the Float64 one. Not otherwise
  isolated.
- Spike-time stamp: NEST stamps a spike at the end of its step; the SNNModels recorded time
  convention was not established, so the +0.11 ms offset is not interpreted beyond "SNN
  later".

## Attribution with the emulator

`nest_like_emulator.jl` re-implements the NEST update in plain Julia (exact propagator,
refractory clamp, discarded refractory input, integer delays, input spike stamped at the
step that ends at or after its time). With input rounding up and no extra latency it
reproduces the shipped NEST reference exactly: 1176 spikes, 100 % of the spikes at the same
time and node, per-node and PSTH correlation 1.000. That confirms the reading of the NEST
conventions and of the imported connectivity, weights and delays (the emulator uses the
circuit read by SNNSonata). Rounding the input time to the nearest step instead gives 1196
spikes and 96 % coincidence, so the shipped reference does use rounding up.

The emulator with forward-Euler leak, one step of input latency and one step of recurrent
latency is the closest to the SNNModels run: 1178 spikes against 1177, 97.2 % coincidence,
mean offset -0.004 ms. The remaining 2.8 % of the SNNModels spikes is not explained by
anything tested here (not Float32, not the lag, not the leak).

## Proposals for SNNSonata (nothing in `src/` was changed)

None of these is a bug that blocks this network.

1. Warn when a simulation config key is ignored (here the `membrane_potential` report), so
   that an ignored output is not silent.
2. Treat a node population name as an implicit node set when no `node_sets_file` is given,
   as BMTK configs without one expect (`node_set: "thalamus"` fails today).
3. `nsyns` edge column (multiply the weight): this network has none, so it is untested here;
   it is needed for `point_450cells` and `point_450glifs`.
4. `receptor_type` from the synaptic model files (needed for `point_450glifs`, where it
   selects one of four alpha receptors), and per-node initial V (Tier 2).
5. Document that BMTK PointNet spike generators default to `precise_times: true`, so input
   times are rounded up to the step by NEST, as SNNSonata does.
6. Latency: the delivery of one step later than NEST is not an error, but the documentation
   could give the measured numbers (input to IF 1.60 ms for a 1.5 ms delay at dt 0.1).
