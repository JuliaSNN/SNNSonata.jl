# Import the BMTK `point_120cells` network with SNNSonata, simulate it in SNNModels and
# compare it with the NEST (BMTK PointNet) reference spikes that ship with the network.
#
# Run from the SNNSonata repository (cores and threads as the machine requires):
#     taskset -c 0-3 nice -n 5 julia --project=. -t 2 examples/bmtk_import/run_point_120cells.jl \
#         <network_dir> [<extra_nest_spikes.h5>]
#
# Inputs:  `<network_dir>`: BMTK network directory with `config.simulation.json` (dt 0.1 ms,
#          `node_sets_file` set), `inputs/thalamus_spikes.h5` and `output/spikes.h5` (NEST
#          reference, 1176 spikes). Optional second argument: another NEST spike file
#          (same network, e.g. the dt = 0.001 ms run) used as a second reference.
# Outputs: a report on stdout (also saved by the caller): what warns or fails in the import,
#          the SNN-side input latency, the statistics of every run, the pass/fail table.
#
# The shipped files are only read. Nothing here runs NEST or BMTK.
#
# ---------------------------------------------------------------------------------------
# PASS/FAIL CRITERIA, fixed before the comparison was run
# ---------------------------------------------------------------------------------------
# The candidate is the SNNModels run with the template defaults, v_init = E_L and no
# tuning, against the NEST dt = 0.1 ms spikes. Spike-by-spike agreement is not expected
# (recurrent network, different integration scheme and delay rounding).
#   P1  total spikes within 10 % of the NEST total
#   P2  mean rate of each node type (e, i) within 15 % of NEST
#   P3  mean CV-ISI (nodes with >= 3 spikes) within 0.10 (absolute) of NEST
#   P4  Pearson correlation of the per-node spike counts (120 nodes) with NEST >= 0.9
#   P5  mean pairwise spike-count correlation (100 ms bins) within 0.02 (absolute) of NEST
#   P6  correlation of the population PSTH (50 ms bins) with NEST >= 0.9
# "Equivalent" is only claimed if all six pass; a failed criterion is reported as failed.

using SNNSonata
using SNNModels
using Distributions: Dirac
using JSON
using Logging
using Random
using Statistics
using Printf

include("spike_statistics.jl")
include("nest_like_emulator.jl")

# ---------------------------------------------------------------------------------------
# Arguments and constants
# ---------------------------------------------------------------------------------------

length(ARGS) >= 1 || error("usage: run_point_120cells.jl <network_dir> [<extra_nest_spikes.h5>]")
const NETWORK_DIR = abspath(ARGS[1])
const EXTRA_NEST_SPIKES = length(ARGS) >= 2 ? abspath(ARGS[2]) : nothing
const CONFIG = joinpath(NETWORK_DIR, "config.simulation.json")
const TSTOP = 3000.0            # ms
const DT = 0.1                  # ms
const E_L = -70.0               # mV, NEST iaf_psc_delta default and initial V_m

# ---------------------------------------------------------------------------------------
# Logging: collect warnings and messages of the import instead of losing them
# ---------------------------------------------------------------------------------------

struct CollectingLogger <: AbstractLogger
    records::Vector{Tuple{LogLevel,String}}
end

Logging.min_enabled_level(::CollectingLogger) = Logging.Info
Logging.shouldlog(::CollectingLogger, level, _module, group, id) = true
Logging.catch_exceptions(::CollectingLogger) = true
function Logging.handle_message(logger::CollectingLogger, level, message, _module, group, id,
                                file, line; kwargs...)
    push!(logger.records, (level, string(message)))
end

# Run `f` and return (result, collected log records).
function with_collected_log(f)
    logger = CollectingLogger(Tuple{LogLevel,String}[])
    result = with_logger(f, logger)
    return result, logger.records
end

# ---------------------------------------------------------------------------------------
# Steps 1 and 2: validate, read, build
# ---------------------------------------------------------------------------------------

function import_report()
    println("== Step 1: validate_sonata and read_circuit")
    problems = validate_sonata(CONFIG)
    println("validate_sonata: ", isempty(problems) ? "no problems" : problems)
    circuit = read_circuit(CONFIG)
    println("read_circuit: ", circuit)
    for (name, pop) in sort!(collect(circuit.nodes); by = first)
        println("  node population $name: $(length(pop.node_id)) nodes")
    end
    for (name, pop) in sort!(collect(circuit.edges); by = first)
        println("  edge population $name: $(pop.source) -> $(pop.target), $(length(pop.source_node_id)) edges")
    end

    println("\n== Step 2: build_network with the template defaults and the config spike input")
    net, records = with_collected_log(() -> build_network(CONFIG; v_init = E_L))
    println("build_network: ", net)
    for (level, message) in records
        println("  [$level] $message")
    end
    println("  warnings: ", count(r -> r[1] >= Logging.Warn, records), ", errors: 0 (no exception)")
    return circuit, net
end

# Imported network against the file: synapse count, weights, delays.
function describe_imported(net)
    println("\npopulations: ", join(["$k ($(net.node_map[k][1]), N=$(net.model.pop[k].N))" for k in keys(net.model.pop)], ", "))
    println("synapses in the model: ", sum(length(s.W) for s in values(net.model.syn)),
            " (file: 1469 + 1192)")
    param = net.model.pop[:cortex_100].param
    println("IFParameter: C=$(param.C) gl=$(param.gl) tau_m=$(param.τm) R=$(param.R) ",
            "Vt=$(param.Vt) Vr=$(param.Vr) El=$(param.El); spike.tau_abs=", net.model.pop[:cortex_100].spike.τabs)
    println("synapse type: ", typeof(net.model.pop[:cortex_100].synapse).name.name)
    weights = unique(round.(vcat([s.W for s in values(net.model.syn)]...); digits = 3))
    println("distinct |weights| (pA, = mV * C/dt): ", sort(weights))
end

# Does the import work when the config has no node_sets_file? (written to a scratch copy)
function node_set_fallback_check()
    config = JSON.parsefile(CONFIG)
    config["manifest"]["\$BASE_DIR"] = NETWORK_DIR
    config["network"] = joinpath(NETWORK_DIR, "config.circuit.json")
    delete!(config, "node_sets_file")
    path = joinpath(mktempdir(), "config.simulation.no_node_sets.json")
    open(io -> JSON.print(io, config), path, "w")
    try
        build_network(path)
        return "builds without node_sets_file"
    catch err
        return "fails without node_sets_file: " * first(split(sprint(showerror, err), '\n'))
    end
end

# ---------------------------------------------------------------------------------------
# Input latency of the SNNModels side (one relay -> one IF, delay 1.5 ms)
# ---------------------------------------------------------------------------------------

# Time (ms) at which the IF fires after one input spike at `input_time`, with a jump of 100
# mV so that the first arrival decides.
function relay_latency(template_pop, input_time::Real)
    param, synapse, spike = template_pop.param, template_pop.synapse, template_pop.spike
    jump_weight = 100.0 * param.C / DT                       # 100 mV jump, see weight_scale
    E = IF(N = 1, param = param, synapse = synapse, spike = spike, name = "E")
    E.v .= E_L
    V = Identity(N = 1, name = "V")
    input = SpikeTimeStimulusIdentity(V, :g; param = SpikeTimeParameter(Float32[input_time], [1]), name = "st")
    VE = SpikingSynapse(V, E, :ge; conn = (p = 1.0, μ = jump_weight), delay_dist = Dirac(1.5), name = "VE")
    model = compose(; E, V, VE, input, silent = true)
    monitor!(model.pop, [:fire])
    sim!(model, 30.0; dt = Float32(DT))
    return Float64(only(SNNModels.spiketimes(model.pop.V)[1])), Float64(only(SNNModels.spiketimes(model.pop.E)[1]))
end

function latency_report(net)
    println("\n== SNN-side latency (single relay, delay 1.5 ms, dt $DT ms)")
    for t in (10.0, 10.05)
        relay, post = relay_latency(net.model.pop[:cortex_100], t)
        @printf("input at %.2f ms: relay fires at %.2f, IF fires at %.2f -> input-to-IF latency %.2f ms\n",
                t, relay, post, post - t)
    end
end

# ---------------------------------------------------------------------------------------
# SNNModels runs
# ---------------------------------------------------------------------------------------

# Spike trains of the cortex nodes (node ids 0..119) of a built network.
function cortex_trains(net, nodes)
    trains = [Float64[] for _ in nodes]
    position = Dict(id => i for (i, id) in enumerate(nodes))
    for (key, (population, ids)) in net.node_map
        population == "cortex" || continue
        local_times = SNNModels.spiketimes(net.model.pop[key])
        for (i, id) in enumerate(ids)
            trains[position[id]] = sort!(Float64.(local_times[i]))
        end
    end
    return trains
end

"""
    run_snn(nodes, input_spikes; dt = DT, input_shift = 0.0, delay_shift = 0.0, jitter = 1.0,
            jitter_seed = nothing)

Build the imported network and simulate it for `TSTOP`. `input_shift` (ms) is added to every
input spike time and `delay_shift` (ms) to every synaptic delay (both only to test the
effect of the delivery latency); `jitter_seed` adds U(0, `jitter`) mV to the initial V = E_L.
"""
function run_snn(nodes, input_spikes; dt::Real = DT, input_shift::Real = 0.0,
                 delay_shift::Real = 0.0, jitter::Real = 1.0, jitter_seed = nothing)
    spikes = nothing
    if input_shift != 0
        shifted = max.(input_spikes.timestamps .+ input_shift, 0.0)
        spikes = Dict("thalamus" => PopulationSpikes(input_spikes.node_ids, shifted))
    end
    net = build_network(CONFIG; dt = dt, v_init = E_L, spikes = spikes)
    delay_shift == 0 || foreach(s -> s.param.delaytime .+= Float32(delay_shift), values(net.model.syn))
    if jitter_seed !== nothing
        Random.seed!(jitter_seed)
        for (key, (population, _)) in net.node_map
            population == "cortex" && (net.model.pop[key].v .+= Float32(jitter) .* rand(Float32, Int(net.model.pop[key].N)))
        end
    end
    monitor!(net.model.pop, [:fire])
    sim!(net.model, TSTOP; dt = Float32(dt))
    return cortex_trains(net, nodes)
end

# ---------------------------------------------------------------------------------------
# NEST reference
# ---------------------------------------------------------------------------------------

function nest_trains(path, nodes)
    spikes = read_spikes(path)["cortex"]
    return spike_trains(spikes.node_ids, spikes.timestamps, nodes)
end

# ---------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------

function print_summary(label, s)
    @printf("%-34s total %5d  rate %.2f Hz  e %.2f  i %.2f  CV %.3f (%d nodes)  pair-corr %.4f\n",
            label, s.total, s.rate, s.rate_by_group["e"], s.rate_by_group["i"], s.mean_cv,
            s.cv_nodes, s.pairwise_correlation)
end

function print_comparison(label, c)
    @printf("%-34s total %+6.1f %%  e %+6.1f %%  i %+6.1f %%  dCV %+.3f  node-corr %.3f  dpair %+.4f  psth-corr %.3f  coinc(1ms) %.3f  offset %+.3f ms\n",
            label, 100c.total_relative, 100c.group_relative["e"], 100c.group_relative["i"],
            c.cv_difference, c.node_count_correlation, c.pairwise_correlation_difference,
            c.psth_correlation, c.coincidence_1ms, c.offset_ms)
end

# Pass/fail table of the pre-declared criteria for one comparison.
function print_criteria(label, c)
    checks = [("P1 total within 10 %", abs(c.total_relative) <= 0.10),
              ("P2 e rate within 15 %", abs(c.group_relative["e"]) <= 0.15),
              ("P2 i rate within 15 %", abs(c.group_relative["i"]) <= 0.15),
              ("P3 CV within 0.10", abs(c.cv_difference) <= 0.10),
              ("P4 node counts corr >= 0.9", c.node_count_correlation >= 0.9),
              ("P5 pair corr within 0.02", abs(c.pairwise_correlation_difference) <= 0.02),
              ("P6 PSTH corr >= 0.9", c.psth_correlation >= 0.9)]
    println("criteria for $label:")
    for (name, passed) in checks
        println("  ", rpad(name, 30), passed ? "PASS" : "FAIL")
    end
    println("  all passed: ", all(last, checks))
end

# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------

function main()
    circuit, net = import_report()
    describe_imported(net)
    println("\nnode-set fallback: ", node_set_fallback_check())
    latency_report(net)

    nodes = collect(0:119)
    node_ids_by_key = Dict(key => ids for (key, (_, ids)) in net.node_map)
    groups = Dict("e" => node_ids_by_key[:cortex_100] .+ 1, "i" => node_ids_by_key[:cortex_101] .+ 1)
    input_spikes = read_spikes(joinpath(NETWORK_DIR, "inputs", "thalamus_spikes.h5"))["thalamus"]

    println("\n== Step 3: simulations ($(Int(TSTOP)) ms)")
    reference = nest_trains(joinpath(NETWORK_DIR, "output", "spikes.h5"), nodes)
    runs = Pair{String,Any}[]
    push!(runs, "SNN base (dt 0.1)" => run_snn(nodes, input_spikes))
    push!(runs, "SNN input 1 step earlier" => run_snn(nodes, input_spikes; input_shift = -DT))
    push!(runs, "SNN input and delays 1 step earlier" =>
          run_snn(nodes, input_spikes; input_shift = -DT, delay_shift = -DT))
    push!(runs, "SNN dt 0.05" => run_snn(nodes, input_spikes; dt = 0.05))
    for seed in 1:3
        push!(runs, "SNN v_init jitter 1 mV seed $seed" => run_snn(nodes, input_spikes; jitter_seed = seed))
    end
    for seed in 1:3
        push!(runs, "SNN v_init jitter 10 mV seed $seed" =>
              run_snn(nodes, input_spikes; jitter = 10.0, jitter_seed = seed))
    end
    emulator(rounding, input_lag, recurrent_lag, scheme = :exact, precision = Float64) =
        emulate_iaf_psc_delta(circuit, input_spikes.node_ids, input_spikes.timestamps; dt = DT,
                              tstop = TSTOP, input_rounding = rounding, input_lag = input_lag,
                              recurrent_lag = recurrent_lag, leak_scheme = scheme,
                              precision = precision)
    push!(runs, "emulator round in 0 rec 0" => emulator(:round, 0, 0))
    for (input_lag, recurrent_lag) in Iterators.product(0:2, 0:1)
        push!(runs, "emulator ceil in $input_lag rec $recurrent_lag" => emulator(:ceil, input_lag, recurrent_lag))
    end
    for (input_lag, recurrent_lag) in Iterators.product(1:2, 0:1)
        push!(runs, "emulator euler in $input_lag rec $recurrent_lag" =>
              emulator(:ceil, input_lag, recurrent_lag, :euler))
    end
    for (input_lag, recurrent_lag) in Iterators.product(1:2, 0:1)
        push!(runs, "emulator euler f32 in $input_lag rec $recurrent_lag" =>
              emulator(:ceil, input_lag, recurrent_lag, :euler, Float32))
    end
    extra = EXTRA_NEST_SPIKES === nothing ? nothing : nest_trains(EXTRA_NEST_SPIKES, nodes)
    extra === nothing || push!(runs, "NEST dt 0.001 (other file)" => extra)

    reference_summary = summarise(reference, groups, TSTOP)
    println("\n-- statistics")
    print_summary("NEST reference (dt 0.1)", reference_summary)
    summaries = [label => summarise(trains, groups, TSTOP) for (label, trains) in runs]
    foreach(p -> print_summary(p.first, p.second), summaries)

    println("\n-- comparison with the NEST reference (dt 0.1)")
    comparisons = Dict{String,Any}()
    for ((label, trains), (_, summary)) in zip(runs, summaries)
        comparisons[label] = compare(trains, reference, summary, reference_summary, TSTOP)
        print_comparison(label, comparisons[label])
    end

    println("\n== Step 3: pass/fail of the pre-declared criteria")
    print_criteria("SNN base (dt 0.1)", comparisons["SNN base (dt 0.1)"])

    # The emulator variants against the SNN base run: which delivery latency does SNNModels have?
    println("\n-- emulator variants against the SNN base run (spike-by-spike, informational)")
    base_trains = Dict(runs)["SNN base (dt 0.1)"]
    base_summary = Dict(summaries)["SNN base (dt 0.1)"]
    for ((label, trains), (_, summary)) in zip(runs, summaries)
        startswith(label, "emulator") || continue
        print_comparison(label, compare(trains, base_trains, summary, base_summary, TSTOP))
    end
end

main()
