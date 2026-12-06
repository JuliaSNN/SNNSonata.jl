# Import a BMTK/SONATA point-neuron network (NEST `glif_psc_double_alpha`) with SNNSonata, run it in SNNModels and
# time every stage. Nothing here is specific to one dataset: what is (class column and merges, weight rules, grouping, spike
# formats, dt, the analysed population and its core selection) is read from the descriptor `<circuit>.snn.yaml`.
#
# Run (one process; Julia threads are fixed at start: `-t N`):
#     julia --project=examples -t 8 examples/run_import.jl [<run_config.json>] [--descriptor FILE] \
#         [--vars vars.json] [--var NAME=VALUE ...] [--spikes POP=FILE ...] [--merge LABEL,LABEL=CLASS ...] \
#         [--weight-function NAME=syn_weight ...] [--class-column COL] [--threads 8] [--neurons-per-thread auto|N] [--dt 0.25] \
#         [--duration 3000] [--trial 0] [--transient 500] [--population NAME] [--core-columns x,z] [--radius R] \
#         [--compile-ms 20] [--out dir] [--output run.json]
#     julia --project=examples examples/run_import.jl --smoke [--out dir]
#
# Inputs:  `<run_config.json>`: BMTK run config (manifest, components, networks, inputs, run; no circuit_config.json).
#          `--descriptor FILE`: the import descriptor (schema in the documentation page "GLIF import"). Without it a
#          `<run_config>.snn.yaml` next to the config is used if it exists, else the conservative default; when no
#          config is given, `sonata_config` of the descriptor names it. The command-line flags only override:
#          `--dt`, `--neurons-per-thread`, `--class-column COL` and `--merge LABEL,LABEL=CLASS` (classes are the values of a node-type column; the descriptor's
#          `population_by` otherwise),
#          `--weight-function NAME=syn_weight|syn_weight_nsyns`, `--threads` (checked against `-t`), `--trial`.
#          `$VARS` that the manifest leaves undefined are given by `--vars` (a JSON object) and `--var NAME=VALUE`
#          (names with or without `$`). `--spikes POP=FILE` replaces the spike input of the virtual population POP. The text
#          `{trial}` in any `--var` or `--spikes` value is replaced by `--trial` (a placeholder for datasets with one
#          spike file per trial).
#          Analysis (flags override the descriptor's `analysis:` block): `--population` is the SONATA population whose rates
#          are written (default: the one with most simulated neurons), `--core-columns` and `--radius` select the core
#          neurons (Euclidean norm of the node columns below the radius; every neuron is core when none is given),
#          `--transient` ms are dropped from the rates (default 0).
# Outputs: in `--out` (default: the current directory):
#          `run.json` (or `--output`): timers, peak RSS, counts, per-class median rates;
#          `rates.tsv`: per-neuron rate (Hz, spikes after the transient) of every simulated neuron of the analysed population:
#              class, SONATA population, node id, core flag, rate;
#          `spikes_core.h5`: SONATA spike file of the core neurons (population name as in the circuit);
#          `spikes_all.h5`: spikes of all simulated neurons.
#          The JSON is also printed (one line) on stdout.
#
# Timers (seconds, separate): `read` (read_circuit), `build` (build_network), `compile` (the first
# simulation of `--compile-ms` ms, which includes the JIT compilation of the step), `steady` (the rest
# of the duration, divided by its simulated seconds: `steady_per_simulated_second`). `peak_rss_mib` is
# the process peak (VmHWM); `rss_after_build_mib` is the resident size once the model is built.
#
# `--smoke` builds the synthetic fixture of the test suite and runs it. Compare with NEST with `compare_rates.jl`.
# Nothing here runs NEST or modifies the network files.

using SNNSonata
using SNNModels
using HDF5
using JSON
using Statistics
using Printf

if "--smoke" in ARGS
    include(joinpath(@__DIR__, "..", "test", "fixtures", "small_circuit.jl"))
    include(joinpath(@__DIR__, "..", "test", "fixtures", "glif_psc_network.jl"))
end

# ---------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------

function parse_arguments(args)
    options = Dict{String,Any}("dt" => nothing, "descriptor" => nothing, "duration" => nothing, "trial" => 0, "transient" => nothing,
                               "radius" => nothing, "core-columns" => nothing, "out" => pwd(), "population" => nothing, "compile-ms" => 20.0,
                               "vars" => Dict{String,Any}(), "spikes" => Dict{String,String}(),
                               "merge" => Dict{String,String}(), "weight-functions" => Dict{String,Symbol}(), "class-column" => nothing, "smoke" => false, "threads" => nothing,
                               "output" => nothing, "neurons-per-thread" => nothing, "config" => nothing)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--smoke"
            options["smoke"] = true
        elseif startswith(arg, "--")
            i < length(args) || error("option $arg needs a value")
            value = args[i += 1]
            key = arg[3:end]
            if key == "var"
                name, text = split(value, "="; limit = 2)
                options["vars"][lstrip(name, '$')] = text
            elseif key == "vars"
                for (name, text) in JSON.parsefile(value)
                    options["vars"][lstrip(String(name), '$')] = text
                end
            elseif key == "spikes"
                name, text = split(value, "="; limit = 2)
                options["spikes"][String(name)] = String(text)
            elseif key == "weight-function"
                name, mode = split(value, "="; limit = 2)
                options["weight-functions"][String(name)] = Symbol(mode)
            elseif key == "merge"
                labels, class = split(value, "="; limit = 2)
                for label in split(labels, ",")
                    options["merge"][String(label)] = String(class)
                end
            elseif key == "core-columns"
                options[key] = String.(split(value, ","))
            elseif key in ("dt", "duration", "transient", "radius", "compile-ms")
                options[key] = parse(Float64, value)
            elseif key == "neurons-per-thread"
                options[key] = value == "auto" ? "auto" : parse(Int, value)
            elseif key in ("trial", "threads")
                options[key] = parse(Int, value)
            elseif haskey(options, key)
                options[key] = value
            else
                error("unknown option --$key")
            end
        else
            options["config"] = arg
        end
        i += 1
    end
    options["smoke"] || options["config"] !== nothing || options["descriptor"] !== nothing ||
        error("usage: run_import.jl [<run_config.json>] [--descriptor FILE] [options]")
    return options
end

# Layout of the spike file of virtual population `pop` from the descriptor (`:auto` without one).
function input_layout(descriptor, pop)
    descriptor === nothing && return :auto
    format = get(descriptor.inputs, pop, nothing)
    return format === nothing ? :auto : format == "sonata_spikes" ? :sonata : :bmtk_legacy
end

with_trial(text, trial) = replace(String(text), "{trial}" => string(trial))

# JSON has no NaN or Inf: non-finite numbers become null, recursively.
json_safe(x::AbstractFloat) = isfinite(x) ? x : nothing
json_safe(x::AbstractDict) = Dict(k => json_safe(v) for (k, v) in x)
json_safe(x::AbstractVector) = [json_safe(v) for v in x]
json_safe(x) = x

# ---------------------------------------------------------------------------------------
# Process memory (Linux)
# ---------------------------------------------------------------------------------------

# `VmHWM` (peak) or `VmRSS` (current) of this process, MiB; NaN where /proc is missing.
function proc_mib(field)
    isfile("/proc/self/status") || return NaN
    for line in eachline("/proc/self/status")
        startswith(line, field * ":") && return parse(Float64, split(line)[2]) / 1024
    end
    return NaN
end

# ---------------------------------------------------------------------------------------
# Statistics and spikes
# ---------------------------------------------------------------------------------------

# Firing rate (Hz) of each id of `ids` from spikes after `transient` ms of a run of `duration` ms.
function node_rates(spikes::PopulationSpikes, ids::AbstractVector{<:Integer}, duration, transient)
    index = Dict(id => i for (i, id) in enumerate(ids))
    counts = zeros(Int, length(ids))
    for (id, t) in zip(spikes.node_ids, spikes.timestamps)
        t >= transient || continue
        i = get(index, id, 0)
        i > 0 && (counts[i] += 1)
    end
    return counts ./ ((duration - transient) / 1000)
end

# Core flags of the nodes of a population: the Euclidean norm of the node columns `columns` (read from the groups) is
# below `radius`. Every node is core when there are no columns or no radius, or when a node's group lacks a column.
function core_flags(circuit, population, columns, radius)
    pop = circuit.nodes[population]
    core = trues(length(pop.node_id))
    (isempty(columns) || radius === nothing) && return Dict(id => true for id in pop.node_id)
    for i in eachindex(core)
        group = get(pop.groups, pop.node_group_id[i], nothing)
        group === nothing && continue
        all(c -> haskey(group, c), columns) || continue
        j = pop.node_group_index[i] + 1                     # SONATA group indices are 0-based
        core[i] = sqrt(sum(abs2(group[c][j]) for c in columns)) < radius
    end
    return Dict(id => c for (id, c) in zip(pop.node_id, core))
end

# Set `neurons_per_thread` of SNNModels: `"auto"` tunes it (skipped with one thread, where nothing can be measured and
# the tuner's table is NaN), an integer sets it. Fills `result`.
function apply_neurons_per_thread!(result, model, npt, nthreads)
    if npt == "auto" && nthreads == 1
        SNNModels.set_neurons_per_thread!(0)
        result["neurons_per_thread_tuning"] = "skipped: single thread"
    elseif npt == "auto"
        result["neurons_per_thread_tuning_seconds"] = @elapsed rows = SNNModels.set_optimal_neurons_per_thread!(model)
        result["neurons_per_thread_tuning"] = [Dict(String(k) => v for (k, v) in pairs(r)) for r in rows]
    else
        SNNModels.set_neurons_per_thread!(npt)
    end
    return result
end

# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------

function main(args)
    options = parse_arguments(args)
    # The descriptor: `--descriptor`, else the file next to the config.
    descriptor_path = options["descriptor"]
    if descriptor_path === nothing && options["config"] !== nothing
        descriptor_path = find_descriptor(options["config"])
    end
    descriptor = descriptor_path === nothing ? nothing : read_descriptor(descriptor_path)
    if options["config"] === nothing && !options["smoke"]
        descriptor.sonata_config === nothing && error("no run config: give it or set sonata_config in the descriptor")
        options["config"] = descriptor.sonata_config
    end
    options["smoke"] && (descriptor = nothing)
    dt = something(options["dt"], descriptor === nothing ? nothing : descriptor.dt, 0.25)
    out = mkpath(options["out"])
    trial = options["trial"]
    nthreads = Threads.nthreads()
    options["threads"] === nothing || options["threads"] == nthreads ||
        error("--threads $(options["threads"]) but Julia runs $nthreads threads: start julia with -t $(options["threads"])")

    config, variables = options["config"], Dict{String,Any}(k => with_trial(v, trial) for (k, v) in options["vars"])
    if options["smoke"]
        fx = write_glif_psc_network(mktempdir(); n_v1 = 2000, n_lgn = 400, n_bkg = 20, k_v1 = 30, k_lgn = 15,
                                    k_bkg = 5, n_types = 6, tstop = 1000.0, dt, classes = :by_base, variants = true,
                                    lgn_multi = true)
        config, variables = fx.config, JSON.parsefile(fx.variables)
        options["duration"] === nothing && (options["duration"] = 1000.0)
        options["transient"] === nothing && (options["transient"] = 100.0)
        options["class-column"] = "pop_name"             # the fixture names its classes in this node-type column
    end
    analysis = descriptor === nothing ? nothing : descriptor.analysis
    options["transient"] = something(options["transient"], analysis === nothing ? nothing : analysis.transient, 0.0)
    core_columns = something(options["core-columns"], analysis === nothing ? String[] : analysis.core_columns)
    core_radius = options["radius"] !== nothing ? options["radius"] : (analysis === nothing ? nothing : analysis.core_radius)

    result = Dict{String,Any}("dt" => dt, "threads" => nthreads, "trial" => trial, "config" => config,
                              "descriptor" => descriptor_path)
    result["read_seconds"] = @elapsed circuit = read_circuit(config; variables)
    duration = options["duration"] === nothing ? something(SNNSonata._run_value(circuit, "tstop"), 3000.0) :
               options["duration"]
    result["duration_ms"] = duration
    result["transient_ms"] = options["transient"]

    spikes = isempty(options["spikes"]) ? nothing :
             Dict{String,PopulationSpikes}(pop => read_spikes(with_trial(file, trial); population = pop,
                                                              layout = input_layout(descriptor, pop))[pop]
                                           for (pop, file) in options["spikes"])
    result["build_seconds"] = @elapsed net = build_network(circuit; dt, spikes, descriptor, merge_classes = options["merge"],
                                                 class_column = options["class-column"],
                                                 weight_functions = options["weight-functions"])
    result["rss_after_build_mib"] = proc_mib("VmRSS")
    npt = options["neurons-per-thread"]
    npt === nothing && descriptor !== nothing && descriptor.neurons_per_thread !== nothing &&
        (npt = descriptor.neurons_per_thread === :auto ? "auto" : descriptor.neurons_per_thread)
    npt === nothing && (npt = Threads.nthreads() > 1 ? "auto" : 0)          # default: auto when threaded
    apply_neurons_per_thread!(result, net.model, npt, nthreads)
    result["neurons_per_thread_requested"] = string(npt)
    result["neurons_per_thread"] = SNNModels.neurons_per_thread()
    result["julia_threads"] = Threads.nthreads()

    # Counts.
    simulated = [key for key in keys(net.model.pop) if !(net.model.pop[key] isa SNNModels.Identity)]
    result["populations"] = length(net.model.pop)
    result["simulated_populations"] = length(simulated)
    result["population_sizes"] = Dict(String(k) => Int(net.model.pop[k].N) for k in sort!(simulated))
    result["synapse_objects"] = length(net.model.syn)
    result["synapses_stored"] = sum(length(s.W) for s in values(net.model.syn))
    histogram = Dict{Int,Int}()
    for r in values(net.report), (steps, count) in get(r, "delay_steps", Dict{Int,Int}())
        histogram[steps] = get(histogram, steps, 0) + count
    end
    result["delay_steps_histogram"] = Dict(string(k) => v for (k, v) in sort!(collect(histogram)))
    result["max_delay_steps"] = maximum((get(r, "max_delay_steps", 0) for r in values(net.report)); init = 0)
    result["edge_report"] = Dict(name => Dict(k => v for (k, v) in r if k != "delay_steps")
                                 for (name, r) in net.report)

    # Record the spikes of the simulated populations only (the relays of LGN and background are not needed).
    population = options["population"]
    population === nothing && analysis !== nothing && (population = analysis.population)
    if population === nothing                       # the SONATA population with most simulated neurons
        size_of = Dict{String,Int}()
        for key in simulated
            sonata = net.node_map[key][1]
            size_of[sonata] = get(size_of, sonata, 0) + Int(net.model.pop[key].N)
        end
        population = first(sort!(collect(keys(size_of)); by = k -> (-size_of[k], k)))
    end
    result["population"] = population
    result["core_columns"] = core_columns
    result["core_radius"] = core_radius
    for key in simulated
        monitor!(net.model.pop[key], [:fire]; monitor_rate = 10SNNModels.Hz)
    end

    # First simulation: includes the compilation of the step.
    compile_ms = min(options["compile-ms"], duration)
    result["compile_seconds"] = @elapsed sim!(net.model, compile_ms; dt = Float32(dt))
    steady_ms = duration - compile_ms
    result["steady_seconds"] = steady_ms > 0 ? (@elapsed sim!(net.model, steady_ms; dt = Float32(dt))) : NaN
    result["steady_per_simulated_second"] = result["steady_seconds"] / (steady_ms / 1000)
    result["peak_rss_mib"] = proc_mib("VmHWM")

    # Spikes and rates.
    all_path = joinpath(out, "spikes_all.h5")
    write_spikes(all_path, net; overwrite = true)
    mine = read_spikes(all_path)
    cores = core_flags(circuit, population, core_columns, core_radius)
    ids = sort!(collect(keys(cores)))
    spikes_pop = mine[population]
    rates = node_rates(spikes_pop, ids, duration, options["transient"])
    rate_of = Dict(id => r for (id, r) in zip(ids, rates))
    core_ids = [id for id in ids if cores[id]]
    keep = [cores[id] for id in spikes_pop.node_ids]
    write_spikes(joinpath(out, "spikes_core.h5"),
                 Dict(population => PopulationSpikes(spikes_pop.node_ids[keep], spikes_pop.timestamps[keep]));
                 overwrite = true)

    class_of = Dict{Int,String}()
    for key in simulated
        sonata, node_ids = net.node_map[key]
        sonata == population && for id in node_ids
            class_of[id] = String(key)
        end
    end
    open(joinpath(out, "rates.tsv"), "w") do io
        println(io, "class\tpopulation\tnode_id\tcore\trate_hz")
        for id in ids
            println(io, class_of[id], "\t", population, "\t", id, "\t", cores[id] ? 1 : 0, "\t", rate_of[id])
        end
    end
    core_rates = [rate_of[id] for id in core_ids]
    result["core_neurons"] = length(core_ids)
    result["spikes_core"] = count(keep)
    result["median_rate_core_hz"] = median(core_rates)
    result["mean_rate_core_hz"] = mean(core_rates)
    result["median_rate_per_class_core_hz"] = Dict(
        cls => median([rate_of[id] for id in core_ids if class_of[id] == cls])
        for cls in sort!(unique(values(class_of))) if any(id -> class_of[id] == cls, core_ids))
    result["median_rate_per_class_all_hz"] = Dict(
        cls => median([rate_of[id] for id in ids if class_of[id] == cls]) for cls in sort!(unique(values(class_of))))

    output = something(options["output"], joinpath(out, "run.json"))
    open(output, "w") do io
        JSON.print(io, json_safe(result), 2)
    end
    println(JSON.json(json_safe(Dict(k => v for (k, v) in result if k != "edge_report"))))
    return result
end

isdefined(@__MODULE__, :RUN_IMPORT_NO_MAIN) || main(ARGS)      # tests define RUN_IMPORT_NO_MAIN
