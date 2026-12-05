# Import the BMTK/SONATA point-neuron network `small_nll` (NEST `glif_psc_double_alpha`),
# run it in SNNModels, time it and compare its activity with the NEST spikes of the same trial.
#
# Run (one process; threads from JULIA_NUM_THREADS, see run_small_nll.sbatch):
#     julia --project=examples -t $JULIA_NUM_THREADS examples/glif_psc_import/run_small_nll.jl \
#         <run_config.json> [--vars vars.json] [--var NAME=VALUE ...] [--dt 0.25] [--tstop 3000] \
#         [--reps 3] [--nest-spikes nest_spikes.h5] [--transient 500] [--radius 100] \
#         [--out dir] [--population v1]
#     julia --project=examples examples/glif_psc_import/run_small_nll.jl --smoke [--out dir]
#
# Inputs:  `<run_config.json>`: BMTK run config (manifest, components, networks, inputs, run;
#          no circuit_config.json). Its `$VARS` that the manifest does not define are given by
#          `--vars` (a JSON object) and `--var NAME=VALUE`; the names are written with or
#          without the leading `$`. `--nest-spikes`: SONATA spike file written by NEST for the
#          same trial. Core neurons are those with sqrt(x^2 + z^2) < `--radius` um (x, z from
#          the V1 nodes file; the whole population when the columns are missing).
#          `--smoke`: generate the synthetic fixture (test/fixtures) and run on it; no NEST
#          comparison.
# Outputs: in `--out` (default: the current directory) `spikes.h5` (SONATA spike file of the
#          last repetition) and `timings.json`, one line also printed to stdout:
#          timings (read, build, compile, wall seconds per repetition and per simulated
#          second, median and spread), peak RSS, the delay histogram in steps of the run dt
#          (and the maximum delay), counts, rates and, with NEST spikes, the comparison.
#
# ---------------------------------------------------------------------------------------
# CRITERION, fixed before the comparison is run
# ---------------------------------------------------------------------------------------
# Spearman correlation of the per-neuron firing rates (core neurons, spikes after
# `--transient` ms) between SNNModels and NEST >= 0.9: "matches NEST activity". Below 0.9 the
# run is reported as not matching, whatever the value. Per-type median rates, mean rates and
# the mean CV-ISI are reported next to it without a threshold.
#
# Nothing here runs NEST or modifies the network files.

using SNNSonata
using SNNModels
using HDF5
using JSON
using Statistics
using Printf
using Random

# The synthetic fixture of `--smoke`, included at top level so that main sees its functions.
if "--smoke" in ARGS
    include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "small_circuit.jl"))
    include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "glif_psc_network.jl"))
end

# ---------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------

# Options of the command line as a Dict; `vars` collects the `--var NAME=VALUE` pairs.
function parse_arguments(args)
    options = Dict{String,Any}("dt" => 0.25, "tstop" => nothing, "reps" => 3, "transient" => 500.0,
                               "radius" => 100.0, "out" => pwd(), "population" => "v1",
                               "vars" => Dict{String,Any}(), "smoke" => false,
                               "nest-spikes" => nothing, "config" => nothing)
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
            elseif key in ("dt", "tstop", "transient", "radius")
                options[key] = parse(Float64, value)
            elseif key == "reps"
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
    options["smoke"] || options["config"] !== nothing || error("usage: run_small_nll.jl <run_config.json> [options]")
    return options
end

# ---------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------

# Average ranks (ties share the mean rank).
function ranks(x::AbstractVector{<:Real})
    order = sortperm(x)
    r = zeros(Float64, length(x))
    i = 1
    while i <= length(x)
        j = i
        while j < length(x) && x[order[j+1]] == x[order[i]]
            j += 1
        end
        r[order[i:j]] .= (i + j) / 2
        i = j + 1
    end
    return r
end

# Spearman correlation; NaN when one side is constant.
spearman(a, b) = cor(ranks(a), ranks(b))

# Firing rate (Hz) of each node of `ids` from spike (id, time) pairs after `transient` ms.
function node_rates(spikes::PopulationSpikes, ids::AbstractVector{<:Integer}, tstop, transient)
    index = Dict(id => i for (i, id) in enumerate(ids))
    counts = zeros(Int, length(ids))
    for (id, t) in zip(spikes.node_ids, spikes.timestamps)
        t >= transient || continue
        i = get(index, id, 0)
        i > 0 && (counts[i] += 1)
    end
    return counts ./ ((tstop - transient) / 1000)
end

# Mean CV of the inter-spike intervals of the nodes with at least 3 spikes after `transient`.
function mean_cv_isi(spikes::PopulationSpikes, ids, transient)
    trains = Dict(id => Float64[] for id in ids)
    for (id, t) in zip(spikes.node_ids, spikes.timestamps)
        t >= transient && haskey(trains, id) && push!(trains[id], t)
    end
    cvs = Float64[]
    for train in values(trains)
        length(train) >= 3 || continue
        isi = diff(sort(train))
        push!(cvs, std(isi) / mean(isi))
    end
    return isempty(cvs) ? NaN : mean(cvs)
end

# ---------------------------------------------------------------------------------------
# Network files
# ---------------------------------------------------------------------------------------

# Node ids, node type ids and core flags of a node population, from the circuit (the columns x
# and z of the node groups; every node is core when they are missing).
function node_attributes(circuit, population, radius)
    pop = circuit.nodes[population]
    n = length(pop.node_id)
    core = trues(n)
    for i in 1:n
        group = get(pop.groups, pop.node_group_id[i], nothing)
        group === nothing && continue
        (haskey(group, "x") && haskey(group, "z")) || continue
        j = pop.node_group_index[i] + 1          # SONATA group indices are 0-based
        core[i] = hypot(group["x"][j], group["z"][j]) < radius
    end
    return (ids = pop.node_id, type_ids = pop.node_type_id, core = core)
end

# ---------------------------------------------------------------------------------------
# Delay histogram of the run
# ---------------------------------------------------------------------------------------

# Delay histogram in steps, summed over the edge populations of the report.
function delay_histogram(report)
    histogram = Dict{Int,Int}()
    for stats in values(report)
        for (steps, count) in get(stats, "delay_steps", Dict{Int,Int}())
            histogram[steps] = get(histogram, steps, 0) + count
        end
    end
    return histogram
end

# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------

function main(args)
    options = parse_arguments(args)
    dt = options["dt"]
    out = mkpath(options["out"])

    config, variables = options["config"], options["vars"]
    if options["smoke"]
        fx = write_glif_psc_network(mktempdir(); n_v1 = 2000, n_lgn = 400, n_bkg = 20, k_v1 = 30,
                                    k_lgn = 15, k_bkg = 5, n_types = 6, tstop = 1000.0, dt)
        config, variables = fx.config, JSON.parsefile(fx.variables)
        options["tstop"] === nothing && (options["tstop"] = 1000.0)
        options["transient"] = 100.0
    end

    timings = Dict{String,Any}("dt" => dt, "threads" => Threads.nthreads())

    timings["read_seconds"] = @elapsed circuit = read_circuit(config; variables)
    tstop = options["tstop"] === nothing ? something(SNNSonata._run_value(circuit, "tstop"), 3000.0) : options["tstop"]
    timings["tstop"] = tstop

    # Compile: a throwaway build and a short simulation.
    timings["compile_seconds"] = @elapsed begin
        warm = build_network(circuit; dt)
        monitor!(warm.model.pop, [:fire])
        sim!(warm.model, 10 * dt; dt = Float32(dt))
    end
    warm = nothing
    GC.gc()

    # Repetitions on fresh builds: the stimuli are tied to the absolute time.
    build_seconds, wall_seconds = Float64[], Float64[]
    net = nothing
    for _ in 1:options["reps"]
        net = nothing
        GC.gc()
        push!(build_seconds, @elapsed net = build_network(circuit; dt))
        monitor!(net.model.pop, [:fire])
        push!(wall_seconds, @elapsed sim!(net.model, tstop; dt = Float32(dt)))
    end
    timings["build_seconds"] = build_seconds
    timings["wall_seconds"] = wall_seconds
    per_second = wall_seconds ./ (tstop / 1000)
    timings["wall_per_simulated_second_median"] = median(per_second)
    timings["wall_per_simulated_second_min"] = minimum(per_second)
    timings["wall_per_simulated_second_max"] = maximum(per_second)
    histogram = delay_histogram(net.report)
    timings["delay_steps_histogram"] = Dict(string(k) => v for (k, v) in sort!(collect(histogram)))
    timings["max_delay_steps"] = isempty(histogram) ? 0 : maximum(keys(histogram))
    timings["synapse_objects"] = length(net.model.syn)
    timings["synapses_stored"] = sum(length(s.W) for s in values(net.model.syn))
    timings["peak_rss_mib"] = Sys.maxrss() / 2^20

    spikes_path = joinpath(out, "spikes.h5")
    write_spikes(spikes_path, net; overwrite = true)

    # Activity and comparison with NEST.
    population = options["population"]
    mine = read_spikes(spikes_path; population = population)[population]
    attributes = node_attributes(circuit, population, options["radius"])
    ids = attributes === nothing ? sort!(unique(mine.node_ids)) : attributes.ids
    core = attributes === nothing ? trues(length(ids)) : attributes.core
    core_ids = ids[core]
    transient = options["transient"]
    rates = node_rates(mine, core_ids, tstop, transient)
    timings["core_neurons"] = length(core_ids)
    timings["spikes"] = length(mine.timestamps)
    timings["mean_rate_hz"] = mean(rates)
    timings["mean_cv_isi"] = mean_cv_isi(mine, core_ids, transient)

    if options["nest-spikes"] !== nothing
        nest = read_spikes(options["nest-spikes"]; population = population)[population]
        nest_rates = node_rates(nest, core_ids, tstop, transient)
        rho = spearman(rates, nest_rates)
        timings["nest"] = Dict{String,Any}("mean_rate_hz" => mean(nest_rates), "mean_cv_isi" => mean_cv_isi(nest, core_ids, transient),
                               "spikes" => length(nest.timestamps), "spearman_rates" => rho,
                               "matches_nest_activity" => rho >= 0.9)
        if attributes !== nothing && attributes.type_ids !== nothing
            types = attributes.type_ids[core]
            per_type = Dict{String,Any}()
            for t in sort!(unique(types))
                mask = types .== t
                per_type[string(t)] = Dict("snn_median_hz" => median(rates[mask]),
                                           "nest_median_hz" => median(nest_rates[mask]), "neurons" => count(mask))
            end
            timings["nest"]["per_type_median_rate"] = per_type
        end
    end

    open(joinpath(out, "timings.json"), "w") do io
        JSON.print(io, timings)
    end
    println(JSON.json(timings))
    return timings
end

main(ARGS)
