# Compare the per-neuron firing rates of a `run_import.jl` run with the NEST spikes of the same simulation.
#
# Run:
#     julia --project=examples examples/compare_rates.jl <run_dir> <nest_spikes.h5> \
#         [--population NAME] [--output compare.json]
#
# Inputs:  `<run_dir>`: output directory of run_import.jl (`rates.tsv`, `run.json`); the analysed population and the core
#          neurons are those of that run (descriptor `analysis:` block or its flags);
#          `<nest_spikes.h5>`: SONATA spike file written by NEST for the same trial. The window is
#          that of the run: spikes after `transient_ms`, run length `duration_ms`. The class of every
#          node id is read from `rates.tsv`.
# Outputs: `compare.json` in the run directory (or `--output`) and a text table on stdout.
#
# ---------------------------------------------------------------------------------------
# CRITERION, fixed before the comparison is run
# ---------------------------------------------------------------------------------------
# Spearman correlation of the per-neuron firing rates of the core neurons between SNNModels and NEST
# >= 0.9: "matches NEST activity". Below 0.9 the run is reported as not matching, whatever the
# value. The table of per-class median rates (SNNModels against NEST, with the ratio) is reported
# without a threshold.

using SNNSonata
using JSON
using Statistics
using Printf

# JSON has no NaN or Inf: non-finite numbers become null, recursively.
json_safe(x::AbstractFloat) = isfinite(x) ? x : nothing
json_safe(x::AbstractDict) = Dict(k => json_safe(v) for (k, v) in x)
json_safe(x::AbstractVector) = [json_safe(v) for v in x]
json_safe(x) = x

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

function read_rates(path)
    lines = readlines(path)
    header = split(lines[1], '\t')
    column = Dict(name => i for (i, name) in enumerate(header))
    rows = [split(line, '\t') for line in lines[2:end] if !isempty(line)]
    return (class = [String(r[column["class"]]) for r in rows],
            id = [parse(Int, r[column["node_id"]]) for r in rows],
            core = [r[column["core"]] == "1" for r in rows],
            rate = [parse(Float64, r[column["rate_hz"]]) for r in rows])
end

function main(args)
    positional = String[]
    options = Dict{String,String}()
    i = 1
    while i <= length(args)
        if startswith(args[i], "--")
            i < length(args) || error("option $(args[i]) needs a value")
            options[args[i][3:end]] = args[i += 1]
        else
            push!(positional, args[i])
        end
        i += 1
    end
    length(positional) == 2 || error("usage: compare_rates.jl <run_dir> <nest_spikes.h5> [options]")
    run_dir, nest_path = positional
    run = JSON.parsefile(joinpath(run_dir, "run.json"))
    population = get(options, "population", get(run, "population", nothing))
    population === nothing && error("the run does not name its population: pass --population")
    duration, transient = Float64(run["duration_ms"]), Float64(run["transient_ms"])
    mine = read_rates(joinpath(run_dir, "rates.tsv"))
    nest = read_spikes(nest_path; population)[population]
    index = Dict(id => k for (k, id) in enumerate(mine.id))
    counts = zeros(Int, length(mine.id))
    for (id, t) in zip(nest.node_ids, nest.timestamps)
        t >= transient || continue
        k = get(index, id, 0)
        k > 0 && (counts[k] += 1)
    end
    nest_rate = counts ./ ((duration - transient) / 1000)

    core = mine.core
    rho = spearman(mine.rate[core], nest_rate[core])
    result = Dict{String,Any}("population" => population, "core_neurons" => count(core),
                              "spearman_rates_core" => rho, "criterion" => 0.9, "matches_nest_activity" => rho >= 0.9,
                              "snn_mean_rate_core_hz" => mean(mine.rate[core]), "nest_mean_rate_core_hz" => mean(nest_rate[core]),
                              "snn_median_rate_core_hz" => median(mine.rate[core]),
                              "nest_median_rate_core_hz" => median(nest_rate[core]))
    table = Dict{String,Any}[]
    for cls in sort!(unique(mine.class))
        mask = core .& (mine.class .== cls)
        any(mask) || continue
        snn_med, nest_med = median(mine.rate[mask]), median(nest_rate[mask])
        push!(table, Dict("class" => cls, "neurons" => count(mask), "snn_median_hz" => snn_med,
                          "nest_median_hz" => nest_med, "ratio" => nest_med > 0 ? snn_med / nest_med : NaN,
                          "spearman" => spearman(mine.rate[mask], nest_rate[mask])))
    end
    result["per_class"] = table

    output = get(options, "output", joinpath(run_dir, "compare.json"))
    open(io -> JSON.print(io, json_safe(result), 2), output, "w")
    @printf("Spearman of per-neuron rates (core, %d neurons): %.4f  (criterion >= 0.9: %s)\n", count(core), rho,
            rho >= 0.9 ? "MATCH" : "NO MATCH")
    @printf("mean rate core: SNN %.3f Hz, NEST %.3f Hz; median: SNN %.3f Hz, NEST %.3f Hz\n",
            result["snn_mean_rate_core_hz"], result["nest_mean_rate_core_hz"],
            result["snn_median_rate_core_hz"], result["nest_median_rate_core_hz"])
    @printf("%-14s %8s %10s %10s %8s %9s\n", "class", "neurons", "SNN med", "NEST med", "ratio", "spearman")
    for row in table
        @printf("%-14s %8d %10.3f %10.3f %8.3f %9.3f\n", row["class"], row["neurons"], row["snn_median_hz"],
                row["nest_median_hz"], row["ratio"], row["spearman"])
    end
    return result
end

main(ARGS)
