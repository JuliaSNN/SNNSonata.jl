# Spike-train statistics used to compare two simulations of the same network.
#
# Inputs:  spike trains as `Vector{Vector{Float64}}` (one sorted vector of times in ms per
#          node), the duration in ms, and groups of node indices (e.g. node types).
# Outputs: a NamedTuple of numbers per simulation (`summarise`) and the comparison of two
#          of them (`compare`).
#
# Everything is plain Julia (Statistics only); nothing here depends on SNNModels or SONATA.

using Statistics

# ---------------------------------------------------------------------------------------
# Spike trains from (node id, time) lists
# ---------------------------------------------------------------------------------------

"""
    spike_trains(node_ids, times, nodes) -> Vector{Vector{Float64}}

Sorted spike times of each node in `nodes` (a vector of node ids; position = node index).
"""
function spike_trains(node_ids::AbstractVector{<:Integer}, times::AbstractVector{<:Real},
                      nodes::AbstractVector{<:Integer})
    position = Dict(id => i for (i, id) in enumerate(nodes))
    trains = [Float64[] for _ in nodes]
    for (id, t) in zip(node_ids, times)
        push!(trains[position[id]], Float64(t))
    end
    foreach(sort!, trains)
    return trains
end

# ---------------------------------------------------------------------------------------
# Single-train statistics
# ---------------------------------------------------------------------------------------

# Coefficient of variation of the inter-spike intervals; `NaN` below `min_spikes` spikes.
function cv_isi(train::AbstractVector{<:Real}; min_spikes::Int = 3)
    length(train) < min_spikes && return NaN
    intervals = diff(train)
    return std(intervals) / mean(intervals)
end

# Spike counts of one train in bins of `bin` ms over [0, duration).
function binned_counts(train::AbstractVector{<:Real}, duration::Real, bin::Real)
    nbins = round(Int, duration / bin)
    counts = zeros(Float64, nbins)
    for t in train
        index = floor(Int, t / bin) + 1
        1 <= index <= nbins && (counts[index] += 1)
    end
    return counts
end

# ---------------------------------------------------------------------------------------
# Population statistics
# ---------------------------------------------------------------------------------------

# Mean of the finite entries (NaN when there are none).
finite_mean(x) = (y = filter(isfinite, x); isempty(y) ? NaN : mean(y))

# Mean Pearson correlation over all node pairs of the binned spike counts; nodes whose
# counts do not vary have no defined correlation and are left out.
function mean_pairwise_correlation(trains, duration::Real, bin::Real)
    counts = [binned_counts(train, duration, bin) for train in trains]
    varying = [c for c in counts if std(c) > 0]
    length(varying) < 2 && return NaN
    matrix = reduce(hcat, varying)                 # bins x nodes
    correlation = cor(matrix)
    n = size(correlation, 1)
    return (sum(correlation) - n) / (n * (n - 1))  # off-diagonal mean
end

# Pearson correlation between the summed (population) counts of two simulations.
function population_psth_correlation(trains_a, trains_b, duration::Real, bin::Real)
    psth(trains) = sum(binned_counts(train, duration, bin) for train in trains)
    return cor(psth(trains_a), psth(trains_b))
end

# Fraction of the spikes of `reference` that have a spike of the same node in `other`
# within `window` ms (spike-by-spike agreement, informational only).
function coincidence_fraction(reference, other, window::Real)
    matched, total = 0, 0
    for (ref_train, other_train) in zip(reference, other)
        for t in ref_train
            total += 1
            i = searchsortedfirst(other_train, t - window)
            matched += (i <= length(other_train) && other_train[i] <= t + window)
        end
    end
    return total == 0 ? NaN : matched / total
end

# Mean signed time difference (other - reference, ms) over the spikes of `reference` that
# have a spike of the same node in `other` within `window` ms (nearest one is used).
function mean_offset(reference, other, window::Real)
    offsets = Float64[]
    for (ref_train, other_train) in zip(reference, other)
        for t in ref_train
            i = searchsortedfirst(other_train, t - window)
            i <= length(other_train) && other_train[i] <= t + window && push!(offsets, other_train[i] - t)
        end
    end
    return isempty(offsets) ? NaN : mean(offsets)
end

# ---------------------------------------------------------------------------------------
# Summary of one simulation
# ---------------------------------------------------------------------------------------

"""
    summarise(trains, groups, duration; bin = 100.0) -> NamedTuple

`groups` maps a group name (e.g. "e", "i") to the node indices of that group. Returns total
spikes, the rate (Hz) per group and overall, the mean CV-ISI (nodes with >= 3 spikes), the
per-node spike counts and the mean pairwise count correlation in `bin`-ms bins.
"""
function summarise(trains, groups::AbstractDict, duration::Real; bin::Real = 100.0)
    counts = Float64[length(train) for train in trains]
    seconds = duration / 1000
    rate_by_group = Dict(name => sum(counts[idx]) / (length(idx) * seconds) for (name, idx) in groups)
    cvs = [cv_isi(train) for train in trains]
    return (total = Int(sum(counts)),
            rate = sum(counts) / (length(trains) * seconds),
            rate_by_group = rate_by_group,
            mean_cv = finite_mean(cvs),
            cv_nodes = count(isfinite, cvs),
            counts = counts,
            pairwise_correlation = mean_pairwise_correlation(trains, duration, bin))
end

"""
    compare(candidate_trains, reference_trains, candidate, reference, duration; psth_bin = 50.0)

Numbers that compare two simulations (`candidate`, `reference` are `summarise` results):
relative differences of total and group rates, CV difference, node-count correlation,
correlation difference, population PSTH correlation, the fraction of reference spikes with a
candidate spike within 1 ms and the mean signed offset of those pairs.
"""
function compare(candidate_trains, reference_trains, candidate, reference, duration::Real;
                 psth_bin::Real = 50.0)
    relative(a, b) = (a - b) / b
    return (total_relative = relative(candidate.total, reference.total),
            group_relative = Dict(name => relative(candidate.rate_by_group[name], reference.rate_by_group[name])
                                  for name in keys(reference.rate_by_group)),
            cv_difference = candidate.mean_cv - reference.mean_cv,
            node_count_correlation = cor(candidate.counts, reference.counts),
            pairwise_correlation_difference = candidate.pairwise_correlation - reference.pairwise_correlation,
            psth_correlation = population_psth_correlation(candidate_trains, reference_trains, duration, psth_bin),
            coincidence_1ms = coincidence_fraction(reference_trains, candidate_trains, 1.0),
            offset_ms = mean_offset(reference_trains, candidate_trains, 1.0))
end
