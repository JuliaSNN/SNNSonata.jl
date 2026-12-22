# SONATA spike files: `PopulationSpikes`, `read_spikes`, `write_spikes`.
#
# Inputs:  a spike-file path (reading); a Dict of population name => `PopulationSpikes`
#          (writing).
# Outputs: `Dict{String,PopulationSpikes}` (reading); the written file path (writing).
#
# Layout (SONATA spec, "Spike file"): `/spikes/<pop>/timestamps` (Float64, attribute
# `units`), `/spikes/<pop>/node_ids` (UInt64), attribute `sorting` on `/spikes/<pop>`.
# The legacy BMTK layout (`/spikes/gids`, `/spikes/timestamps`) is read, never written.

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

const _SORTINGS = (:none, :by_id, :by_time)

"""
    PopulationSpikes(node_ids, timestamps, sorting = :none, units = "ms")

Spikes of one SONATA node population: `node_ids` (0-based SONATA ids) and `timestamps`
(ms) of equal length, the `sorting` declared by the file (`:none`, `:by_id`, `:by_time`)
and the time `units`.

# Example
```jldoctest
julia> PopulationSpikes([0, 1], [0.5, 2.0])
PopulationSpikes(2 spikes, 2 nodes, sorting = none)
```
"""
struct PopulationSpikes
    node_ids::Vector{Int}
    timestamps::Vector{Float64}
    sorting::Symbol
    units::String

    function PopulationSpikes(node_ids::AbstractVector{<:Integer},
                              timestamps::AbstractVector{<:Real},
                              sorting::Symbol = :none, units::AbstractString = "ms")
        length(node_ids) == length(timestamps) ||
            throw(ArgumentError("node_ids and timestamps differ in length " *
                                "($(length(node_ids)) vs $(length(timestamps)))"))
        sorting in _SORTINGS ||
            throw(ArgumentError("sorting must be one of $_SORTINGS, got :$sorting"))
        any(<(0), node_ids) && throw(ArgumentError("node ids must be non-negative"))
        return new(Vector{Int}(node_ids), Vector{Float64}(timestamps), sorting, String(units))
    end
end

function Base.show(io::IO, s::PopulationSpikes)
    print(io, "PopulationSpikes($(length(s.node_ids)) spikes, ",
          "$(length(unique(s.node_ids))) nodes, sorting = $(s.sorting))")
end

# ---------------------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------------------

"""
    _sort_spikes(s, sorting) -> PopulationSpikes

`s` reordered as `sorting` asks. Sorts are stable: `:by_time` keeps the input order of
equal times; `:by_id` orders by (node id, time).
"""
function _sort_spikes(s::PopulationSpikes, sorting::Symbol)
    order = if sorting == :by_time
        sortperm(s.timestamps; alg = Base.Sort.DEFAULT_STABLE)
    elseif sorting == :by_id
        sortperm(collect(zip(s.node_ids, s.timestamps)); alg = Base.Sort.DEFAULT_STABLE)
    else
        collect(eachindex(s.node_ids))
    end
    return PopulationSpikes(s.node_ids[order], s.timestamps[order], sorting, s.units)
end

# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------

"""
    read_spikes(path; population = nothing, layout = :auto) -> Dict{String,PopulationSpikes}

Read a SONATA spike file. The layout is detected: for a legacy BMTK file (`/spikes/gids` and `/spikes/timestamps`, no population
subgroup, ms assumed) `population` names the
population the ids belong to and is required; for a current-layout file it selects one
population (an error if absent). Times in seconds are converted to ms. `layout = :sonata` or `:bmtk_legacy`
asserts the layout instead of detecting it (an error when the file has the other one).

# Example
```jldoctest
path = write_spikes(joinpath(mktempdir(), "spikes.h5"),
                    Dict("E" => PopulationSpikes([1, 0], [2.0, 0.5])))
read_spikes(path)["E"].timestamps

# output

2-element Vector{Float64}:
 0.5
 2.0
```
"""
function read_spikes(path::AbstractString; population::Union{Nothing,AbstractString} = nothing,
                     layout::Symbol = :auto)
    isfile(path) || throw(ArgumentError("spike file not found: $path"))
    layout in (:auto, :sonata, :bmtk_legacy) ||
        throw(ArgumentError("layout must be :auto, :sonata or :bmtk_legacy, got :$layout"))
    return h5open(path, "r") do file
        spikes = _group(file, "spikes", path)
        legacy = haskey(spikes, "gids")
        layout == :sonata && legacy && throw(ArgumentError(
            "$path: the file has the legacy BMTK layout /spikes/{gids,timestamps} but the format is sonata_spikes"))
        layout == :bmtk_legacy && !legacy && throw(ArgumentError(
            "$path: the file has no /spikes/gids but the format is bmtk_legacy_spikes"))
        if legacy
            return _read_legacy_spikes(spikes, path, population)
        end
        # Two layouts are accepted (auto-detected): SONATA `/spikes/<pop>/{node_ids,timestamps}` and the
        # old BMTK `/spikes/{gids,timestamps}`. Anything else is an error, not an empty result.
        if !isempty(keys(spikes)) && !any(name -> _has_group(spikes, name) && haskey(spikes[name], "node_ids"), keys(spikes))
            throw(ArgumentError("$path: unrecognised spike layout: /spikes holds $(join(sort!(collect(keys(spikes))), ", ")); " *
                                "expected /spikes/<population>/{node_ids,timestamps} (SONATA) or /spikes/{gids,timestamps} (BMTK)"))
        end
        return _read_population_spikes(spikes, path, population)
    end
end

# Legacy BMTK layout: ids and times directly under /spikes, no units (ms by convention).
function _read_legacy_spikes(spikes::HDF5.Group, path, population)
    population === nothing && throw(ArgumentError(
        "$path: legacy spike file without population: pass `population`"))
    ids = _read_ints(_dataset(spikes, "gids", path))
    times = _read_floats(_dataset(spikes, "timestamps", path))
    _check_spike_data(ids, times, "$path: /spikes")
    sorting = _read_sorting(spikes)
    return Dict(String(population) => PopulationSpikes(ids, times, sorting, "ms"))
end

# Current layout: one group per population.
function _read_population_spikes(spikes::HDF5.Group, path, population)
    names = [name for name in keys(spikes) if _has_group(spikes, name)]
    if population !== nothing
        population in names ||
            throw(ArgumentError("$path: no spike population $population (found $(join(names, ", ")))"))
        names = [String(population)]
    end

    result = Dict{String,PopulationSpikes}()
    for name in names
        result[name] = _read_one_population(_group(spikes, name, path), "$path: /spikes/$name")
    end
    return result
end

function _read_one_population(group::HDF5.Group, where::AbstractString)
    timestamps = _dataset(group, "timestamps", where)
    ids = _read_ints(_dataset(group, "node_ids", where))
    times = _read_floats(timestamps)
    _check_spike_data(ids, times, where)
    times = _to_milliseconds(times, _string_attribute(timestamps, "units"), where)
    return PopulationSpikes(ids, times, _read_sorting(group), "ms")
end

function _check_spike_data(ids, times, where)
    length(ids) == length(times) ||
        throw(ArgumentError("$where: node_ids and timestamps differ in length"))
    all(isfinite, times) || throw(ArgumentError("$where: non-finite timestamps"))
    return nothing
end

# Convert times to ms according to the `units` attribute.
function _to_milliseconds(times::Vector{Float64}, units, where)
    if units === nothing
        @warn "$where: timestamps have no units attribute, assuming ms"
        return times
    elseif units == "ms"
        return times
    elseif units == "s"
        @info "$where: timestamps in seconds converted to ms"
        return times .* 1000.0
    end
    throw(ArgumentError("$where: unsupported time units \"$units\" (expected ms or s)"))
end

# ---------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------

"""
    write_spikes(path, spikes; sorting = :by_time, overwrite = false) -> path

Write `spikes` (population name => `PopulationSpikes`) as a SONATA spike file, sorted as
requested (`:none`, `:by_id`, `:by_time`). An existing file is replaced only with
`overwrite = true`.

# Example
```jldoctest
path = joinpath(mktempdir(), "spikes.h5")
write_spikes(path, Dict("E" => PopulationSpikes([0, 1], [0.5, 2.0]))) == path

# output

true
```
"""
function write_spikes(path::AbstractString,
                      spikes::AbstractDict{<:AbstractString,PopulationSpikes};
                      sorting::Symbol = :by_time, overwrite::Bool = false)
    # Check everything before touching the file system.
    sorting in _SORTINGS ||
        throw(ArgumentError("sorting must be one of $_SORTINGS, got :$sorting"))
    foreach(_check_spike_population_name, keys(spikes))
    for (name, s) in spikes
        all(isfinite, s.timestamps) ||
            throw(ArgumentError("spike population $name: non-finite timestamps"))
    end
    ispath(path) && !overwrite &&
        throw(ArgumentError("$path exists: pass overwrite = true to replace it"))

    h5open(path, "w") do file
        _write_root_attributes!(file)
        # Always present, so that a file without populations still reads as a spike file.
        create_group(file, "spikes")
        for name in sort!(collect(keys(spikes)))
            _write_one_population(file, name, _sort_spikes(spikes[name], sorting))
        end
    end
    return path
end

# A `/spikes/gids` group would make the file read back as the legacy BMTK layout.
function _check_spike_population_name(name::AbstractString)
    _check_population_name(name)
    name == "gids" &&
        throw(ArgumentError("spike population name \"gids\" is reserved by the legacy BMTK layout"))
    return name
end

function _write_one_population(file::HDF5.File, name::AbstractString, s::PopulationSpikes)
    group = create_group(file, "spikes/$name")
    _write_sorting_enum!(group, s.sorting)
    group["timestamps"] = s.timestamps
    attributes(_dataset(group, "timestamps", name))["units"] = "ms"
    group["node_ids"] = Vector{UInt64}(s.node_ids)
    return group
end

# ---------------------------------------------------------------------------------------
# Spikes recorded in an SNNModels model
# ---------------------------------------------------------------------------------------

# Spike trains (ms) of a population in the widest precision SNNModels records.
_recorded_trains(pop) =
    applicable(SNNModels.spiketimes, Float64, pop) ? SNNModels.spiketimes(Float64, pop) :
    SNNModels.spiketimes(pop)

# Populations record spikes only after `SNNModels.monitor!(pop, [:fire])`.
_has_fire_record(pop) = hasproperty(pop, :records) && haskey(pop.records, :fire)

"""
    _recorded_spikes(pop, node_ids) -> PopulationSpikes

Spikes recorded in `pop`, neuron `i` written as SONATA node `node_ids[i]`, times as Float64. The
times are read in `Float64` (`SNNModels.spiketimes(Float64, pop)`) when SNNModels offers it, and
otherwise in its default precision (`Float32`, which is rounded to 0.25 ms at 2100 s and 8 ms at
24 h).
"""
function _recorded_spikes(pop, node_ids::AbstractVector{<:Integer})
    trains = _recorded_trains(pop)
    ids = Int[]
    times = Float64[]
    for (i, train) in enumerate(trains)
        append!(ids, fill(node_ids[i], length(train)))
        append!(times, train)
    end
    return PopulationSpikes(ids, times)
end

"""
    write_spikes(path, model::NamedTuple; kwargs...) -> path

Write the spikes recorded in the populations of an SNNModels `model` (those with a `:fire`
record, see `SNNModels.monitor!`): population name = model key, node id = neuron index - 1.
Keywords as for the `Dict` method.
"""
function write_spikes(path::AbstractString, model::NamedTuple; kwargs...)
    hasproperty(model, :pop) ||
        throw(ArgumentError("model must be an SNNModels compose NamedTuple with a pop field"))
    spikes = Dict{String,PopulationSpikes}()
    for key in keys(model.pop)
        pop = model.pop[key]
        _has_fire_record(pop) || continue
        spikes[String(key)] = _recorded_spikes(pop, 0:Int(pop.N)-1)
    end
    return write_spikes(path, spikes; kwargs...)
end
