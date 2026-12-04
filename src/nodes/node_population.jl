# SONATA node populations: `NodePopulation`, its HDF5 reader and attribute lookup.
#
# Inputs:  a nodes HDF5 file and its node types table.
# Outputs: one `NodePopulation` per population under `/nodes`.
#
# Layout (SONATA spec, "Nodes"): `/nodes/<pop>/{node_type_id, node_id, node_group_id,
# node_group_index}` and one group `/nodes/<pop>/<group id>/` per group id with attribute
# datasets indexed by `node_group_index`. `node_id` is optional (implicit 0..N-1).

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

"""
    NodePopulation

One SONATA node population as read from file.

Fields: `name`; `node_id` (0-based SONATA ids, file row order); `node_type_id`,
`node_group_id`, `node_group_index` (one per row); `groups` (group id => attribute name =>
values; per-node dynamics parameters under `"dynamics_params/<name>"`); `types` (node type
id => row of the node types table).

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
read_circuit(cfg).nodes["E"]

# output

NodePopulation("E", 10 nodes, 1 node types)
```
"""
struct NodePopulation
    name::String
    node_id::Vector{Int}
    node_type_id::Vector{Int}
    node_group_id::Vector{Int}
    node_group_index::Vector{Int}
    groups::Dict{Int,Dict{String,Vector}}
    types::Dict{Int,Dict{String,String}}
end

function Base.show(io::IO, pop::NodePopulation)
    print(io, "NodePopulation(\"$(pop.name)\", $(length(pop.node_id)) nodes, ",
          "$(length(unique(pop.node_type_id))) node types)")
end

# ---------------------------------------------------------------------------------------
# Shared population helpers (also used by edges/edge_population.jl)
# ---------------------------------------------------------------------------------------

# Error unless every vector of `datasets` (name => vector) has the same length.
function _check_equal_lengths(datasets, where::AbstractString)
    lengths = Dict(name => length(v) for (name, v) in datasets)
    allequal(values(lengths)) ||
        throw(ArgumentError("$where: datasets differ in length: " *
                            join(("$k = $v" for (k, v) in sort!(collect(lengths))), ", ")))
    return nothing
end

"""
    _read_population_groups(pop_group, group_ids, group_index, where) -> groups

Read the attribute groups used by a node or edge population and check them: every group id
exists as a group, the datasets of one group have equal length, every group index is within
that length. Multi-dimensional datasets are skipped with one `@info`.
"""
function _read_population_groups(pop_group::HDF5.Group, group_ids::Vector{Int},
                                 group_index::Vector{Int}, where::AbstractString)
    groups = Dict{Int,Dict{String,Vector}}()
    skipped = String[]
    for gid in sort!(unique(group_ids))
        name = string(gid)
        _has_group(pop_group, name) ||
            throw(ArgumentError("$where: missing group $name used by the group ids"))
        columns, skipped_here = _read_group_datasets(_group(pop_group, name, where), "$where/$name")
        append!(skipped, skipped_here)
        _check_equal_lengths(columns, "$where/$name")
        _check_group_index(columns, group_ids, group_index, gid, "$where/$name")
        groups[gid] = columns
    end
    isempty(skipped) ||
        @info "$where: multi-dimensional datasets not used by SNNSonata: $(join(unique(skipped), ", "))"
    return groups
end

# Every row of group `gid` must index into the group's datasets. A group without datasets
# (e.g. the empty group 0 of virtual nodes) has nothing to index, so it is not checked.
function _check_group_index(columns, group_ids, group_index, gid, where)
    isempty(columns) && return nothing
    len = length(first(values(columns)))
    for (g, i) in zip(group_ids, group_index)
        g == gid && i >= len &&
            throw(ArgumentError("$where: group index $i out of range (group has $len rows)"))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------

"""
    _read_node_populations(h5path, types_path) -> Vector{NodePopulation}

Read every population under `/nodes` of `h5path`, with its rows of the node types table.
"""
function _read_node_populations(h5path::AbstractString, types_path::AbstractString)
    isfile(h5path) || throw(ArgumentError("nodes file not found: $h5path"))
    return h5open(h5path, "r") do file
        root = _group(file, "nodes", h5path)
        return [_read_node_population(_group(root, name, "$h5path: /nodes"), name,
                                      "$h5path: /nodes/$name", types_path)
                for name in sort!(collect(keys(root)))]
    end
end

function _read_node_population(group::HDF5.Group, name::AbstractString, where, types_path)
    _check_population_name(name)
    type_ids = _read_ints(_dataset(group, "node_type_id", where))
    group_ids = _read_ints(_dataset(group, "node_group_id", where))
    group_index = _read_ints(_dataset(group, "node_group_index", where))

    # node_id is optional: absent means the ids are the row numbers 0..N-1.
    node_ids = _has_dataset(group, "node_id") ? _read_ints(_dataset(group, "node_id", where)) :
               collect(0:length(type_ids)-1)

    _check_equal_lengths(("node_type_id" => type_ids, "node_id" => node_ids,
                          "node_group_id" => group_ids, "node_group_index" => group_index), where)
    groups = _read_population_groups(group, group_ids, group_index, where)

    types = _types_by_id(types_path, "node_type_id", name)
    _check_type_ids_known(type_ids, types, "node_type_id", where, types_path)

    pop = NodePopulation(String(name), node_ids, type_ids, group_ids, group_index, groups, types)
    _row_of_node_id(pop)   # rejects duplicate node ids now rather than at lookup time
    return pop
end

# Every type id used in HDF5 must be a row of the types table.
function _check_type_ids_known(type_ids, types, column, where, types_path)
    for id in unique(type_ids)
        haskey(types, id) ||
            throw(ArgumentError("$where: $column $id is not in the types table $types_path"))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------------------

"""
    _row_of_node_id(pop) -> Union{Nothing,Dict{Int,Int}}

`nothing` when the node ids are `0:N-1` (then row = id + 1), otherwise a `Dict` from node
id to row. Duplicate ids are an error.
"""
function _row_of_node_id(pop::NodePopulation)
    pop.node_id == 0:length(pop.node_id)-1 && return nothing
    rows = Dict{Int,Int}()
    for (row, id) in enumerate(pop.node_id)
        haskey(rows, id) &&
            throw(ArgumentError("node population $(pop.name): duplicate node_id $id"))
        rows[id] = row
    end
    return rows
end

# Row of node `id` (0 when the id is not in the population), for either kind of index.
_lookup_row(::Nothing, id::Int, n::Int) = 0 <= id < n ? id + 1 : 0
_lookup_row(rows::Dict{Int,Int}, id::Int, ::Int) = get(rows, id, 0)

"""
    _node_attribute(pop, row, name) -> Union{Nothing,String,Float64}

Value of attribute `name` for the node in `row`: the group dataset if present, else the node
types table (a string; `nothing` for a missing value), else `nothing`.
"""
function _node_attribute(pop::NodePopulation, row::Int, name::AbstractString)
    columns = get(pop.groups, pop.node_group_id[row], nothing)
    if columns !== nothing && haskey(columns, name)
        value = columns[name][pop.node_group_index[row]+1]
        return value isa AbstractString ? String(value) : Float64(value)
    end
    text = get(pop.types[pop.node_type_id[row]], name, nothing)
    return (text === nothing || _is_missing_value(text)) ? nothing : text
end
