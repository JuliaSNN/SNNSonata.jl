# SONATA edge populations: `EdgePopulation`, its HDF5 reader and attribute lookup.
#
# Inputs:  an edges HDF5 file and its edge types table.
# Outputs: one `EdgePopulation` per population under `/edges`.
#
# Layout (SONATA spec, "Edges"): `/edges/<pop>/{source_node_id, target_node_id}` (each with
# a `node_population` string attribute), `edge_type_id`, `edge_group_id`, `edge_group_index`
# and one group per group id. The optional `indices/` group is ignored.

# ---------------------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------------------

"""
    EdgePopulation

One SONATA edge population as read from file.

Fields: `name`; `source`, `target` (node population names); `source_node_id`,
`target_node_id`, `edge_type_id`, `edge_group_id`, `edge_group_index` (one per edge, file
order); `groups` (group id => attribute name => values); `types` (edge type id => row of
the edge types table).

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir())
read_circuit(cfg).edges["EE"]

# output

EdgePopulation("EE", E -> E, 90 edges)
```
"""
struct EdgePopulation
    name::String
    source::String
    target::String
    source_node_id::Vector{Int}
    target_node_id::Vector{Int}
    edge_type_id::Vector{Int}
    edge_group_id::Vector{Int}
    edge_group_index::Vector{Int}
    groups::Dict{Int,Dict{String,Vector}}
    types::Dict{Int,Dict{String,String}}
end

function Base.show(io::IO, pop::EdgePopulation)
    print(io, "EdgePopulation(\"$(pop.name)\", $(pop.source) -> $(pop.target), ",
          "$(length(pop.source_node_id)) edges)")
end

# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------

"""
    _read_edge_populations(h5path, types_path) -> Vector{EdgePopulation}

Read every population under `/edges` of `h5path`, with its rows of the edge types table.
"""
function _read_edge_populations(h5path::AbstractString, types_path::AbstractString)
    isfile(h5path) || throw(ArgumentError("edges file not found: $h5path"))
    return h5open(h5path, "r") do file
        root = _group(file, "edges", h5path)
        return [_read_edge_population(_group(root, name, "$h5path: /edges"), name,
                                      "$h5path: /edges/$name", types_path)
                for name in sort!(collect(keys(root)))]
    end
end

function _read_edge_population(group::HDF5.Group, name::AbstractString, where, types_path)
    _check_population_name(name)
    source_ds = _dataset(group, "source_node_id", where)
    target_ds = _dataset(group, "target_node_id", where)
    source = _node_population_attribute(source_ds, where)
    target = _node_population_attribute(target_ds, where)

    datasets = ("source_node_id" => _read_ints(source_ds),
                "target_node_id" => _read_ints(target_ds),
                "edge_type_id" => _read_ints(_dataset(group, "edge_type_id", where)),
                "edge_group_id" => _read_ints(_dataset(group, "edge_group_id", where)),
                "edge_group_index" => _read_ints(_dataset(group, "edge_group_index", where)))
    _check_equal_lengths(datasets, where)
    sources, targets, type_ids, group_ids, group_index = last.(datasets)

    # `indices/` is an optional lookup structure, not an attribute group: never read.
    groups = _read_population_groups(group, group_ids, group_index, where)

    types = _types_by_id(types_path, "edge_type_id", name)
    _check_type_ids_known(type_ids, types, "edge_type_id", where, types_path)

    return EdgePopulation(String(name), source, target, sources, targets, type_ids,
                          group_ids, group_index, groups, types)
end

# The `node_population` attribute of a source/target dataset is required.
function _node_population_attribute(ds::HDF5.Dataset, where)
    value = _string_attribute(ds, "node_population")
    value === nothing &&
        throw(ArgumentError("$where: $(basename(HDF5.name(ds))) has no node_population attribute"))
    return value
end

# ---------------------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------------------

# Group dataset `name` of edge `e`, or `nothing` if the edge's group does not have it.
function _edge_group_value(pop::EdgePopulation, e::Int, name::AbstractString)
    columns = get(pop.groups, pop.edge_group_id[e], nothing)
    (columns === nothing || !haskey(columns, name)) && return nothing
    return columns[name][pop.edge_group_index[e]+1]
end

# Type-table value of `name` for edge type `type_id` (`nothing` if missing).
function _edge_type_value(pop::EdgePopulation, type_id::Int, name::AbstractString)
    text = get(pop.types[type_id], name, nothing)
    return (text === nothing || _is_missing_value(text)) ? nothing : text
end

"""
    _edge_float_attribute(pop, name) -> Union{Nothing,Vector{Float64}}

Numeric attribute `name` for every edge (group dataset > edge types column). `nothing` when
no edge defines it; an error when only some edges do, or when a type value is not a number.
"""
function _edge_float_attribute(pop::EdgePopulation, name::AbstractString)
    n = length(pop.source_node_id)
    values = Vector{Float64}(undef, n)
    defined = falses(n)

    # Type-table strings are parsed once per edge type, not once per edge.
    parsed = Dict{Int,Union{Nothing,Float64}}()
    for e in 1:n
        value = _edge_group_value(pop, e, name)
        if value === nothing
            type_id = pop.edge_type_id[e]
            value = get!(() -> _parse_type_float(pop, type_id, name), parsed, type_id)
        end
        value === nothing && continue
        value isa Real || throw(ArgumentError("edge population $(pop.name): $name is not numeric"))
        values[e] = Float64(value)
        defined[e] = true
    end

    any(defined) || return nothing
    all(defined) || throw(ArgumentError("edge population $(pop.name): $name is defined for " *
                                        "$(count(defined)) of $n edges only"))
    return values
end

function _parse_type_float(pop::EdgePopulation, type_id::Int, name::AbstractString)
    text = _edge_type_value(pop, type_id, name)
    text === nothing && return nothing
    value = tryparse(Float64, text)
    value === nothing &&
        throw(ArgumentError("edge population $(pop.name), edge type $type_id, column $name: " *
                            "\"$text\" is not a number"))
    return value
end

"""
    _edge_string_attribute(pop, name) -> Vector{Union{Nothing,String}}

String attribute `name` for every edge (group dataset > edge types column > `nothing`).
"""
function _edge_string_attribute(pop::EdgePopulation, name::AbstractString)
    result = Vector{Union{Nothing,String}}(undef, length(pop.source_node_id))
    for e in eachindex(result)
        value = _edge_group_value(pop, e, name)
        result[e] = value === nothing ? _edge_type_value(pop, pop.edge_type_id[e], name) : string(value)
    end
    return result
end
