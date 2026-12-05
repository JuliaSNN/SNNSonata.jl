# Node sets: named selections of nodes (SONATA spec, "Node sets file").
#
# Inputs:  a `SonataCircuit` (its `node_sets` dictionary and node populations), a set name.
# Outputs: `Dict{String,Vector{Int}}`, population name => sorted SONATA node ids.
#
# A basic set is an object of rules that must all hold (AND); a rule value that is an array
# matches any of its elements. A compound set is an array of set names (union).
# Supported rule keys (Tier 1): `population`, `node_id`, `node_type_id` and any column of a
# node types table (string equality).

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _resolve_node_set(circuit, name) -> Dict{String,Vector{Int}}

Nodes selected by the node set `name`, as population => sorted node ids (populations
without selected nodes are omitted).
"""
function _resolve_node_set(circuit, name::AbstractString)
    return _resolve_node_set(circuit, String(name), Set{String}())
end

function _resolve_node_set(circuit, name::String, visiting::Set{String})
    # BMTK accepts the name of a population as a node set.
    if !haskey(circuit.node_sets, name) && haskey(circuit.nodes, name)
        return Dict(name => sort(circuit.nodes[name].node_id))
    end
    haskey(circuit.node_sets, name) || throw(ArgumentError("unknown node set \"$name\""))
    # A set that is reached again while it is being resolved refers to itself.
    name in visiting && throw(ArgumentError("node set \"$name\" refers to itself (recursion)"))
    push!(visiting, name)

    definition = circuit.node_sets[name]
    result = if definition isa AbstractVector
        _compound_node_set(circuit, definition, name, visiting)
    elseif definition isa AbstractDict
        _basic_node_set(circuit, definition, name)
    else
        throw(ArgumentError("node set \"$name\" must be an object or an array"))
    end

    delete!(visiting, name)
    return result
end

# ---------------------------------------------------------------------------------------
# Compound sets
# ---------------------------------------------------------------------------------------

function _compound_node_set(circuit, members::AbstractVector, name, visiting)
    result = Dict{String,Vector{Int}}()
    for member in members
        member isa AbstractString ||
            throw(ArgumentError("compound node set \"$name\": members must be set names"))
        for (pop, ids) in _resolve_node_set(circuit, String(member), visiting)
            result[pop] = sort!(union(get(result, pop, Int[]), ids))
        end
    end
    return result
end

# ---------------------------------------------------------------------------------------
# Basic sets
# ---------------------------------------------------------------------------------------

const _NODE_SET_BUILTIN_KEYS = ("population", "node_id", "node_type_id")

# Every key must be a built-in key or a column of some node types table.
function _check_node_set_keys(circuit, rules::AbstractDict, name)
    columns = Set{String}()
    for pop in values(circuit.nodes), row in values(pop.types)
        union!(columns, keys(row))
    end
    for key in keys(rules)
        (key in _NODE_SET_BUILTIN_KEYS || key in columns) ||
            throw(ArgumentError("node set \"$name\": unsupported key \"$key\" " *
                                "(SNNSonata resolves population, node_id, node_type_id and " *
                                "node types columns)"))
    end
    return nothing
end

# A rule value as a list of alternatives.
_alternatives(value) = value isa AbstractVector ? collect(value) : [value]

# Alternatives that must be integers (node ids, node type ids).
function _integer_alternatives(value, key, name)
    result = Int[]
    for v in _alternatives(value)
        (v isa Real && isinteger(v)) ||
            throw(ArgumentError("node set \"$name\": $key must be integers, got $(repr(v))"))
        push!(result, Int(v))
    end
    return result
end

function _basic_node_set(circuit, rules::AbstractDict, name)
    _check_node_set_keys(circuit, rules, name)

    populations = haskey(rules, "population") ?
                  [string(p) for p in _alternatives(rules["population"])] :
                  sort!(collect(keys(circuit.nodes)))

    result = Dict{String,Vector{Int}}()
    for popname in populations
        haskey(circuit.nodes, popname) ||
            throw(ArgumentError("node set \"$name\": unknown population \"$popname\""))
        ids = _matching_node_ids(circuit.nodes[popname], rules, name)
        isempty(ids) || (result[popname] = ids)
    end
    return result
end

# Ids of the nodes of `pop` that satisfy every rule except `population`.
function _matching_node_ids(pop, rules::AbstractDict, name)
    keep = trues(length(pop.node_id))
    for (key, value) in rules
        key == "population" && continue
        if key == "node_id"
            allowed = Set(_integer_alternatives(value, key, name))
            keep .&= in.(pop.node_id, Ref(allowed))
        elseif key == "node_type_id"
            allowed = Set(_integer_alternatives(value, key, name))
            keep .&= in.(pop.node_type_id, Ref(allowed))
        else
            # Types-table column: compare the string forms.
            allowed = Set(string.(_alternatives(value)))
            keep .&= [get(pop.types[t], key, nothing) in allowed for t in pop.node_type_id]
        end
    end
    return sort!(pop.node_id[keep])
end
