# Edge files of an exported model: `network/edges.h5` and `network/edge_types.csv`.
#
# Inputs:  the export plan of `_inspect_model` (synapses in key order with their pre/post
#          population keys) and the export directory.
# Outputs: the two files; nothing is returned. Not called for a model without synapses.
#
# One SONATA edge population per `SpikingSynapse`, with one edge type each: edge type id
# `100 + k - 1` for the k-th synapse in key order (BMTK numbering), `model_template = snn:SpikingSynapse`
# and the resolved receptor in the `snn_target` column. Edges are written in the CSC order
# of the synapse, so that the builder reassembles the same matrix and the same delay order.

# ---------------------------------------------------------------------------------------
# Edge type table
# ---------------------------------------------------------------------------------------

const _EDGE_TYPES_HEADER = ["edge_type_id", "population", "model_template", "snn_target"]

# `targets[:sym]` is the receptor SNNModels resolved at construction (e.g. `:ge` -> `:glu`
# for IF), which the builder passes back unchanged.
_edge_type_row(type_id::Int, key::String, syn) =
    [string(type_id), key, "snn:SpikingSynapse", string(syn.targets[:sym])]

# ---------------------------------------------------------------------------------------
# Per-synapse arrays in CSC order
# ---------------------------------------------------------------------------------------

"""
    _csc_edges(colptr, rowval) -> (source_ids, target_ids)

0-based SONATA source and target ids of the stored synapses, in CSC order: the stored
entries `colptr[j]:colptr[j+1]-1` of column `j` are the synapses of presynaptic neuron `j`,
`rowval[s]` is the postsynaptic neuron of synapse `s`.
"""
function _csc_edges(colptr::AbstractVector{<:Integer}, rowval::AbstractVector{<:Integer})
    nsyn = length(rowval)
    sources = Vector{UInt64}(undef, nsyn)
    targets = Vector{UInt64}(undef, nsyn)
    for j in 1:length(colptr)-1, s in colptr[j]:colptr[j+1]-1
        sources[s] = j - 1
        targets[s] = rowval[s] - 1
    end
    return sources, targets
end

# Delay of every synapse (ms, CSC order), or `nothing` for a synapse without delays (the
# builder then rebuilds it without a delay parameter). A delay common to all synapses
# is stored once by SNNModels and written for every edge.
function _synapse_delays(syn)
    syn.param isa SNNModels.SpikingSynapseDelayParameter || return nothing
    delaytime = syn.param.delaytime
    nsyn = length(syn.W)
    return length(delaytime) == 1 ? fill(Float64(delaytime[1]), nsyn) : Vector{Float64}(delaytime)
end

# ---------------------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------------------

# `/edges/<key>`: endpoints (with their node populations), type, group and group index,
# and group "0" with the weights and, if any, the delays.
function _write_edge_population!(file::HDF5.File, key::String, syn, pre::String, post::String,
                                 type_id::Int)
    nsyn = length(syn.W)
    sources, targets = _csc_edges(syn.colptr, syn.I)

    group = create_group(file, "edges/$key")
    group["source_node_id"] = sources
    attributes(_dataset(group, "source_node_id", key))["node_population"] = pre
    group["target_node_id"] = targets
    attributes(_dataset(group, "target_node_id", key))["node_population"] = post
    group["edge_type_id"] = fill(UInt32(type_id), nsyn)
    group["edge_group_id"] = zeros(UInt16, nsyn)
    group["edge_group_index"] = Vector{UInt32}(0:nsyn-1)

    data = create_group(group, "0")
    data["syn_weight"] = Vector{Float64}(syn.W)
    delays = _synapse_delays(syn)
    delays === nothing || (data["delay"] = delays)
    return group
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _write_edges(plan, dir)

Write the edge files of the export plan under `dir` (see the file header).
"""
function _write_edges(plan, dir::AbstractString)
    rows = Vector{Vector{String}}()
    h5open(joinpath(dir, "network", "edges.h5"), "w") do file
        _write_root_attributes!(file)
        for (k, (key, (syn, pre, post))) in enumerate(plan.synapses)
            type_id = _FIRST_TYPE_ID + k - 1
            _write_edge_population!(file, key, syn, pre, post, type_id)
            push!(rows, _edge_type_row(type_id, key, syn))
        end
    end
    _write_types_table(joinpath(dir, "network", "edge_types.csv"), _EDGE_TYPES_HEADER, rows)
    return nothing
end
