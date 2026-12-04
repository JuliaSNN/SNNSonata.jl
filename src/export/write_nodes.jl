# Node files of an exported model: `network/nodes.h5`, `network/node_types.csv` and the
# `snn:IF` dynamics files `components/point_neuron_models/<pop>.json`.
#
# Inputs:  the export plan of `_inspect_model` (populations in key order) and the export
#          directory.
# Outputs: the files above; nothing is returned.
#
# One SONATA node population per model population, with one node type each: node type id
# `100 + k - 1` for the k-th population in key order (BMTK numbering, A21). Neuron `i` is
# SONATA node `i - 1`. Datatypes follow the BMTK files of the 300_pointneurons example.

# ---------------------------------------------------------------------------------------
# Node type ids and table
# ---------------------------------------------------------------------------------------

# First type id of the exported node and edge types (BMTK numbering).
const _FIRST_TYPE_ID = 100

const _NODE_TYPES_HEADER = ["node_type_id", "population", "model_type", "model_template",
                            "dynamics_params"]

# One row per population: IF populations point to their exact dynamics file, Identity
# relays are virtual nodes (no template, no dynamics).
function _node_type_row(type_id::Int, key::String, pop)
    if pop isa IF
        return [string(type_id), key, "point_neuron", "snn:IF", "$key.json"]
    end
    return [string(type_id), key, "virtual", "NULL", "NULL"]
end

# ---------------------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------------------

# `/nodes/<key>` with its four index datasets and an empty attribute group "0": all nodes
# are in group 0, at their own row.
function _write_node_population!(file::HDF5.File, key::String, n::Int, type_id::Int)
    group = create_group(file, "nodes/$key")
    group["node_id"] = Vector{UInt64}(0:n-1)
    group["node_type_id"] = fill(UInt64(type_id), n)
    group["node_group_id"] = zeros(UInt32, n)
    group["node_group_index"] = Vector{UInt64}(0:n-1)
    create_group(group, "0")
    return group
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _write_nodes(plan, dir)

Write the node files of the export plan under `dir` (see the file header).
"""
function _write_nodes(plan, dir::AbstractString)
    rows = Vector{Vector{String}}()
    h5open(joinpath(dir, "network", "nodes.h5"), "w") do file
        _write_root_attributes!(file)
        for (k, (key, pop)) in enumerate(plan.populations)
            type_id = _FIRST_TYPE_ID + k - 1
            _write_node_population!(file, key, Int(pop.N), type_id)
            push!(rows, _node_type_row(type_id, key, pop))
        end
    end
    _write_types_table(joinpath(dir, "network", "node_types.csv"), _NODE_TYPES_HEADER, rows)

    # Exact description of each IF population, read back by the `snn:IF` template.
    for (key, pop) in plan.populations
        pop isa IF || continue
        _write_json(joinpath(dir, "components", "point_neuron_models", "$key.json"),
                    _serialize_if(pop))
    end
    return nothing
end

# Pretty-printed JSON file (2-space indent), as the SONATA examples are written.
function _write_json(path::AbstractString, value)
    open(path, "w") do io
        JSON.json(io, value; pretty = 2)
        print(io, '\n')
    end
    return path
end
