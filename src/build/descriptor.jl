# Import descriptor: the `<circuit>.snn.yaml` file that says how a SONATA/BMTK circuit becomes an SNNModels network.
#
# Inputs:  a YAML file (sections `nodes`, `edges`, `inputs`, `simulation`; see docs/src/glif_import.md).
# Outputs: an `SnnDescriptor` (validated, plain fields). `build_network(...; descriptor = ...)` applies it.
#
# The schema is strict: an unknown key, a wrong type or a missing required key is an `ArgumentError` that names the
# key path. YAML anchors and merge keys (`<<: *anchor`) are resolved by the YAML reader before validation.

# ---------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------

"""
    NodeDescriptor

Import rules of one node population: `model` (`"glif_psc_double_alpha"` or `"spike_source"`), `population_by`
(node-type column that names the class populations; `nothing`: every node type is its own class), `merge` (label => class name), `parameters_from`
(`"dynamics_params"`), `node_columns` (columns that must exist and are kept in the report), `refractory_rounding`
(`"round"`, the SNNModels count, or `"ceil"`, which shifts `t_ref` to `ceil(t_ref/dt) * dt`, the NEST step count).
"""
struct NodeDescriptor
    model::String
    population_by::Union{Nothing,String}
    merge::Dict{String,String}
    parameters_from::String
    node_columns::Vector{String}
    refractory_rounding::String
end

"""
    EdgeDescriptor

Import rules of one edge population onto GLIF double-alpha classes. `group_by` lists the only columns that split
synapse objects (`"model_template"`, `"dynamics_params"` = the content of the synaptic dynamics file without its
per-synapse keys, or a column of the edge-types table); every other column is ignored. `ignore_weight_function` lists
the `weight_function` names that the weight rule replaces.
"""
struct EdgeDescriptor
    synapse::String
    receptor_from::String
    receptor_key::String
    receptor_base::Int
    weight_column::String
    per_edge_overrides_type::Bool
    multiply_by_nsyns::Bool
    delay_column::String
    rounding::String
    group_by::Vector{String}
    ignore_weight_function::Vector{String}
    keep_multi_edges::Bool
end

"""
    AnalysisDescriptor

Optional `analysis:` block of a descriptor, read by the example scripts (the package ignores it): `population` (SONATA
population whose rates are analysed), `core_columns` and `core_radius` (neurons whose node columns, e.g. `[x, z]`, have
a Euclidean norm below the radius form the core; the same unit as the columns), `transient` (ms discarded from the rates).
Every field may be `nothing`.
"""
struct AnalysisDescriptor
    population::Union{Nothing,String}
    core_columns::Vector{String}
    core_radius::Union{Nothing,Float64}
    transient::Union{Nothing,Float64}
end

"""
    SnnDescriptor

A validated import descriptor: `sonata_config` (absolute path or `nothing`), `nodes`, `edges`, `inputs` (virtual
population => spike file format), `dt` (ms or `nothing`), `neurons_per_thread` (`nothing`, `:auto` or an integer;
applied by the caller, it is process-global state of SNNModels), `analysis` (an [`AnalysisDescriptor`](@ref) or
`nothing`), and the `path` it was read from.
"""
struct SnnDescriptor
    path::String
    sonata_config::Union{Nothing,String}
    nodes::Dict{String,NodeDescriptor}
    edges::Dict{String,EdgeDescriptor}
    inputs::Dict{String,String}
    dt::Union{Nothing,Float64}
    neurons_per_thread::Union{Nothing,Symbol,Int}
    analysis::Union{Nothing,AnalysisDescriptor}
end

function Base.show(io::IO, d::SnnDescriptor)
    print(io, "SnnDescriptor($(length(d.nodes)) node populations, $(length(d.edges)) edge populations, ",
          "$(length(d.inputs)) inputs, from $(d.path))")
end

const _DESCRIPTOR_NODE_MODELS = ("glif_psc_double_alpha", "spike_source")
const _DESCRIPTOR_INPUT_FORMATS = ("sonata_spikes", "bmtk_legacy_spikes")

# ---------------------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------------------

function _descriptor_table(value, where::AbstractString, allowed, required = ())
    value isa AbstractDict || throw(ArgumentError("descriptor: $where must be a mapping, got $(repr(value))"))
    table = Dict{String,Any}(string(k) => v for (k, v) in value)
    for key in sort!(collect(keys(table)))
        key in allowed || throw(ArgumentError(
            "descriptor: unknown key $(repr(key)) in $where (allowed: $(join(allowed, ", ")))"))
    end
    for key in required
        haskey(table, key) || throw(ArgumentError("descriptor: $where needs the key $(repr(key))"))
    end
    return table
end

function _descriptor_string(table, key, where, default = nothing; choices = nothing)
    value = get(table, key, default)
    value isa AbstractString || throw(ArgumentError("descriptor: $where.$key must be a string, got $(repr(value))"))
    choices === nothing || value in choices || throw(ArgumentError(
        "descriptor: $where.$key = $(repr(value)) is not supported (supported: $(join(choices, ", ")))"))
    return String(value)
end

function _descriptor_bool(table, key, where, default)
    value = get(table, key, default)
    value isa Bool || throw(ArgumentError("descriptor: $where.$key must be true or false, got $(repr(value))"))
    return value
end

function _descriptor_strings(table, key, where, default)
    value = get(table, key, default)
    (value isa AbstractVector && all(v -> v isa AbstractString, value)) || throw(ArgumentError(
        "descriptor: $where.$key must be a list of strings, got $(repr(value))"))
    return String[v for v in value]
end

# ---------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------

function _parse_node_descriptor(value, name)
    where = "nodes.$name"
    t = _descriptor_table(value, where, ("model", "population_by", "merge", "parameters_from", "node_columns", "refractory_rounding"), ("model",))
    model = _descriptor_string(t, "model", where; choices = _DESCRIPTOR_NODE_MODELS)
    if model == "spike_source"
        extra = [k for k in ("population_by", "merge", "parameters_from", "node_columns", "refractory_rounding") if haskey(t, k)]
        isempty(extra) || throw(ArgumentError("descriptor: $where has model spike_source: the keys " *
                                              "$(join(extra, ", ")) apply to glif_psc_double_alpha only"))
    end
    merge_map = Dict{String,String}()
    merge_value = get(t, "merge", Dict())
    merge_value isa AbstractDict || throw(ArgumentError("descriptor: $where.merge must be a mapping class => [labels]"))
    for (class, labels) in merge_value
        (labels isa AbstractVector && !isempty(labels) && all(l -> l isa AbstractString, labels)) || throw(ArgumentError(
            "descriptor: $where.merge.$class must be a non-empty list of node-type labels"))
        for label in labels
            haskey(merge_map, label) && throw(ArgumentError(
                "descriptor: $where.merge: label $(repr(label)) is listed under two classes"))
            merge_map[String(label)] = string(class)
        end
    end
    population_by = haskey(t, "population_by") ? _descriptor_string(t, "population_by", where) : nothing
    isempty(merge_map) || population_by !== nothing || throw(ArgumentError(
        "descriptor: $where.merge needs $where.population_by (the node-type column whose values are merged)"))
    return NodeDescriptor(model, population_by, merge_map,
                          _descriptor_string(t, "parameters_from", where, "dynamics_params";
                                             choices = ("dynamics_params",)),
                          _descriptor_strings(t, "node_columns", where, String[]),
                          _descriptor_string(t, "refractory_rounding", where, "round"; choices = ("round", "ceil")))
end

function _parse_edge_descriptor(value, name)
    where = "edges.$name"
    t = _descriptor_table(value, where, ("synapse", "receptor", "weight", "delay", "group_by",
                                         "ignore_weight_function", "keep_multi_edges"),
                          ("synapse", "receptor", "weight"))
    synapse = _descriptor_string(t, "synapse", where; choices = ("double_alpha_current",))

    r = _descriptor_table(t["receptor"], "$where.receptor", ("from", "key", "base"), ("from", "key"))
    receptor_from = _descriptor_string(r, "from", "$where.receptor"; choices = ("dynamics_params",))
    receptor_key = _descriptor_string(r, "key", "$where.receptor")
    base = get(r, "base", 1)
    (base isa Integer && base in (0, 1)) ||
        throw(ArgumentError("descriptor: $where.receptor.base must be 0 or 1, got $(repr(base))"))

    w = _descriptor_table(t["weight"], "$where.weight", ("column", "per_edge_overrides_type", "multiply_by_nsyns"),
                          ("column", "multiply_by_nsyns"))
    overrides = _descriptor_bool(w, "per_edge_overrides_type", "$where.weight", true)
    overrides || throw(ArgumentError("descriptor: $where.weight.per_edge_overrides_type = false is not supported " *
                                     "(a per-edge dataset always takes precedence over the edge-type column)"))

    d = _descriptor_table(get(t, "delay", Dict("column" => "delay")), "$where.delay", ("column", "rounding"))
    rounding = _descriptor_string(d, "rounding", "$where.delay", "nest_nearest"; choices = ("nest_nearest",))

    keep = _descriptor_bool(t, "keep_multi_edges", where, true)
    keep || throw(ArgumentError("descriptor: $where.keep_multi_edges = false is not supported: edges are never " *
                                "merged or deduplicated (NEST keeps multiple connections)"))

    return EdgeDescriptor(synapse, receptor_from, receptor_key, Int(base),
                          _descriptor_string(w, "column", "$where.weight"), overrides,
                          _descriptor_bool(w, "multiply_by_nsyns", "$where.weight", false),
                          _descriptor_string(d, "column", "$where.delay", "delay"), rounding,
                          _descriptor_strings(t, "group_by", where, ["model_template"]),
                          _descriptor_strings(t, "ignore_weight_function", where, String[]), keep)
end

function _parse_inputs(value)
    value isa AbstractDict || throw(ArgumentError("descriptor: inputs must be a mapping"))
    result = Dict{String,String}()
    for (name, entry) in value
        t = _descriptor_table(entry, "inputs.$name", ("format",), ("format",))
        result[string(name)] = _descriptor_string(t, "format", "inputs.$name"; choices = _DESCRIPTOR_INPUT_FORMATS)
    end
    return result
end

function _parse_simulation(value)
    t = _descriptor_table(value, "simulation", ("dt", "neurons_per_thread"))
    dt = get(t, "dt", nothing)
    dt === nothing || (dt isa Real && isfinite(dt) && dt > 0) ||
        throw(ArgumentError("descriptor: simulation.dt must be a positive number of ms, got $(repr(dt))"))
    npt = get(t, "neurons_per_thread", nothing)
    npt = npt isa AbstractString && npt == "auto" ? :auto :
          npt isa Integer && npt >= 0 ? Int(npt) : npt === nothing ? nothing :
          throw(ArgumentError("descriptor: simulation.neurons_per_thread must be \"auto\" or an integer >= 0, " *
                              "got $(repr(npt))"))
    return dt === nothing ? nothing : Float64(dt), npt
end

function _parse_analysis(value)
    value === nothing && return nothing
    t = _descriptor_table(value, "analysis", ("population", "core", "transient"))
    population = haskey(t, "population") ? _descriptor_string(t, "population", "analysis") : nothing
    columns, radius = String[], nothing
    if haskey(t, "core")
        c = _descriptor_table(t["core"], "analysis.core", ("columns", "radius"), ("columns", "radius"))
        columns = _descriptor_strings(c, "columns", "analysis.core", String[])
        isempty(columns) && throw(ArgumentError("descriptor: analysis.core.columns must list at least one column"))
        r = c["radius"]
        (r isa Real && isfinite(r) && r > 0) || throw(ArgumentError(
            "descriptor: analysis.core.radius must be a positive number, got $(repr(r))"))
        radius = Float64(r)
    end
    transient = get(t, "transient", nothing)
    transient === nothing || (transient isa Real && isfinite(transient) && transient >= 0) || throw(ArgumentError(
        "descriptor: analysis.transient must be a number of ms >= 0, got $(repr(transient))"))
    return AnalysisDescriptor(population, columns, radius, transient === nothing ? nothing : Float64(transient))
end

# ---------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------

"""
    parse_descriptor(data::AbstractDict; path = "<descriptor>") -> SnnDescriptor

Validate a descriptor already read from YAML (see [`read_descriptor`](@ref)). Unknown keys, wrong types and
missing required keys raise an `ArgumentError` naming the key.
"""
function parse_descriptor(data; path::AbstractString = "<descriptor>")
    t = _descriptor_table(data, "the top level", ("sonata_config", "nodes", "edges", "inputs", "simulation", "analysis"), ("edges",))
    config = get(t, "sonata_config", nothing)
    config === nothing || config isa AbstractString || throw(ArgumentError("descriptor: sonata_config must be a string"))
    if config !== nothing && !isabspath(config)
        config = normpath(joinpath(dirname(abspath(path)), config))
    end
    nodes = Dict{String,NodeDescriptor}()
    node_value = get(t, "nodes", Dict())
    node_value isa AbstractDict || throw(ArgumentError("descriptor: nodes must be a mapping"))
    for (name, entry) in node_value
        nodes[string(name)] = _parse_node_descriptor(entry, name)
    end
    edge_value = t["edges"]
    edge_value isa AbstractDict || throw(ArgumentError("descriptor: edges must be a mapping"))
    edges = Dict{String,EdgeDescriptor}()
    for (name, entry) in edge_value
        edges[string(name)] = _parse_edge_descriptor(entry, name)
    end
    inputs = _parse_inputs(get(t, "inputs", Dict()))
    for name in keys(inputs)
        haskey(nodes, name) && nodes[name].model != "spike_source" && throw(ArgumentError(
            "descriptor: inputs.$name: nodes.$name has model $(nodes[name].model), spike inputs need a spike_source"))
    end
    dt, npt = _parse_simulation(get(t, "simulation", Dict()))
    # One class column and one merge map serve the whole build: node entries must agree.
    glif = [(n, d) for (n, d) in nodes if d.model == "glif_psc_double_alpha"]
    for (n, d) in glif
        d.population_by == glif[1][2].population_by || throw(ArgumentError(
            "descriptor: nodes.$n.population_by = $(repr(d.population_by)) differs from nodes.$(glif[1][1]) " *
            "($(repr(glif[1][2].population_by))): one class column per descriptor"))
    end
    return SnnDescriptor(String(path), config, nodes, edges, inputs, dt, npt, _parse_analysis(get(t, "analysis", nothing)))
end

"""
    read_descriptor(path) -> SnnDescriptor

Read and validate the YAML import descriptor at `path` (anchors and merge keys are resolved). Example in
`examples/small_nll/small_nll.snn.yaml`, schema in the documentation page "GLIF import".
"""
function read_descriptor(path::AbstractString)
    isfile(path) || throw(ArgumentError("descriptor file not found: $path"))
    data = try
        YAML.load_file(path)
    catch err
        throw(ArgumentError("descriptor $path is not valid YAML: $(sprint(showerror, err))"))
    end
    return parse_descriptor(data; path)
end

"""
    find_descriptor(config_path) -> Union{Nothing,String}

Path of the descriptor next to a SONATA config: `<config without .json>.snn.yaml`, or `nothing` when absent.
"""
function find_descriptor(config_path::AbstractString)
    base = endswith(config_path, ".json") ? config_path[1:end-5] : config_path
    path = base * ".snn.yaml"
    return isfile(path) ? path : nothing
end

# ---------------------------------------------------------------------------------------
# Resolution against a circuit
# ---------------------------------------------------------------------------------------

# Everything the importer reads from a descriptor, or the conservative defaults when there is none.
struct _GlifRules
    descriptor::Union{Nothing,SnnDescriptor}
    weight_functions::Dict{String,Symbol}     # keyword override: name => mode
end

# Edge rules of population `name`: the descriptor entry, else the conservative default.
function _edge_rules(rules::_GlifRules, name::AbstractString)
    d = rules.descriptor
    d === nothing && return EdgeDescriptor("double_alpha_current", "dynamics_params", "receptor_type", 1, "syn_weight",
                                           true, true, "delay", "nest_nearest",
                                           ["model_template", "dynamics_params"], String[], true)
    haskey(d.edges, name) || throw(ArgumentError(
        "edge population $name has no entry in the descriptor $(d.path) (edges: $(join(sort!(collect(keys(d.edges))), ", ")))"))
    return d.edges[name]
end

# Check a descriptor against the circuit it is applied to (names only; the data are checked while building).
function _check_descriptor(d::SnnDescriptor, circuit)
    for name in sort!(collect(keys(d.nodes)))
        haskey(circuit.nodes, name) || throw(ArgumentError(
            "descriptor $(d.path): nodes.$name is not a node population of the circuit " *
            "(populations: $(join(sort!(collect(keys(circuit.nodes))), ", ")))"))
        node = d.nodes[name]
        pop = circuit.nodes[name]
        for column in node.node_columns
            present = any(haskey(g, column) for g in values(pop.groups)) ||
                      any(haskey(t, column) for t in values(pop.types))
            present || throw(ArgumentError("descriptor $(d.path): nodes.$name.node_columns: column " *
                                           "$(repr(column)) is not in the node population"))
        end
    end
    for name in sort!(collect(keys(d.edges)))
        haskey(circuit.edges, name) || throw(ArgumentError(
            "descriptor $(d.path): edges.$name is not an edge population of the circuit " *
            "(populations: $(join(sort!(collect(keys(circuit.edges))), ", ")))"))
    end
    return nothing
end

# Keyword arguments of `build_network` implied by a descriptor (keywords given by the caller win).
function _descriptor_node_options(d::SnnDescriptor)
    merge_map = Dict{String,String}()
    column = nothing
    for (_, node) in sort!(collect(d.nodes); by = first)
        node.model == "glif_psc_double_alpha" || continue
        column = node.population_by
        for (label, class) in node.merge
            get(merge_map, label, class) == class || throw(ArgumentError(
                "descriptor $(d.path): label $(repr(label)) is merged into two classes"))
            merge_map[label] = class
        end
    end
    return merge_map, column
end
