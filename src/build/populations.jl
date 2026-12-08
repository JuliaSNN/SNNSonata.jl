# SONATA node populations -> SNNModels populations.
#
# Inputs:  a `SonataCircuit`, the template table, `dt` and the initial potential.
# Outputs: the SNN populations (key => population), the node map (key => SONATA population
#          and ids), and, per SONATA population, the SNN key and local index of every row
#          (used to map edges), plus the weight scale of every SNN population.
#
# Virtual populations become `Identity` relays. Simulated populations become one `IF`
# population per node type (an `IF` has a single parameter set; key `<pop>_<node_type_id>`
# when a SONATA population has several types). Node types of model
# `nest:glif_psc_double_alpha` are grouped by class (the node-type column `class_column`,
# default: none, every node type is its own class; optionally relabelled by `merge_classes`): one `GLIF` population per
# class with the parameter sets of its types as an `Indexed` table, one
# `DoubleAlphaCurrentSynapse` per class. A GLIF type without the class column is its own class.
# The polarity of the ports is derived from the signs of the edge weights, so the GLIF
# populations are constructed after a scan of the edges (`_scan_glif_polarity`).

# ---------------------------------------------------------------------------------------
# Result of this step
# ---------------------------------------------------------------------------------------

# Everything the synapse and input steps need to know about the built populations.
function _empty_population_build()
    return (populations = Dict{Symbol,Any}(),
            node_map = Dict{Symbol,Tuple{String,Vector{Int}}}(),
            row_key = Dict{String,Vector{Symbol}}(),      # SONATA pop => SNN key of each row
            row_local = Dict{String,Vector{Int}}(),       # SONATA pop => local index of each row
            weight_scale = Dict{Symbol,Float64}(),        # SNN key => template weight scale
            glif = Dict{Symbol,Any}(),                    # GLIF key => `_GlifPending` (class awaiting construction)
            refractory = Tuple{Symbol,Float64}[],         # GLIF key, t_ref where NEST and SNN steps differ
            stats = Dict{String,Any}(),                   # counts reported by the synapse step
            virtual = Set{String}())                      # names of virtual SONATA pops
end

# ---------------------------------------------------------------------------------------
# Model types
# ---------------------------------------------------------------------------------------

const _BIOPHYSICAL_ERROR =
    "biophysical and single_compartment nodes are not supported by SNNSonata: it builds " *
    "point neurons only (Tripod/Multipod are reduced models, not SONATA biophysical cells)"

# `:virtual` or `:point_neuron` for one node; BMTK writes `point_process` for point neurons.
function _row_model_type(pop::NodePopulation, row::Int)
    value = _node_attribute(pop, row, "model_type")
    value isa String ||
        throw(ArgumentError("node population $(pop.name): node $(pop.node_id[row]) has no model_type"))
    value == "virtual" && return :virtual
    value in ("point_neuron", "point_process") && return :point_neuron
    value in ("biophysical", "single_compartment") && throw(ArgumentError(_BIOPHYSICAL_ERROR))
    throw(ArgumentError("node population $(pop.name): model_type $value is not supported"))
end

# A population is either all virtual or all simulated.
function _population_is_virtual(pop::NodePopulation)
    kinds = unique(_row_model_type(pop, row) for row in eachindex(pop.node_id))
    length(kinds) == 1 ||
        throw(ArgumentError("node population $(pop.name) mixes virtual and simulated nodes"))
    return only(kinds) == :virtual
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    _build_populations(circuit, templates, dt, v_init) -> NamedTuple

Build every node population of `circuit` (in sorted name order). See the file header.
"""
function _build_populations(circuit, templates::AbstractDict, dt::Float64,
                            v_init::Union{Nothing,Real}; merge_classes::AbstractDict = Dict{String,String}(),
                            class_column::Union{Nothing,AbstractString} = nothing,
                            rules::_GlifRules = _GlifRules(nothing, Dict{String,Symbol}()))
    built = _empty_population_build()
    options = (merge = Dict{String,String}(string(k) => string(v) for (k, v) in merge_classes),
               column = class_column === nothing ? nothing : String(class_column), dt = dt,
               refractory = rules.descriptor === nothing ? Dict{String,Symbol}() :
                            Dict(n => Symbol(d.refractory_rounding) for (n, d) in rules.descriptor.nodes))
    for name in sort!(collect(keys(circuit.nodes)))
        pop = circuit.nodes[name]
        _check_fits_int32(length(pop.node_id), "nodes of population $name")
        if _population_is_virtual(pop)
            _add_virtual!(built, pop)
        else
            _add_simulated!(built, pop, circuit, templates, dt, v_init, options)
        end
    end
    _construct_glif_populations!(built, circuit, dt, v_init, rules)
    _warn_refractory(built, dt)
    return built
end

# One warning for all GLIF types whose refractory step count differs from NEST's.
function _warn_refractory(built, dt::Real)
    isempty(built.refractory) && return nothing
    values = sort!(unique(last.(built.refractory)))
    @warn "$(length(built.refractory)) GLIF populations have t_ref that is not a multiple of " *
          "dt = $dt ms (t_ref in ms: $(join(values, ", "))): NEST counts ceil(t_ref/dt) refractory " *
          "steps, SNNModels round(t_ref/dt); set nodes.<population>.refractory_rounding: ceil in the descriptor " *
          "to shift t_ref to the NEST step count"
    return nothing
end

# Error if `n` cannot be an SNNModels index (populations and synapses use Int32).
function _check_fits_int32(n::Integer, what::AbstractString)
    n <= typemax(Int32) ||
        throw(ArgumentError("$what: $n exceeds the Int32 indices of SNNModels"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Virtual populations
# ---------------------------------------------------------------------------------------

function _add_virtual!(built, pop::NodePopulation)
    key = _claim_key!(built, Symbol(pop.name), pop.name, nothing)
    n = length(pop.node_id)
    built.populations[key] = Identity(; N = n, name = pop.name)
    _register_rows!(built, pop, key, collect(1:n))
    built.weight_scale[key] = 1.0
    push!(built.virtual, pop.name)
    return built
end

# Keys that `compose(pops, syns, stims; name, silent, time)` treats specially (SNNModels
# 2.4.0, src/utils/util.jl: `name` is skipped inside containers, `pop`, `syn` and `stim` are
# descended into): a component with one of these keys would be lost or misplaced.
const _COMPOSE_KEYWORDS = (:name, :silent, :time, :pop, :syn, :stim)

# Reserve the SNN key of a SONATA population (or one node type of it). Split keys such as
# `A_100` can coincide with a SONATA population really named `A_100`: refuse instead of
# silently replacing one population with the other.
function _claim_key!(built, key::Symbol, popname::AbstractString, type_id)
    what = type_id === nothing ? "population $popname" : "population $popname, node type $type_id"
    key in _COMPOSE_KEYWORDS && throw(ArgumentError(
        "$what: key $key is reserved (keyword of SNNModels compose); rename the population"))
    haskey(built.node_map, key) && throw(ArgumentError(
        "$what: SNN key $key is already used by population $(first(built.node_map[key])); " *
        "rename one of the populations"))
    return key
end

# Record the SNN key and local index of `rows` (local index = rank among `rows`).
function _register_rows!(built, pop::NodePopulation, key::Symbol, rows::Vector{Int})
    n = length(pop.node_id)
    row_key = get!(() -> fill(Symbol(""), n), built.row_key, pop.name)
    row_local = get!(() -> zeros(Int, n), built.row_local, pop.name)
    for (local_index, row) in enumerate(rows)
        row_key[row] = key
        row_local[row] = local_index
    end
    built.node_map[key] = (pop.name, pop.node_id[rows])
    return built
end

# ---------------------------------------------------------------------------------------
# Simulated populations: one IF per node type, one GLIF per class
# ---------------------------------------------------------------------------------------

function _add_simulated!(built, pop::NodePopulation, circuit, templates, dt, v_init, options)
    type_ids = sort!(unique(pop.node_type_id))
    glif_types = Int[]
    for type_id in type_ids
        rows = findall(==(type_id), pop.node_type_id)
        template = _uniform_attribute(pop, rows, "model_template")
        if template == GLIF_DOUBLE_ALPHA_TEMPLATE
            push!(glif_types, type_id)
            continue
        end
        key = length(type_ids) == 1 ? Symbol(pop.name) : Symbol(pop.name, "_", type_id)
        _claim_key!(built, key, pop.name, type_id)
        neurons, scale = _build_node_type(pop, rows, key, circuit, templates, dt)
        v_init === nothing || (neurons.v .= v_init)
        built.populations[key] = neurons
        built.weight_scale[key] = scale
        _register_rows!(built, pop, key, rows)
    end
    isempty(glif_types) || _add_glif_classes!(built, pop, circuit, glif_types, length(type_ids), options)
    return built
end

# The value of a string attribute shared by all `rows` (one node type).
function _uniform_attribute(pop::NodePopulation, rows, name)
    values = unique(_node_attribute(pop, row, name) for row in rows)
    length(values) == 1 ||
        throw(ArgumentError("node population $(pop.name): $name differs within node type " *
                            "$(pop.node_type_id[first(rows)])"))
    return only(values)
end

# Build the `IF` population of one node type; return it and its weight scale.
function _build_node_type(pop, rows, key, circuit, templates, dt)
    template_name = _uniform_attribute(pop, rows, "model_template")
    template_name isa String ||
        throw(ArgumentError("node population $(pop.name): node type $(pop.node_type_id[first(rows)]) " *
                            "has no model_template"))
    dynamics_file = _uniform_attribute(pop, rows, "dynamics_params")
    overrides = _per_node_parameters(pop, rows)

    if template_name == "snn:IF"
        # Exact SNNModels description: per-node values would silently differ from the file.
        isempty(overrides) ||
            throw(ArgumentError("node population $(pop.name): per-node dynamics_params are not " *
                                "allowed for snn:IF node types"))
        path = _dynamics_path(circuit, dynamics_file, pop)
        return _deserialize_if(_read_json(path), length(rows), path), 1.0
    end

    template = get(templates, template_name, nothing)
    template === nothing && throw(ArgumentError(
        "node population $(pop.name): unknown model_template $template_name; available: " *
        "$(join(sort!(collect(keys(templates))), ", ")). Add a `PointNeuronTemplate` to `templates`."))

    params = dynamics_file === nothing ? Dict{String,Float64}() :
             _numeric_parameters(_dynamics_path(circuit, dynamics_file, pop))
    merge!(params, overrides)
    parts = _apply_template(template, template_name, params, dt, String(key))
    neurons = IF(; N = length(rows), param = parts.param, synapse = parts.synapse,
                 spike = parts.spike, name = String(key))
    neurons.I .= parts.I
    return neurons, parts.weight_scale
end

# ---------------------------------------------------------------------------------------
# GLIF double-alpha classes
# ---------------------------------------------------------------------------------------

# A class collected from the node types, awaiting construction: the SONATA rows (ascending), the
# type spec and label of every node type of the class, and the row in that table of each neuron.
struct _GlifPending
    popname::String
    rows::Vector{Int}
    specs::Vector{GlifTypeSpec}
    labels::Vector{String}
    index::Vector{Int}
    n_ports::Int
end

# Class label of a node type: the `class_column` value of its rows (relabelled by the merge
# map), or `nothing` when the column is absent.
function _class_label(pop, rows, options)
    options.column === nothing && return nothing
    value = _uniform_attribute(pop, rows, options.column)
    value === nothing && return nothing
    value isa String || throw(ArgumentError(
        "node population $(pop.name): $(options.column) of node type $(pop.node_type_id[first(rows)]) " *
        "is not a string"))
    return get(options.merge, value, value)
end

# Group the GLIF node types `type_ids` of `pop` by class and register one pending population
# per class; the SNN key is the class label (`<pop>_<type id>` or the population name for types
# without class label).
function _add_glif_classes!(built, pop, circuit, type_ids, n_types, options)
    classes = Dict{Symbol,Vector{Int}}()
    for type_id in type_ids
        rows = findall(==(type_id), pop.node_type_id)
        label = _class_label(pop, rows, options)
        key = label !== nothing ? Symbol(label) :
              n_types == 1 ? Symbol(pop.name) : Symbol(pop.name, "_", type_id)
        push!(get!(Vector{Int}, classes, key), type_id)
    end
    for key in sort!(collect(keys(classes)))
        _claim_key!(built, key, pop.name, nothing)
        types = classes[key]
        rows = sort!(reduce(vcat, [findall(==(t), pop.node_type_id) for t in types]))
        index_of_type = Dict(t => i for (i, t) in enumerate(types))
        index = [index_of_type[pop.node_type_id[row]] for row in rows]
        specs, labels = GlifTypeSpec[], String[]
        for type_id in types
            type_rows = findall(==(type_id), pop.node_type_id)
            where = "population $(pop.name), node type $type_id"
            dynamics_file = _uniform_attribute(pop, type_rows, "dynamics_params")
            params = dynamics_file === nothing ? Dict{String,Any}() :
                     _read_json(_dynamics_path(circuit, dynamics_file, pop))
            merge!(params, _per_node_parameters(pop, type_rows))
            push!(specs, _glif_type_spec(params, where; refractory = get(options.refractory, pop.name, :round),
                                         dt = options.dt))
            push!(labels, string(type_id))
        end
        built.glif[key] = _GlifPending(pop.name, rows, specs, labels, index, n_ports(first(specs)))
        built.weight_scale[key] = 1.0
        _register_rows!(built, pop, key, rows)
    end
    return built
end

# Construct the GLIF populations of the pending classes, with the polarity of the ports read
# from the edge weights.
function _construct_glif_populations!(built, circuit, dt, v_init, rules)
    isempty(built.glif) && return built
    polarity = _scan_glif_polarity(circuit, built, rules)
    for key in sort!(collect(keys(built.glif)))
        pending = built.glif[key]
        class = _glif_class(pending.specs, pending.labels, pending.index, polarity[key],
                            "population $(pending.popname), class $key")
        neurons = GLIF(; N = length(pending.rows), param = class.param, synapse = class.synapse,
                       VFT = Vector{_GLIF_FLOAT}, name = String(key))
        for (set, v_m) in enumerate(class.v_init)
            v_m === nothing || (neurons.v[pending.index .== set] .= v_m)
        end
        v_init === nothing || (neurons.v .= v_init)
        built.populations[key] = neurons
        for spec in pending.specs
            t_ref = Float64(spec.param.t_ref)
            nest_steps = nest_refractory_steps(t_ref, dt)
            nest_steps == round(Int, t_ref / dt) || push!(built.refractory, (key, t_ref))
        end
    end
    return built
end

# ---------------------------------------------------------------------------------------
# Dynamics parameters
# ---------------------------------------------------------------------------------------

# Path of a dynamics_params file in the point-neuron component directory.
function _dynamics_path(circuit, file, pop::NodePopulation)
    file isa String || throw(ArgumentError("node population $(pop.name): dynamics_params is missing"))
    dir = get(circuit.components, "point_neuron_models_dir", nothing)
    dir === nothing && throw(ArgumentError(
        "circuit config has no components.point_neuron_models_dir (needed for $file)"))
    path = _component_file(dir, file, "node population $(pop.name): dynamics_params")
    isfile(path) || throw(ArgumentError("dynamics_params file not found: $path"))
    return path
end

# A dynamics JSON file as name => Float64 (every value must be a number).
function _numeric_parameters(path::AbstractString)
    params = Dict{String,Float64}()
    for (name, value) in _read_json(path)
        (value isa Real && !(value isa Bool)) ||
            throw(ArgumentError("$path: dynamics parameter $name is not a number ($(repr(value)))"))
        # Checked after conversion: JSON reads 1e999 as a finite BigFloat that is Inf in Float64.
        number = Float64(value)
        isfinite(number) ||
            throw(ArgumentError("$path: dynamics parameter $name is not finite in Float64 ($value)"))
        params[name] = number
    end
    return params
end

# Per-node HDF5 values `dynamics_params/<p>` of `rows`; each must be equal for all rows,
# because an IF population has one parameter set.
function _per_node_parameters(pop::NodePopulation, rows)
    params = Dict{String,Float64}()
    prefix = "dynamics_params/"
    names = unique(k for g in values(pop.groups) for k in keys(g) if startswith(k, prefix))
    for name in names
        values = unique(_node_attribute(pop, row, name) for row in rows)
        length(values) == 1 || throw(ArgumentError(
            "node population $(pop.name): per-node parameter $(chopprefix(name, prefix)) varies " *
            "within node type $(pop.node_type_id[first(rows)]): IF has one parameter set per population"))
        value = only(values)
        value isa Float64 || continue
        isfinite(value) || throw(ArgumentError(
            "node population $(pop.name): per-node parameter $(chopprefix(name, prefix)) is not finite ($value)"))
        params[chopprefix(name, prefix)] = value
    end
    return params
end
