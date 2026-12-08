# Exact (de)serialisation of SNNModels `IF` populations, used for node types whose
# `model_template` is `snn:IF` (the dynamics_params JSON written by the exporter).
#
# Inputs:  an `IF` population (serialise); a parsed JSON object and a neuron count
#          (deserialise).
# Outputs: a `Dict{String,Any}` ready for JSON; a rebuilt `IF` population.
#
# File content selects types only through the `const` whitelists below: no `eval`, no
# `getfield(SNNModels, Symbol(...))`. Values are stored as Float64, which represents every
# Float32 and Float64 exactly; JSON.jl writes the shortest decimal that round-trips.

# ---------------------------------------------------------------------------------------
# Whitelists
# ---------------------------------------------------------------------------------------

const _SNN_SCHEMA_VERSION = 1

const _SNN_FLOAT_TYPES = Dict("Float32" => Float32, "Float64" => Float64)

const _SNN_SYNAPSE_TYPES = Dict{String,Type}(
    "DoubleExpSynapse" => DoubleExpSynapse,
    "SingleExpSynapse" => SingleExpSynapse,
    "CurrentSynapse" => CurrentSynapse,
    "DoubleExpCurrentSynapse" => DoubleExpCurrentSynapse,
    "DeltaSynapse" => DeltaSynapse,
)

const _SNN_TOP_KEYS = ("snnsonata_schema", "model", "name", "float_type", "param", "synapse",
                       "spike", "I")

# ---------------------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------------------

# All fields of a parameter struct as Float64, plus its type name.
function _struct_dict(x, type_name::AbstractString)
    d = Dict{String,Any}("type" => type_name)
    for f in fieldnames(typeof(x))
        d[string(f)] = Float64(getfield(x, f))
    end
    return d
end

"""
    _serialize_if(pop) -> Dict{String,Any}

The `snn:IF` dynamics description of an `IF` population (all parameter fields, synapse
model and spike parameters, uniform external current).
"""
function _serialize_if(pop)
    float_type = eltype(pop.v)
    type_name = string(nameof(float_type))
    haskey(_SNN_FLOAT_TYPES, type_name) ||
        throw(ArgumentError("population $(pop.name): float type $float_type is not exportable " *
                            "(Float32 or Float64)"))

    synapse_name = string(nameof(typeof(pop.synapse)))
    haskey(_SNN_SYNAPSE_TYPES, synapse_name) ||
        throw(ArgumentError("population $(pop.name): synapse model $synapse_name is not exportable " *
                            "(supported: $(join(sort!(collect(keys(_SNN_SYNAPSE_TYPES))), ", ")))"))

    # One current per population in the file format: a varying I cannot be written.
    allequal(pop.I) ||
        throw(ArgumentError("population $(pop.name): heterogeneous external current I is not " *
                            "exportable in Tier 1"))

    return Dict{String,Any}(
        "snnsonata_schema" => _SNN_SCHEMA_VERSION, "model" => "IF", "name" => pop.name,
        "float_type" => type_name,
        "param" => _struct_dict(pop.param, "IFParameter"),
        "synapse" => _struct_dict(pop.synapse, synapse_name),
        "spike" => _struct_dict(pop.spike, "PostSpike"),
        "I" => isempty(pop.I) ? 0.0 : Float64(first(pop.I)))
end

# ---------------------------------------------------------------------------------------
# Deserialisation (strict)
# ---------------------------------------------------------------------------------------

# Keys of `d` must be exactly `expected`.
function _check_exact_keys(d::AbstractDict, expected, where)
    missing_keys = setdiff(expected, keys(d))
    extra_keys = setdiff(keys(d), expected)
    isempty(missing_keys) ||
        throw(ArgumentError("$where: missing key(s) $(join(sort!(collect(missing_keys)), ", "))"))
    isempty(extra_keys) ||
        throw(ArgumentError("$where: extra key(s) $(join(sort!(collect(extra_keys)), ", "))"))
    return nothing
end

function _json_number(d::AbstractDict, key, where)
    value = d[key]
    (value isa Real && !(value isa Bool)) ||
        throw(ArgumentError("$where: $key must be a number, got $(repr(value))"))
    return Float64(value)
end

function _json_object(d::AbstractDict, key, where)
    value = d[key]
    value isa AbstractDict || throw(ArgumentError("$where: $key must be an object"))
    return value
end

# Keyword values of a whitelisted parameter struct `T` from its JSON object.
function _struct_kwargs(d::AbstractDict, T::Type, FT::Type, where)
    fields = [String(f) for f in fieldnames(T)]
    _check_exact_keys(d, ["type"; fields], where)
    return Dict{Symbol,FT}(Symbol(f) => FT(_json_number(d, f, where)) for f in fields)
end

# The `type` entry of a component object, checked against the allowed names.
function _component_type(d::AbstractDict, allowed, where)
    name = get(d, "type", nothing)
    (name isa AbstractString && name in allowed) ||
        throw(ArgumentError("$where: unsupported type $(repr(name)) (allowed: $(join(allowed, ", ")))"))
    return String(name)
end

"""
    _deserialize_if(d, N, where) -> IF

Rebuild an `IF` population of `N` neurons from its `snn:IF` description. Any missing or
extra key, non-numeric value, unknown type or schema version other than 1 is an
`ArgumentError` mentioning `where` (the file).
"""
function _deserialize_if(d::AbstractDict, N::Integer, where::AbstractString)
    _check_exact_keys(d, _SNN_TOP_KEYS, where)
    # `true == 1` and `1.0 == 1` in Julia: require an integer that is not a Bool.
    schema = d["snnsonata_schema"]
    (schema isa Integer && !(schema isa Bool) && schema == _SNN_SCHEMA_VERSION) ||
        throw(ArgumentError("$where: snnsonata_schema $(repr(d["snnsonata_schema"])) is not supported (expected 1)"))
    d["model"] == "IF" || throw(ArgumentError("$where: model $(repr(d["model"])) is not supported (expected IF)"))
    d["name"] isa AbstractString || throw(ArgumentError("$where: name must be a string"))
    FT = get(_SNN_FLOAT_TYPES, d["float_type"], nothing)
    FT === nothing && throw(ArgumentError("$where: float_type $(repr(d["float_type"])) is not Float32 or Float64"))

    param_d = _json_object(d, "param", where)
    _component_type(param_d, ("IFParameter",), "$where: param")
    param = IFParameter(; FT, _struct_kwargs(param_d, IFParameter, FT, "$where: param")...)

    spike_d = _json_object(d, "spike", where)
    _component_type(spike_d, ("PostSpike",), "$where: spike")
    spike = PostSpike(; FT, _struct_kwargs(spike_d, PostSpike, FT, "$where: spike")...)

    synapse = _deserialize_synapse(_json_object(d, "synapse", where), FT, "$where: synapse")

    pop = IF(; N, param, synapse, spike, name = String(d["name"]), VFT = Vector{FT})
    pop.I .= FT(_json_number(d, "I", where))
    return pop
end

function _deserialize_synapse(d::AbstractDict, FT::Type, where)
    name = _component_type(d, sort!(collect(keys(_SNN_SYNAPSE_TYPES))), where)
    S = _SNN_SYNAPSE_TYPES[name]
    # DeltaSynapse has no fields and no float type parameter.
    S === DeltaSynapse && (_check_exact_keys(d, ["type"], where); return DeltaSynapse())
    return S(; FT, _struct_kwargs(d, S, FT, where)...)
end
