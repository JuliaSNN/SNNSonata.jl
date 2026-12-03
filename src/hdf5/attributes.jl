# Low-level HDF5 helpers shared by the SONATA readers and writers.
#
# Inputs:  open HDF5 files, groups, datasets and attributes (HDF5.jl handles).
# Outputs: Julia vectors with checked element types; attributes written on given handles.
#
# Nothing here opens or creates files: callers own the handles.

# ---------------------------------------------------------------------------------------
# Root attributes (SONATA spec, "HDF5 files")
# ---------------------------------------------------------------------------------------

const _SONATA_MAGIC = UInt32(0x0A7A)
const _SONATA_VERSION = UInt32[0, 1]

"""
    _write_root_attributes!(file)

Write the SONATA `magic` and `version` attributes on the root of an open HDF5 file.
"""
function _write_root_attributes!(file::HDF5.File)
    attributes(file)["magic"] = _SONATA_MAGIC
    attributes(file)["version"] = _SONATA_VERSION
    return file
end

# ---------------------------------------------------------------------------------------
# Population names
# ---------------------------------------------------------------------------------------

# Population names become HDF5 group names (and, in the builder, Symbols): a `/` would
# create nested groups and `\0` would truncate the name.
function _check_population_name(name::AbstractString)
    (isempty(name) || occursin('/', name) || occursin('\0', name)) &&
        throw(ArgumentError("invalid population name $(repr(name)): " *
                            "must be non-empty and contain no '/' or NUL"))
    return name
end

# ---------------------------------------------------------------------------------------
# Child lookup
# ---------------------------------------------------------------------------------------
#
# HDF5.jl's `parent[name]` returns a Union of object kinds (Dataset, Group, Datatype). These
# accessors narrow it to one concrete type, so callers and JET see what they get, and turn a
# missing child or a child of the wrong kind into a clear error.

_has_dataset(parent, name::AbstractString) = haskey(parent, name) && parent[name] isa HDF5.Dataset
_has_group(parent, name::AbstractString) = haskey(parent, name) && parent[name] isa HDF5.Group

function _dataset(parent, name::AbstractString, where::AbstractString)::HDF5.Dataset
    object = haskey(parent, name) ? parent[name] : nothing
    object isa HDF5.Dataset || throw(ArgumentError("$where: missing required dataset $name"))
    return object
end

function _group(parent, name::AbstractString, where::AbstractString)::HDF5.Group
    object = haskey(parent, name) ? parent[name] : nothing
    object isa HDF5.Group || throw(ArgumentError("$where: missing group $name"))
    return object
end

# ---------------------------------------------------------------------------------------
# Typed dataset reads
# ---------------------------------------------------------------------------------------

"""
    _read_ints(ds) -> Vector{Int}

Read a 1-D integer dataset of any integer dtype as `Int`. Negative values are refused:
every integer dataset of SONATA is an id or an index.
"""
function _read_ints(ds::HDF5.Dataset)
    ndims(ds) == 1 || throw(ArgumentError("$(HDF5.name(ds)): expected a 1-D dataset"))
    raw = read(ds)
    eltype(raw) <: Integer ||
        throw(ArgumentError("$(HDF5.name(ds)): expected integers, found $(eltype(raw))"))
    any(<(0), raw) && throw(ArgumentError("$(HDF5.name(ds)): negative values"))
    # Values above typemax(Int) cannot be ids of any file that fits in memory.
    any(>(typemax(Int)), raw) && throw(ArgumentError("$(HDF5.name(ds)): values beyond typemax(Int)"))
    return Vector{Int}(raw)
end

"""
    _read_floats(ds) -> Vector{Float64}

Read a 1-D numeric dataset as `Float64`.
"""
function _read_floats(ds::HDF5.Dataset)
    ndims(ds) == 1 || throw(ArgumentError("$(HDF5.name(ds)): expected a 1-D dataset"))
    raw = read(ds)
    eltype(raw) <: Real ||
        throw(ArgumentError("$(HDF5.name(ds)): expected numbers, found $(eltype(raw))"))
    return Vector{Float64}(raw)
end

"""
    _string_attribute(obj, name) -> Union{Nothing,String}

The string attribute `name` of `obj`, or `nothing` if it is absent or not a string.
"""
function _string_attribute(obj::Union{HDF5.File,HDF5.Group,HDF5.Dataset}, name::AbstractString)
    haskey(attributes(obj), name) || return nothing
    value = read(attributes(obj)[name])
    return value isa AbstractString ? String(value) : nothing
end

# ---------------------------------------------------------------------------------------
# Group attribute datasets (node and edge groups)
# ---------------------------------------------------------------------------------------

"""
    _read_group_datasets(group, where) -> (Dict{String,Vector}, skipped::Vector{String})

Read every 1-D attribute dataset of a node or edge group, and the per-element dynamics
parameters under `dynamics_params/` (stored with the key `"dynamics_params/<name>"`).
Multi-dimensional datasets are returned in `skipped` (not used in Tier 1). An explicit
`@library` enumeration is refused. `where` labels errors.
"""
function _read_group_datasets(group::HDF5.Group, where::AbstractString)
    columns = Dict{String,Vector}()
    skipped = String[]
    for name in keys(group)
        name == "@library" && throw(ArgumentError(
            "$where: explicit @library enumerations are not supported by SNNSonata"))

        if name == "dynamics_params" && _has_group(group, name)
            # Per-element dynamics overrides: one dataset per parameter.
            params = _group(group, name, where)
            for param in keys(params)
                _has_dataset(params, param) || continue
                _read_column!(columns, skipped, _dataset(params, param, where), "dynamics_params/$param")
            end
        elseif _has_dataset(group, name)
            _read_column!(columns, skipped, _dataset(group, name, where), name)
        end
    end
    return columns, skipped
end

# Store one dataset as a Float64, Int or String column, or record it as skipped.
function _read_column!(columns, skipped, ds::HDF5.Dataset, key::String)
    if ndims(ds) != 1
        push!(skipped, key)
        return columns
    end
    raw = read(ds)
    columns[key] = if eltype(raw) <: AbstractString
        Vector{String}(raw)
    elseif eltype(raw) <: Integer
        Vector{Int}(raw)
    elseif eltype(raw) <: Real
        Vector{Float64}(raw)
    else
        push!(skipped, key)
        return columns
    end
    return columns
end

# ---------------------------------------------------------------------------------------
# The `sorting` attribute of spike files: an HDF5 enum over uint8
# ---------------------------------------------------------------------------------------
#
# libsonata and BMTK write `sorting` as an enum {none = 0, by_id = 1, by_time = 2}.
# HDF5.jl 0.17 wraps `H5Tenum_insert` but not `H5Tenum_create` / `H5Tenum_nameof`, so those
# two are called directly through `ccall` on the libhdf5 that HDF5.jl loads.

# Module-level alias: `ccall` signatures may not refer to local variables.
const _H5API = HDF5.API

const _SORTING_VALUES = (none = UInt8(0), by_id = UInt8(1), by_time = UInt8(2))

# Spellings accepted on read; `by_gid` is the legacy BMTK name of `by_id`.
const _SORTING_NAMES = Dict("none" => :none, "by_id" => :by_id, "by_time" => :by_time,
                            "by_gid" => :by_id)

# Create the enum datatype; the caller must close it.
function _create_sorting_enum()
    dtype = ccall((:H5Tenum_create, _H5API.libhdf5), _H5API.hid_t, (_H5API.hid_t,),
                  _H5API.H5T_STD_U8LE)
    dtype < 0 && error("H5Tenum_create failed")
    for (name, value) in pairs(_SORTING_VALUES)
        _H5API.h5t_enum_insert(dtype, String(name), Ref(value))
    end
    return dtype
end

"""
    _write_sorting_enum!(group, sorting::Symbol)

Write the attribute `sorting` of a spike population group as an HDF5 enum over uint8.
"""
function _write_sorting_enum!(group::HDF5.Group, sorting::Symbol)
    value = Ref(getfield(_SORTING_VALUES, sorting))
    dtype = _create_sorting_enum()
    try
        space = _H5API.h5s_create(_H5API.H5S_SCALAR)
        try
            attr = _H5API.h5a_create(HDF5.checkvalid(group), "sorting", dtype, space,
                                  _H5API.H5P_DEFAULT, _H5API.H5P_DEFAULT)
            try
                _H5API.h5a_write(attr, dtype, value)
            finally
                _H5API.h5a_close(attr)
            end
        finally
            _H5API.h5s_close(space)
        end
    finally
        _H5API.h5t_close(dtype)
    end
    return group
end

# Member name of an enum attribute (`read` alone returns only the raw integer).
function _enum_member_name(attr::HDF5.Attribute)
    dtype = HDF5.datatype(attr)
    try
        value = Ref{UInt8}(read(attr))
        buffer = zeros(UInt8, 64)
        status = ccall((:H5Tenum_nameof, _H5API.libhdf5), _H5API.herr_t,
                       (_H5API.hid_t, Ptr{Cvoid}, Ptr{UInt8}, Csize_t),
                       dtype, value, buffer, length(buffer))
        status < 0 && throw(ArgumentError("sorting enum value $(value[]) has no name"))
        return unsafe_string(pointer(buffer))
    finally
        close(dtype)
    end
end

# True if the attribute's datatype is an HDF5 enum.
function _is_enum_attribute(attr::HDF5.Attribute)
    dtype = HDF5.datatype(attr)
    try
        return HDF5.API.h5t_get_class(dtype) == HDF5.API.H5T_ENUM
    finally
        close(dtype)
    end
end

"""
    _read_sorting(group) -> Symbol

The `sorting` of a spike group (`:none` if absent), from an enum or a string attribute.
"""
function _read_sorting(group::HDF5.Group)
    haskey(attributes(group), "sorting") || return :none
    attr = attributes(group)["sorting"]
    name = _is_enum_attribute(attr) ? _enum_member_name(attr) : read(attr)
    name isa AbstractString && haskey(_SORTING_NAMES, name) && return _SORTING_NAMES[name]
    throw(ArgumentError("$(HDF5.name(group)): unknown sorting $(repr(name))"))
end
