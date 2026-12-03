# Manifest variables and path resolution of SONATA configs.
#
# Inputs:  the `manifest` object of a circuit or simulation config, path strings from the
#          same config, and the directory of that config file.
# Outputs: a `Dict{String,String}` of expanded variables, absolute normalised paths.
#
# Only manifest variables are substituted: no environment variables, no `~`, no globbing.

# ---------------------------------------------------------------------------------------
# Variable references
# ---------------------------------------------------------------------------------------

# A reference is `${NAME}` or `$NAME`; the braced form lets a name be followed by letters.
const _VARIABLE_REFERENCE = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)"

# Bound on substitution passes: chains longer than this are treated as cycles.
const _MAX_MANIFEST_PASSES = 32

# Name captured by a match of `_VARIABLE_REFERENCE` (braced or bare form).
function _reference_name(m::RegexMatch)
    braced = m.captures[1]
    return String(braced === nothing ? something(m.captures[2]) : braced)
end

# Replace every variable reference in `s` by its value in `vars`.
# An unknown name is an error: a silently unexpanded `$X` would become a wrong path later.
function _substitute(s::AbstractString, vars::AbstractDict{String,String})
    result = IOBuffer()
    last = 1
    for m in eachmatch(_VARIABLE_REFERENCE, s)
        name = _reference_name(m)
        haskey(vars, name) ||
            throw(ArgumentError("undefined manifest variable \$$name in \"$s\""))
        print(result, SubString(s, last, m.offset - 1), vars[name])
        last = m.offset + ncodeunits(m.match)
    end
    print(result, SubString(s, last))
    return String(take!(result))
end

_has_reference(s::AbstractString) = occursin(_VARIABLE_REFERENCE, s)

# ---------------------------------------------------------------------------------------
# Manifest expansion
# ---------------------------------------------------------------------------------------

"""
    _expand_manifest(manifest) -> Dict{String,String}

Expand the variables of a config `manifest` (keys `"\$NAME"` or `"NAME"`) so that no value
refers to another variable. Undefined variables and cycles are `ArgumentError`s.
"""
function _expand_manifest(manifest::AbstractDict)
    vars = Dict{String,String}()
    for (key, value) in manifest
        value isa AbstractString ||
            throw(ArgumentError("manifest value of $key must be a string, got $(repr(value))"))
        vars[String(lstrip(String(key), '\$'))] = String(value)
    end

    # Substitute repeatedly: each pass resolves one more level of chaining.
    # A chain that is still unresolved after the bound must loop back on itself.
    for _ in 1:_MAX_MANIFEST_PASSES
        any(_has_reference, values(vars)) || return vars
        for (name, value) in vars
            vars[name] = _substitute(value, vars)
        end
    end
    any(_has_reference, values(vars)) &&
        throw(ArgumentError("manifest variables are cyclic (still unresolved after " *
                            "$_MAX_MANIFEST_PASSES substitution passes)"))
    return vars
end

# ---------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------

"""
    _resolve_path(value, vars, basedir) -> String

Substitute manifest variables in `value`; a relative result is joined to `basedir` (the
directory of the config that contains the path).
"""
function _resolve_path(value::AbstractString, vars::AbstractDict{String,String},
                       basedir::AbstractString)
    path = _substitute(value, vars)
    return isabspath(path) ? normpath(path) : normpath(joinpath(basedir, path))
end
