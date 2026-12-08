# Manifest variables and path resolution of SONATA configs.
#
# Inputs:  the `manifest` object of a circuit or simulation config, path strings from the
#          same config, and the directory of that config file.
# Outputs: a `Dict{String,String}` of expanded variables, absolute normalised paths.
#
# Only manifest variables (and the BMTK built-in `configdir`) are substituted: no
# environment variables, no `~`, no globbing.

# ---------------------------------------------------------------------------------------
# Variable references
# ---------------------------------------------------------------------------------------

# A reference is `${NAME}` or `$NAME`; the braced form lets a name be followed by letters.
const _VARIABLE_REFERENCE = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)"

# Longest expanded manifest value (bytes). Acyclic chains such as `B = $A$A, C = $B$B, ...`
# double at every level; the cap turns that memory blow-up into an error.
const _MAX_MANIFEST_VALUE_LENGTH = 64 * 1024

# Longest total expanded length of all manifest values (bytes). Each value is under the cap
# above, but thousands of them could still exhaust memory.
const _MAX_MANIFEST_TOTAL_LENGTH = 16 * 1024 * 1024

# Most variables in one manifest. Cycle detection and expansion are depth-first, with a
# recursion depth up to the length of the longest reference chain: bounding the count
# bounds the depth, so a crafted chain cannot overflow the stack. Real manifests have a
# handful of variables.
const _MAX_MANIFEST_VARIABLES = 10_000

# Name captured by a match of `_VARIABLE_REFERENCE` (braced or bare form).
function _reference_name(m::RegexMatch)
    braced = m.captures[1]
    return String(braced === nothing ? something(m.captures[2]) : braced)
end

# Names referenced by a value, in order of appearance.
_references(s::AbstractString) = String[_reference_name(m) for m in eachmatch(_VARIABLE_REFERENCE, s)]

# Replace every variable reference in `s` by its value in `vars`.
# An unknown name is an error: a silently unexpanded `$X` would become a wrong path later.
# The result is checked against `max_length` while it is built, so it never grows past it.
function _substitute(s::AbstractString, vars::AbstractDict{String,String};
                     max_length::Int = typemax(Int))
    result = IOBuffer()
    last = 1
    for m in eachmatch(_VARIABLE_REFERENCE, s)
        name = _reference_name(m)
        haskey(vars, name) ||
            throw(ArgumentError("undefined manifest variable \$$name in \"$s\""))
        print(result, SubString(s, last, m.offset - 1), vars[name])
        position(result) > max_length && _too_long(s, max_length)
        last = m.offset + ncodeunits(m.match)
    end
    print(result, SubString(s, last))
    position(result) > max_length && _too_long(s, max_length)
    return String(take!(result))
end

_too_long(s, max_length) =
    throw(ArgumentError("manifest value \"$s\" expands to a string longer than " *
                        "$max_length bytes"))

# ---------------------------------------------------------------------------------------
# Cycle detection on the reference graph
# ---------------------------------------------------------------------------------------

# Depth-first search from `name`. `state[name]` is :visiting while `name` is on the current
# path (`stack`) and :done once all its references are known to be acyclic. Reaching a
# :visiting name again closes a cycle, which is reported as `A -> B -> A`.
function _visit_references!(state::Dict{String,Symbol}, stack::Vector{String},
                            vars::AbstractDict{String,String}, name::String)
    status = get(state, name, :new)
    status === :done && return nothing
    if status === :visiting
        cycle = [stack[findfirst(==(name), stack)::Int:end]; name]
        throw(ArgumentError("manifest variables are cyclic: $(join(cycle, " -> "))"))
    end

    state[name] = :visiting
    push!(stack, name)
    for ref in _references(vars[name])
        # Undefined names are not edges; `_substitute` reports them with their context.
        haskey(vars, ref) && _visit_references!(state, stack, vars, ref)
    end
    pop!(stack)
    state[name] = :done
    return nothing
end

function _check_acyclic(vars::AbstractDict{String,String})
    state = Dict{String,Symbol}()
    stack = String[]
    # Sorted start order: the reported cycle does not depend on Dict iteration order.
    for name in sort!(collect(keys(vars)))
        _visit_references!(state, stack, vars, name)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Manifest expansion
# ---------------------------------------------------------------------------------------

# Expand `name` after the variables it refers to (memoised in `expanded`). The graph is
# known to be acyclic here, so the recursion depth is at most the number of variables.
function _expand_variable!(expanded::Dict{String,String}, vars::AbstractDict{String,String},
                           name::String)
    haskey(expanded, name) && return expanded[name]
    value = vars[name]
    for ref in _references(value)
        haskey(vars, ref) && _expand_variable!(expanded, vars, ref)
    end
    return expanded[name] = _substitute(value, expanded; max_length = _MAX_MANIFEST_VALUE_LENGTH)
end

"""
    _expand_manifest(manifest; builtins = Dict()) -> Dict{String,String}

Expand the variables of a config `manifest` (keys `"\$NAME"` or `"NAME"`) so that no value
refers to another variable. `builtins` are literal values (not expanded) available to every
value, unless the manifest defines the same name. Undefined variables, cycles (named in the
error), more than 10000 variables, values longer than 64 KiB after expansion and more than
16 MiB of expanded values in total are `ArgumentError`s.
"""
function _expand_manifest(manifest::AbstractDict;
                          builtins::AbstractDict{String,String} = Dict{String,String}())
    length(manifest) <= _MAX_MANIFEST_VARIABLES ||
        throw(ArgumentError("a manifest may define at most $_MAX_MANIFEST_VARIABLES " *
                            "manifest variables, got $(length(manifest))"))
    vars = Dict{String,String}()
    for (key, value) in manifest
        value isa AbstractString ||
            throw(ArgumentError("manifest value of $key must be a string, got $(repr(value))"))
        vars[String(lstrip(String(key), '\$'))] = String(value)
    end

    # Cycles are found on the reference graph before any substitution: substituting a
    # self-referencing value such as `$A$A` would grow without bound.
    _check_acyclic(vars)

    # Built-ins seed the result as already expanded; an explicit manifest entry wins.
    expanded = Dict{String,String}(name => value for (name, value) in builtins
                                   if !haskey(vars, name))
    total = 0
    for name in keys(vars)
        # `_expand_variable!` memoises: each variable is counted once, when first expanded.
        before = length(expanded)
        value = _expand_variable!(expanded, vars, name)
        length(expanded) > before && (total += ncodeunits(value))
        total > _MAX_MANIFEST_TOTAL_LENGTH &&
            throw(ArgumentError("manifest values expand to more than " *
                                "$_MAX_MANIFEST_TOTAL_LENGTH bytes in total"))
    end
    return expanded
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

# ---------------------------------------------------------------------------------------
# Files named in the types tables
# ---------------------------------------------------------------------------------------

"""
    _component_file(dir, file, what) -> String

Absolute path of `file`, a name read from a types table (e.g. `dynamics_params`), inside
the component directory `dir`. The tables are untrusted input: absolute names, NUL bytes
and names that leave `dir` after normalisation (`../x.json`) are `ArgumentError`s, so a
circuit cannot make the builder read arbitrary files. Symbolic links are not resolved.
`what` names the object in error messages.
"""
function _component_file(dir::AbstractString, file::AbstractString, what::AbstractString)
    (isempty(file) || occursin('\0', file)) &&
        throw(ArgumentError("$what: invalid file name $(repr(file))"))
    isabspath(file) &&
        throw(ArgumentError("$what: file name $(repr(file)) must be relative to the component directory $dir"))

    # Compare normalised paths, with a trailing separator on the directory so that a
    # sibling such as `<dir>_other/x.json` is not taken for a file inside `<dir>`.
    root = normpath(abspath(dir))
    root_prefix = endswith(root, Base.Filesystem.path_separator) ? root :
                  root * Base.Filesystem.path_separator
    # `.`, `./` and `x/..` normalise to the directory itself (`normpath("/d/.") == "/d"`,
    # without the trailing separator): neither it nor anything outside `root_prefix` is a
    # file inside the directory.
    path = normpath(joinpath(root, file))
    (startswith(path, root_prefix) && path != root_prefix) ||
        throw(ArgumentError("$what: file name $(repr(file)) leaves the component directory $dir"))
    return path
end
