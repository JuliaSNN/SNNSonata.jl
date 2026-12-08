# SNNModels model -> SONATA circuit and simulation directory: `export_network`.
#
# Inputs:  a `compose` NamedTuple, a directory and run options.
# Outputs: the files of the layout in docs/src/format.md under the directory; returns the path of the
#          written `simulation_config.json`.
#
# Order: check the options and the model, then the directory policy, then write. Every
# check happens before the first write, so a refused export leaves the directory unchanged.
# Nothing is ever deleted.

# ---------------------------------------------------------------------------------------
# Directory policy
# ---------------------------------------------------------------------------------------

# Files written for `plan`, relative to the export directory (fixed names plus checked
# population keys: no `..`, separator or absolute component can appear).
function _export_files(plan)
    files = ["circuit_config.json", "simulation_config.json", "node_sets.json",
             joinpath("network", "nodes.h5"), joinpath("network", "node_types.csv")]
    if !isempty(plan.synapses)
        push!(files, joinpath("network", "edges.h5"), joinpath("network", "edge_types.csv"))
    end
    for (key, pop) in plan.populations
        pop isa IF && push!(files, joinpath("components", "point_neuron_models", "$key.json"))
    end
    for (_, (_, target)) in plan.inputs
        push!(files, joinpath("inputs", _input_file_name(target)))
    end
    return files
end

# Subdirectories of the export tree, created by `_make_export_directories`.
const _EXPORT_SUBDIRECTORIES = ("network", "components",
                                joinpath("components", "point_neuron_models"),
                                joinpath("components", "synaptic_models"), "inputs")

# A path counts as existing even when it is a dangling symbolic link (`ispath` follows the
# link and says false, but writing through it would create the link target).
_exists(path::AbstractString) = ispath(path) || islink(path)

# Refuse a non-directory at `dir` or at any subdirectory of the tree, and existing output
# files unless `overwrite`. Runs before `mkpath`, so a refusal changes nothing.
function _check_export_directory(dir::AbstractString, files, overwrite::Bool)
    for path in (dir, (joinpath(dir, sub) for sub in _EXPORT_SUBDIRECTORIES)...)
        _exists(path) && !isdir(path) &&
            throw(ArgumentError("export path $path exists and is not a directory"))
    end
    overwrite && return nothing
    existing = filter(f -> _exists(joinpath(dir, f)), files)
    isempty(existing) || throw(ArgumentError(
        "$dir already contains $(join(existing, ", ")): pass overwrite = true to replace " *
        "the exported files"))
    return nothing
end

# The directory tree of docs/src/format.md; `synaptic_models` stays empty (spec component, no files in
# Tier 1).
function _make_export_directories(dir::AbstractString)
    for sub in _EXPORT_SUBDIRECTORIES
        mkpath(joinpath(dir, sub))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------

function _positive_ms(value::Real, name::AbstractString)
    x = Float64(value)
    (isfinite(x) && x > 0) ||
        throw(ArgumentError("$name must be a positive finite number of ms, got $value"))
    return x
end

# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------

"""
    export_network(model, dir; duration = 1000.0, dt = 0.125, overwrite = false,
                   target_simulator = "SNNModels") -> String

Write an SNNModels model as a SONATA circuit and simulation directory and return the path
of its `simulation_config.json`; `build_network` of that path rebuilds the same model
(same keys, parameters, connectivity, weights and delays).

`model` is a `compose` NamedTuple whose populations are `IF` or `Identity`, synapses are
static `SpikingSynapse`s and stimuli are `SpikeTimeStimulusIdentity` inputs of `Identity`
populations (at most one each); anything else is an `ArgumentError`. Initial membrane
potentials are not written. `duration` and `dt` (ms) go to `run.tstop` and `run.dt`.
`dir` is created if needed; existing output files are replaced only with
`overwrite = true`, other files in `dir` are left alone. Files of an earlier export that
this one does not write are also left in place, unreferenced (for example the old edge
files when the new model has no synapses).

# Example
```jldoctest
using SNNModels
E = IF(N = 10, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 1.0, μ = 1.0))
model = compose(; E, EE, silent = true)
cfg = export_network(model, mktempdir(); duration = 100.0, dt = 0.1)
build_network(cfg).model.syn.EE.W == model.syn.EE.W

# output

true
```
"""
function export_network(model, dir::AbstractString; duration::Real = 1000.0, dt::Real = 0.125,
                        overwrite::Bool = false, target_simulator::AbstractString = "SNNModels")
    tstop = _positive_ms(duration, "duration")
    step = _positive_ms(dt, "dt")
    plan = _inspect_model(model)
    _check_export_directory(dir, _export_files(plan), overwrite)

    _make_export_directories(dir)
    _write_nodes(plan, dir)
    isempty(plan.synapses) || _write_edges(plan, dir)
    _write_configs(plan, dir, tstop, step, String(target_simulator), overwrite)
    return joinpath(dir, "simulation_config.json")
end
