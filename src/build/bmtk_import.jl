# Entry point for BMTK PointNet run configs: `import_bmtk_config`.
#
# Inputs:  a BMTK run config (`config_<k>.json`: manifest, components, networks, inputs and
#          run in one file, no circuit_config.json) and the values of the manifest variables
#          it leaves undefined (BMTK run scripts substitute them before running).
# Outputs: a `SonataNetwork` (see `build_network`).
#
# This is `read_circuit` followed by `build_network` with the run `dt` chosen by the caller
# instead of the `dt` written in the config (the config's dt is the NEST resolution; the
# SNNModels step is a free parameter of the comparison).

"""
    import_bmtk_config(config_path; dt = 0.1, variables = Dict(), kwargs...) -> SonataNetwork

Read the BMTK run config `config_path` and build the SNNModels network it describes.

- `dt` (ms): step of the SNNModels run. Synaptic delays are rounded to the nearest multiple of
  `dt` (at least one step), as NEST rounds them to its resolution; run the model with the same
  `dt` (`sim!(net.model, tstop; dt = Float32(net.dt))`). Use the resolution of the NEST run you compare with.
- `variables`: manifest variables the config leaves undefined, for example
  `Dict("LGNINPUT_DIR" => ".../lgn_inputs", "BKGINPUT_DIR" => ".../bkg_inputs")`.
- `kwargs`: as `build_network` (`v_init`, `spikes`, `default_delay`, `templates`, `name`, `merge_classes`,
  `class_column`, `weight_functions`, `descriptor`). GLIF node types are grouped into one population per class; see `build_network`.

Spike inputs come from the `inputs` of the config (`input_type = "spikes"`), one stimulus
per virtual population, read from the SONATA spike files they name.

# Example
```julia
net = import_bmtk_config("configs/8dir_10trials_bio_trained/config_0.json"; dt = 0.25,
                         variables = Dict("LGNINPUT_DIR" => lgn_dir, "BKGINPUT_DIR" => bkg_dir))
monitor!(net.model.pop, [:fire])
sim!(net.model, 3000.0; dt = Float32(net.dt))
```
"""
function import_bmtk_config(config_path::AbstractString; dt::Real = 0.1,
                            variables::AbstractDict = Dict{String,String}(), kwargs...)
    circuit = read_circuit(config_path; variables)
    return build_network(circuit; dt, kwargs...)
end
