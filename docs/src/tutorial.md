# Tutorial

## From SNNModels to SONATA and back

A network of 40 excitatory and 10 inhibitory `IF` neurons, driven by 20 relays that replay
given spike times. Every component is one SNNModels object; the keys given to `compose`
become the SONATA population names.

```@example roundtrip
using SNNSonata, SNNModels
using Distributions: Uniform
using Random
Random.seed!(1)

E = IF(N = 40, name = "E")
I = IF(N = 10, name = "I")
V = Identity(N = 20, name = "V")
times = sort!(rand(Float32, 200) .* 200)
input = SpikeTimeStimulusIdentity(V, :g; param = SpikeTimeParameter(times, rand(1:20, 200)))

delays = Uniform(1.0, 3.0)
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays)
EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = delays)
IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 10.0), delay_dist = delays)
VE = SpikingSynapse(V, E, :ge; conn = (p = 0.3, μ = 8.0), delay_dist = delays)
model = compose(; E, I, V, EE, EI, IE, VE, input, silent = true)
nothing # hide
```

[`export_network`](@ref) writes the circuit and a simulation config into a directory and
returns the path of the simulation config. `duration` and `dt` (ms) become `run.tstop` and
`run.dt`.

```@example roundtrip
dir = mktempdir()
cfg = export_network(model, dir; duration = 200.0, dt = 0.1)
for (root, _, files) in walkdir(dir), file in files
    println(relpath(joinpath(root, file), dir))
end
```

[`validate_sonata`](@ref) checks the structure of every file the config references; an empty
list means no problem was found.

```@example roundtrip
validate_sonata(cfg)
```

[`build_network`](@ref) reads the directory back. The result holds the SNNModels model and,
for each population, the SONATA node id of each neuron.

```@example roundtrip
net = build_network(cfg)
model2 = net.model
model2.syn.EE.W == model.syn.EE.W && model2.syn.EE.param.delaytime == model.syn.EE.param.delaytime
```

Initial membrane potentials are random in SNNModels and are not part of the SONATA files:
copy them to compare the two simulations spike by spike.

```@example roundtrip
for key in (:E, :I)
    model2.pop[key].v .= model.pop[key].v
end
monitor!(model.pop, [:fire])
monitor!(model2.pop, [:fire])
sim!(model, 200.0; dt = 0.1f0)
sim!(model2, 200.0; dt = 0.1f0)
SNNModels.spiketimes(model.pop.E) == SNNModels.spiketimes(model2.pop.E)
```

[`write_spikes`](@ref) writes the recorded spikes with SONATA node ids (`net.node_map`), and
[`read_spikes`](@ref) reads them back.

```@example roundtrip
path = write_spikes(joinpath(dir, "spikes.h5"), net)
read_spikes(path)
```

## Importing a circuit written for NEST

A SONATA circuit made for NEST names its neuron models in the node types table
(`model_template = nest:iaf_psc_exp`) and stores their parameters in JSON files. The block
below writes such a circuit by hand: one population `cortex` of 5 neurons, one population
`input` of 2 virtual nodes, one edge population without delays, and a spike input.

```@example nest
using SNNSonata, HDF5, JSON

dir = mktempdir()
mkpath.(joinpath.(dir, ["network", "components/cells", "inputs"]))

# Every SONATA HDF5 file carries the format magic number and version at its root.
function root_attributes!(file)
    attributes(file)["magic"] = UInt32(0x0A7A)
    attributes(file)["version"] = UInt32[0, 1]
end

h5open(joinpath(dir, "network", "nodes.h5"), "w") do file
    root_attributes!(file)
    for (pop, n, type_id) in (("cortex", 5, 100), ("input", 2, 200))
        file["nodes/$pop/node_id"] = collect(UInt64, 0:n-1)
        file["nodes/$pop/node_type_id"] = fill(UInt64(type_id), n)
        file["nodes/$pop/node_group_id"] = zeros(UInt32, n)
        file["nodes/$pop/node_group_index"] = collect(UInt64, 0:n-1)
        create_group(file, "nodes/$pop/0")
    end
end
write(joinpath(dir, "network", "node_types.csv"), """
node_type_id population model_type model_template dynamics_params
100 cortex point_neuron nest:iaf_psc_exp exc.json
200 input virtual NULL NULL
""")
write(joinpath(dir, "components", "cells", "exc.json"),
      JSON.json(Dict("C_m" => 250.0, "tau_m" => 20.0, "E_L" => -70.0, "V_th" => -55.0,
                     "V_reset" => -70.0, "t_ref" => 2.0, "tau_syn_ex" => 2.0)))

h5open(joinpath(dir, "network", "edges.h5"), "w") do file
    root_attributes!(file)
    group = create_group(file, "edges/input_to_cortex")
    group["source_node_id"] = UInt64[0, 0, 1, 1]
    group["target_node_id"] = UInt64[0, 1, 2, 3]
    attributes(group["source_node_id"])["node_population"] = "input"
    attributes(group["target_node_id"])["node_population"] = "cortex"
    group["edge_type_id"] = fill(UInt32(1), 4)
    group["edge_group_id"] = zeros(UInt16, 4)
    group["edge_group_index"] = collect(UInt32, 0:3)
    group["0/syn_weight"] = fill(800.0, 4)            # pA, NEST current-based weight
end
write(joinpath(dir, "network", "edge_types.csv"), """
edge_type_id population model_template
1 input_to_cortex static_synapse
""")

write_spikes(joinpath(dir, "inputs", "input.h5"),
             Dict("input" => PopulationSpikes([0, 1, 0], [10.0, 20.0, 30.0])))

write(joinpath(dir, "circuit_config.json"), JSON.json(Dict(
    "components" => Dict("point_neuron_models_dir" => "./components/cells"),
    "networks" => Dict(
        "nodes" => [Dict("nodes_file" => "./network/nodes.h5",
                         "node_types_file" => "./network/node_types.csv")],
        "edges" => [Dict("edges_file" => "./network/edges.h5",
                         "edge_types_file" => "./network/edge_types.csv")]),
    "target_simulator" => "NEST")))
write(joinpath(dir, "node_sets.json"), JSON.json(Dict("input" => Dict("population" => "input"))))
write(joinpath(dir, "simulation_config.json"), JSON.json(Dict(
    "network" => "./circuit_config.json",
    "run" => Dict("tstop" => 50.0, "dt" => 0.1),
    "node_sets_file" => "./node_sets.json",
    "inputs" => Dict("stimulus" => Dict("input_type" => "spikes", "module" => "sonata",
                                        "input_file" => "./inputs/input.h5",
                                        "node_set" => "input")))))
validate_sonata(joinpath(dir, "simulation_config.json"))
```

[`build_network`](@ref) maps `nest:iaf_psc_exp` onto an SNNModels `IF` population with a
current synapse through the template of [`default_templates`](@ref). It logs which template
it used, and warns that the edges have no delay (`default_delay = 1.0` ms is used).

```@example nest
net = build_network(joinpath(dir, "simulation_config.json"))
pop = net.model.pop.cortex
(pop.param.C, pop.param.τm, pop.param.Vt, typeof(pop.synapse))
```

Templates are plain data: to import another NEST model, add a [`PointNeuronTemplate`](@ref)
to the table and pass it with the `templates` keyword.

```@example nest
using SNNModels
templates = default_templates()
templates["nest:my_iaf"] = PointNeuronTemplate(; synapse = CurrentSynapse,
                                                 params = Dict("tau_m" => (:neuron, :τm)))
sort!(collect(keys(templates)))
```
