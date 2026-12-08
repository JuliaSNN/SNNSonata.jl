"""
    SNNSonata

Read and write spiking network circuits in the SONATA format (Allen Institute / Blue Brain
Project) and turn them into, or make them from, SNNModels networks.

Inputs: SONATA files given by path (circuit and simulation configs in JSON, node and edge
populations in HDF5, space-separated node/edge type tables, spike files in HDF5).

Outputs: Julia values (`SonataCircuit`, `SonataNetwork`, `PopulationSpikes`, ...) and, from
the writers (`export_network`, `write_spikes`), files written only at the paths the caller
gives.

Units are those of SNNModels, which equal the SONATA point-neuron units: ms, mV, pA, pF, nS.
No unit conversion is applied anywhere.
"""
module SNNSonata

using HDF5
using JSON
using SNNModels
using SparseArrays
using YAML
using Base.ScopedValues: ScopedValue, @with
using Distributions: Dirac

# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------

export read_circuit, SonataCircuit, NodePopulation, EdgePopulation
export read_descriptor, find_descriptor, SnnDescriptor, AnalysisDescriptor
export build_network, import_bmtk_config, SonataNetwork, PointNeuronTemplate, default_templates
export export_network
export read_spikes, write_spikes, PopulationSpikes
export validate_sonata

# ---------------------------------------------------------------------------------------
# Includes, in dependency order (types before the files that use them in fields)
# ---------------------------------------------------------------------------------------

# Low-level HDF5 helpers shared by readers and writers
include("hdf5/attributes.jl")

# Path strings and type tables (no HDF5)
include("config/paths.jl")
include("config/types_table.jl")

# Node and edge populations
include("nodes/node_population.jl")
include("edges/edge_population.jl")

# Spike files
include("spikes/spike_file.jl")

# Configs and node sets
include("config/circuit_config.jl")
include("config/node_sets.jl")

# Templates: SONATA model_template -> SNNModels IF, or GLIF for glif_psc_double_alpha
include("templates/point_neuron.jl")
include("templates/glif_double_alpha.jl")
include("templates/snn_serialization.jl")

# Builder: SONATA circuit -> SNNModels model
include("build/descriptor.jl")
include("build/populations.jl")
include("build/synapses.jl")
include("build/glif_synapses.jl")
include("build/inputs.jl")
include("build/build_network.jl")
include("build/bmtk_import.jl")

# Exporter: SNNModels model -> SONATA files
include("export/model_inspection.jl")
include("export/write_nodes.jl")
include("export/write_edges.jl")
include("export/write_configs.jl")
include("export/export_network.jl")

# Structural validator
include("validate/validate_sonata.jl")

end
