"""
    SNNSonata

Read and write spiking network circuits in the SONATA format (Allen Institute / Blue Brain
Project) and turn them into, or make them from, SNNModels networks.

Inputs: SONATA files given by path (circuit and simulation configs in JSON, node and edge
populations in HDF5, space-separated node/edge type tables, spike files in HDF5).

Outputs: Julia values (`SonataCircuit`, `PopulationSpikes`, ...) and, from the writers, files
written only at the paths the caller gives.

Units are those of SNNModels, which equal the SONATA point-neuron units: ms, mV, pA, pF, nS.
No unit conversion is applied anywhere.
"""
module SNNSonata

using HDF5
using JSON
using SNNModels
using SparseArrays
using Distributions: Dirac

end
