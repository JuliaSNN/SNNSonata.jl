# SNNSonata.jl

SNNSonata reads and writes spiking network circuits in the
[SONATA format](https://github.com/AllenInstitute/sonata) and converts them to and from
[SNNModels](https://github.com/JuliaSNN/SNNModels.jl) networks. SONATA is the circuit format
of the Allen Institute and the Blue Brain Project: node and edge populations in HDF5, node
and edge type tables in space-separated text, circuit and simulation configs in JSON, spike
files in HDF5. It is read and written by BMTK, NEST (through BMTK or NESTML tools), NEURON
and libsonata.

The package covers point-neuron networks:

- [`read_circuit`](@ref) reads a circuit config, a simulation config or a BMTK top-level
  `config.json`, with every node and edge population, the type tables and the node sets.
- [`build_network`](@ref) turns the circuit into an SNNModels model: point neurons become
  `IF` populations (one per node type), virtual nodes become `Identity` relays replaying their
  spike inputs, edges become static `SpikingSynapse`s with per-synapse delays.
- [`export_network`](@ref) writes an SNNModels model of `IF` and `Identity` populations,
  static synapses and spike-time inputs as a SONATA directory; [`build_network`](@ref) of that
  directory gives back the same model (same keys, parameters, connectivity, weights, delays).
- [`read_spikes`](@ref) and [`write_spikes`](@ref) read and write SONATA spike files.
- [`validate_sonata`](@ref) checks the structure of the files.

## Installation

```julia
using Pkg; Pkg.add("SNNSonata")
```

The examples also use SNNModels, installed the same way.

## Quick start

```@example quickstart
using SNNSonata, SNNModels

E = IF(N = 20, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0))
cfg = export_network(compose(; E, EE, silent = true), mktempdir(); duration = 100.0, dt = 0.1)
readdir(dirname(cfg))
```

```@example quickstart
net = build_network(cfg)
```

The [Tutorial](@ref) goes through export, validation, re-import, simulation and spike files,
and the import of a circuit written for NEST. [Format conventions](@ref) lists units, ids,
delays and what each SONATA object becomes.

## Limits

- Only point neurons: SONATA `point_neuron` (and the BMTK alias `point_process`) and
  `virtual` nodes. Biophysical nodes are not supported; neither are the dendritic models of
  SNNModels (Tripod, Multipod) nor any population other than `IF` and `Identity` on export.
- Only static synapses; plasticity is neither read nor written.
- Only spike-time inputs. Current-clamp and Poisson inputs, membrane reports and per-node
  initial state are left for a later version (Tier 2).
- NEST and NEURON point-neuron models are mapped onto SNNModels `IF` by templates that
  approximate them. No numerical equivalence with NEST or BMTK is claimed or tested.
