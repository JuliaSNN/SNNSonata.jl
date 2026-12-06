# SNNSonata.jl

[![CI](https://github.com/JuliaSNN/SNNSonata.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaSNN/SNNSonata.jl/actions/workflows/CI.yml)
[![Docs stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliasnn.github.io/SNNSonata.jl/stable/)
[![Docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliasnn.github.io/SNNSonata.jl/dev/)
[![codecov](https://codecov.io/gh/JuliaSNN/SNNSonata.jl/graph/badge.svg)](https://codecov.io/gh/JuliaSNN/SNNSonata.jl)

SNNSonata reads and writes spiking network circuits in the
[SONATA format](https://github.com/AllenInstitute/sonata) (HDF5 nodes and edges, type
tables, JSON configs, HDF5 spike files) and converts them to and from
[SNNModels](https://github.com/JuliaSNN/SNNModels.jl) networks. It lets point-neuron
networks move between JuliaSNN and SONATA tools such as BMTK, NEST and NEURON.

- `read_circuit`, `build_network`: a SONATA circuit becomes an SNNModels model (`IF`
  populations for point neurons, `Identity` relays for virtual nodes, `SpikingSynapse`s with
  per-synapse delays, spike-time inputs).
- `export_network`: an SNNModels model of `IF` and `Identity` populations, static synapses
  and spike-time inputs becomes a SONATA directory that re-imports exactly.
- `read_spikes`, `write_spikes`: SONATA spike files.
- `validate_sonata`: structural checks of a circuit, simulation config or spike file.

## Installation

```julia
using Pkg; Pkg.add("SNNSonata")
```

The examples also use SNNModels, installed the same way.

## Example

```julia
using SNNSonata, SNNModels

# A small network: 50 IF neurons driven by 20 relays that replay given spike times.
E = IF(N = 50, name = "E")
V = Identity(N = 20, name = "V")
input = SpikeTimeStimulusIdentity(V, :g; param = SpikeTimeParameter(Float32[5, 10, 15], [1, 2, 3]))
VE = SpikingSynapse(V, E, :ge; conn = (p = 0.5, μ = 5.0))
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 1.0))
model = compose(; E, V, VE, EE, input, silent = true)

# Write it as SONATA files, check them, and read them back as a new model.
cfg = export_network(model, mktempdir(); duration = 100.0, dt = 0.1)
@assert isempty(validate_sonata(cfg))
net = build_network(cfg)
println(net)
@assert net.model.syn.VE.W == model.syn.VE.W
```

## Not supported

- Tier 2 SONATA features: current-clamp and Poisson inputs, membrane and other reports,
  per-node initial state, multapses (several edges between one pair in one connection) for
  `IF` populations (the GLIF import keeps them as separate synapses of a multi-receptor object).
- Initial membrane potentials (and other per-neuron state) are not exported: a
  spike-identical re-simulation needs the same initial `v`.
- Biophysical (multi-compartment) nodes; the dendritic models of SNNModels (Tripod,
  Multipod) and any population other than `IF` and `Identity` cannot be exported.
- Plasticity: only static synapses are read and written.
- No numerical equivalence with NEST or BMTK: NEST point-neuron models are mapped to
  SNNModels `IF` by templates that approximate them (see the documentation).

## Examples

- [`examples/balanced_roundtrip.jl`](examples/balanced_roundtrip.jl): an E/I network with a
  relayed spike input is exported, validated, re-imported and simulated; both models give the
  same spikes, which are written to a SONATA spike file.
- [`examples/run_import.jl`](examples/run_import.jl) and [`compare_rates.jl`](examples/compare_rates.jl): import a BMTK
  network of NEST `glif_psc_double_alpha` neurons with the import descriptor `<circuit>.snn.yaml` (one GLIF population per
  cell class), time it, write per-neuron rates, and compare them with NEST; `--smoke` runs the first on a synthetic network.
  [`examples/glif_memory_and_delays.jl`](examples/glif_memory_and_delays.jl) measures the import memory and the cost of mixed
  delays. [`examples/small_nll/`](examples/small_nll/) holds the descriptor, Slurm file and measured results of a real network;
  see [`examples/README.md`](examples/README.md).
- [`bench/read_bench.jl`](bench/read_bench.jl): time of `read_circuit` and `build_network` on
  a circuit with 1e3 nodes and 1e5 edges.

See the [documentation](https://juliasnn.github.io/SNNSonata.jl/dev/) for the tutorial, the
format conventions and the API.

## Development with AI assistance

This package was developed with substantial assistance of a large language model (Claude
Code). The design, code, tests and documentation were reviewed by its human maintainer, who
is responsible for the package.

## License

MIT, see [LICENSE](LICENSE).
