# Examples

Generic scripts (they take a descriptor or a config as argument):

- `run_import.jl`: import a BMTK/SONATA point-neuron network (GLIF double-alpha) with SNNSonata, run it, time every stage and
  write per-neuron rates and spikes. `--smoke` runs the synthetic fixture of the test suite.
- `compare_rates.jl`: compare those rates with the NEST spikes of the same simulation (Spearman of the per-neuron rates).
- `glif_memory_and_delays.jl`: memory of the import and cost of mixed delays on the synthetic fixture.
- `balanced_roundtrip.jl`: export a balanced network to SONATA, read it back and compare.

Folders:

- `small_nll/`: the Allen V1 network `small_nll` (descriptor, Slurm job of the ICM cluster, measured results).
- `bmtk_import/`: import of a 120-cell BMTK point-neuron network and comparison with NEST.

Run with `julia --project=examples examples/<script>.jl` (see the header of each script).
