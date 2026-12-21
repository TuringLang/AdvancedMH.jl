# 0.9.1

  - With MCMCChains 8.2 loaded, `sample(...; chain_type=Chains2)` returns a chain that `summarystats` and `plot` accept directly; `Ensemble` gives one chain per walker, so resume it after `sample(...; save_state=true)` with `initial_state=first(output.sampler_states)` for one ensemble, or `output.sampler_states[1:n_walkers:end]` for several. Code reading draws directly uses `draw.params.values` (one element for a scalar parameter; a `NamedTuple` proposal flattened in key order, array entry `k` named `k[i]`) and `draw.params.names` in place of `draw.params` and `draw.param_names`; nested or non-real `NamedTuple` entries, and `NamedTuple` layouts that change between draws, now throw an `ArgumentError` ([#138](https://github.com/TuringLang/AdvancedMH.jl/pull/138)).

# 0.9.0

  - Drop the MCMCChains extension and with it the MCMCChains dependency; requires Julia 1.10 and AbstractMCMC 5.17. Replace `chain_type=MCMCChains.Chains` with `chain_type=Chains2` (MCMCChains 8.2, from AdvancedMH 0.9.1), or with `chain_type=AbstractMCMC.SamplingOutput` to sample without MCMCChains ([#133](https://github.com/TuringLang/AdvancedMH.jl/pull/133)).
