# 0.9.0

  - Drop the MCMCChains extension and with it the MCMCChains dependency: use `chain_type=AbstractMCMC.SamplingOutput` instead of `chain_type=MCMCChains.Chains`; requires Julia 1.10 and AbstractMCMC 5.17. For one chain, `Chains(stack(d -> d.params, vec(output.samples); dims=1), first(output.samples).param_names)` gives a `Chains` of the parameters; MCMCChains 8.1 also wraps the output as `SamplingOutputChains(output)` (AbstractMCMC ≥ 5.18), with summaries and plots planned ([#133](https://github.com/TuringLang/AdvancedMH.jl/pull/133)).
