module AdvancedMH

# Import the relevant libraries.
using AbstractMCMC
using Distributions
using LinearAlgebra: LinearAlgebra, I
using FillArrays: Zeros
using DocStringExtensions: FIELDS

using LogDensityProblems: LogDensityProblems

import Random

# Exports
export
    MetropolisHastings,
    DensityModel,
    RWMH,
    StaticMH,
    StaticProposal,
    SymmetricStaticProposal,
    RandomWalkProposal,
    SymmetricRandomWalkProposal,
    Ensemble,
    StretchProposal,
    MALA,
    RobustAdaptiveMetropolis

# Reexports
export sample, MCMCThreads, MCMCDistributed, MCMCSerial

# Abstract type for MH-style samplers. Needs better name?
abstract type MHSampler <: AbstractMCMC.AbstractSampler end

# Abstract type for MH-style transitions.
abstract type AbstractTransition end

# Define a model type. Stores the log density function and the data to
# evaluate the log density on.
"""
    DensityModel{F} <: AbstractModel

`DensityModel` wraps around a self-contained log-liklihood function `logdensity`.

Example:

```julia
l(x) = logpdf(Normal(), x)
DensityModel(l)
```
"""
struct DensityModel{F} <: AbstractMCMC.AbstractModel
    logdensity :: F
end

const DensityModelOrLogDensityModel = Union{<:DensityModel,<:AbstractMCMC.LogDensityModel}

# Create a very basic Transition type, stores the
# parameter draws, the log probability of the draw,
# and the draw information until this point
struct Transition{T,L<:Real} <: AbstractTransition
    params :: T
    lp :: L
    accepted :: Bool
end

# Store the new draw, its log density, and draw information
Transition(model::DensityModelOrLogDensityModel, params, accepted) = Transition(params, logdensity(model, params), accepted)
function Transition(model::AbstractMCMC.LogDensityModel, params, accepted)
    return Transition(params, LogDensityProblems.logdensity(model.logdensity, params), accepted)
end

# Calculate the density of the model given some parameterization.
logdensity(model::DensityModel, params) = model.logdensity(params)
logdensity(::DensityModel, t::Transition) = t.lp
logdensity(model::AbstractMCMC.LogDensityModel, params) = LogDensityProblems.logdensity(model.logdensity, params)
logdensity(::AbstractMCMC.LogDensityModel, t::Transition) = t.lp

# A basic chains constructor that works with the Transition struct we defined.
function AbstractMCMC.bundle_samples(
    ts::Vector{<:AbstractTransition},
    model::DensityModelOrLogDensityModel,
    sampler::MHSampler,
    state,
    chain_type::Type{Vector{NamedTuple}};
    param_names=missing,
    kwargs...
)
    # Check if we received any parameter names.
    if ismissing(param_names)
        param_names = ["param_$i" for i in 1:length(keys(ts[1].params))]
    else
        # Deepcopy to be thread safe.
        param_names = deepcopy(param_names)
    end

    push!(param_names, "lp")

    # Turn all the transitions into a vector-of-NamedTuple.
    ks = tuple(Symbol.(param_names)...)
    nts = [NamedTuple{ks}(tuple(t.params..., t.lp)) for t in ts]

    return nts
end

function AbstractMCMC.bundle_samples(
    ts::Vector{<:Transition{<:NamedTuple}},
    model::DensityModelOrLogDensityModel,
    sampler::MHSampler,
    state,
    chain_type::Type{Vector{NamedTuple}};
    param_names=missing,
    kwargs...
)
    # If the element type of ts is NamedTuples, just use the names in the
    # struct.

    # Extract NamedTuples
    nts = map(x -> merge(x.params, (lp=x.lp,)), ts)

    # Return em'
    return nts
end

function sampling_param_names(params, param_names)
    ismissing(param_names) && return [Symbol(:param_, i) for i = 1:length(params)]
    return vec(Symbol[Symbol(n) for n in param_names])
end

function sampling_param_names(params::NamedTuple, param_names)
    if !ismissing(param_names) && Tuple(Symbol(n) for n in param_names) != keys(params)
        throw(ArgumentError("param_names must match the proposal's keys $(keys(params)), got $(Tuple(param_names))"))
    end
    return mapreduce(vcat, keys(params), values(params)) do k, v
        v isa Union{Real,AbstractArray{<:Real}} || throw(ArgumentError("parameter $k must be a real or real array, got $(typeof(v))"))
        v isa AbstractArray ? [Symbol(k, "[", i, "]") for i = 1:length(v)] : [k]
    end
end

flat_values(params::Real) = [params]
flat_values(params::AbstractArray{<:Real}) = vec(params)
flat_values(params::NamedTuple) = mapreduce(flat_values, vcat, values(params))

# Not 1: a scalar is named `k`, a one-element array `k[1]`.
entry_length(::Real) = -1
entry_length(v::AbstractArray{<:Real}) = length(v)
entry_length(v) = throw(ArgumentError("parameters must be reals or real arrays, got $(typeof(v))"))

entry_lengths(params::NamedTuple) = map(entry_length, params)
entry_lengths(params) = nothing

function sampling_draw(t::AbstractTransition, names, first_params)
    entry_lengths(t.params) == entry_lengths(first_params) || throw(ArgumentError("parameter layout differs from the first draw's"))
    values = flat_values(t.params)
    length(names) == length(values) ||
        throw(ArgumentError("expected $(length(values)) parameter names, got $(length(names))"))
    stats = (lp=t.lp, AbstractMCMC.getstats(t)...)
    return AbstractMCMC.ParamsWithStats((values=values, names=names), stats)
end

function AbstractMCMC.bundle_samples(
    ts::Vector{<:AbstractTransition},
    model::DensityModelOrLogDensityModel,
    sampler::MHSampler,
    state,
    chain_type::Type{<:AbstractMCMC.SamplingOutput};
    param_names=missing,
    kwargs...
)
    names = sampling_param_names(first(ts).params, param_names)
    draws = map(t -> sampling_draw(t, names, first(ts).params), ts)
    return AbstractMCMC.bundle_samples(draws, model, sampler, state, chain_type; kwargs...)
end

function __init__()
    # Better error message if users forget to load ForwardDiff
    Base.Experimental.register_error_hint(MethodError) do io, exc, arg_types, kwargs
        if exc.f === logdensity_and_gradient && length(arg_types) == 2 && first(arg_types) <: DensityModel && isempty(kwargs)
            print(io, "\\nDid you forget to load ForwardDiff?")
        end
    end
end

# AbstractMCMC.jl interface
function AbstractMCMC.getparams(t::Transition)
    return t.params
end
function AbstractMCMC.getstats(t::Transition)
    return (accepted=t.accepted,)
end

# TODO (sunxd): remove `DensityModel` in favor of `AbstractMCMC.LogDensityModel`
function AbstractMCMC.setparams!!(model::DensityModelOrLogDensityModel, t::Transition, params)
    return Transition(
        params,
        logdensity(model, params),
        t.accepted
    )
end

# Include inference methods.
include("proposal.jl")
include("mh-core.jl")
include("emcee.jl")
include("MALA.jl")
include("RobustAdaptiveMetropolis.jl")

end # module AdvancedMH
