using Distributions, Plots, PyPlot, LaTeXStrings, IterTools, QuantEcon, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, CSVFiles
using Statistics, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, BenchmarkTools, MacroTools, Base.Threads
using Optim, GLM, FreqTables, ForwardDiff, PyCall, PlotlyJS, HTTP, CovarianceMatrices, StatsBase,Printf
using JuMP, Ipopt, NLopt, StatsBase, Econometrics, CategoricalArrays, PyCall,  RCall, PrettyTables,FixedEffectModels, XLSX, BlockArrays,BlockBandedMatrices, NLsolve, Dates, IJulia, Interact
using IJulia, Base.Threads, DelimitedFiles
using BlackBoxOptim


############################################
# Defining the model dictionary
############################################

include("tools_new.jl")

function olg_economy_1(;T = 6, r = 4, ch = 4, o = 1.0, δ = 0.46, α_k = 0.33, β = 0.85, r_bar = ((1.06)^(12) - 1),
    # A = 1.0,  
    ρ = 2.0, γ = 1.8, a̲ = 12.49087704, κ = 4.68242024, 
    σ_eps = sqrt(0.3), α = 0.85, S = 7, quintiles_income = [350.0, 480.0, 659.0, 917.0, 2149.0],
    q = repeat([0.2], 5), p_4 = 0.14, 
    P_markov = [0.337 0.242 0.178 0.134 0.109; 0.28 0.242 0.198 0.16 0.12; 0.184 0.217 0.221 0.208 0.17; 0.124 0.176 0.22 0.244 0.236; 0.075 0.123 0.183 0.254 0.365]',
    r_het = [0.88, 0.9, 1, 1.5, 2.3],
    ρ_r = 0.8, μ_r = 1.0, σ_r = 0.05, n_r = 5,
    ρ_r_p = 0.7, μ_r_p = 1.0, σ_r_p = 0.1, n_r_p = 5.0,
    τ_k = 0.25, τ_l = 0.224, τ_w = 0, τ_b = 0 ,R_markov = [0.0338 0.5013 0.26 0.1349 0.07; 0.2876 0.2676 0.2876 0.1129 0.0443; 0.1156 0.3163 0.136 0.3163 0.1158; 0.0446 0.1136 0.2894 0.2630 0.2894; 0.2448 0.2448 0.2448 0.2448 0.0208],
    gridsize_m = 21, gridsize_deterministic_m = 21, gridsize_z = 20 )
    """
    -depreciation rate of capital (per annum is assumed to be 0.05 ⟹ depreciation rate over 12 periods  =  1 - (1 - 0.05)^12)
    - Discount factor (over the period of 12 years coz 1 model year  = 12 years). Per annum discount factor is 0.9865. ∴ β = (0.9865)^12
    - r_bar = Initially assumed to be 2% per annum. Raised to power coz 1 period = 12 years
    - p_4 will be forced to be between 0 and 0.15
    """
    q_r = [0.10, 0.35, 0.4, p_4, 1 - p_4]
    # A   = ((1/(1 - α_k))^(1 - α_k))*(3^(-α_k)) # A is adjusted so that K/Y = 3 after normalizing w = 1
    # A  =  72.065935943245
    k_l_demand = ((1/(α_k)) * (r_bar + δ))^(1/(α_k - 1))
    w =   (1 - α_k) * (k_l_demand)^α_k
    # w = 1.0   # wage rate is normalized to 1 and parameter A is adjusted so that K/Y = 3
    σ_z = sqrt(σ_eps^2 / (1 - α^2)) # # unconditional std of prodcutivity
    ψ = vcat(ones(r), [0.83, 0.58] .* ones(T-r), zeros(ch))
    l = vcat([48.6, 74.3, 77.8, 63.6] ./ mean([48.6, 74.3, 77.8, 63.6]), zeros(T-r + 1))
    H = quintiles_income ./ sum(quintiles_income) ./ q
    pension = w * 0.7 * l[4] .* H
    M_max = H[end] * w * r * l[r] * quantile(LogNormal(0, σ_z), 0.99)
    𝒢_z = nonlinspace(-2.576*σ_z, 2.576*σ_z, gridsize_z, 1)
    𝒢_m_det = create_exponential_grid(10e-8, M_max, gridsize_deterministic_m - 1)
    𝒢_a_det = create_exponential_grid(10e-8, M_max, gridsize_deterministic_m - 1)
    mc_r = tauchen(n_r, ρ_r, σ_r, μ_r)
    r_het_1 = collect(mc_r.state_values)     # r_het of mc_r will be used everytime.
    # Turn -ve r_het values close to zero. Smallest -negative no. is assigned to 0.05, and next negative number is incremented by 0.05
    for i in 1:length(r_het)
        if r_het_1[i] < 0
            r_het_1[i] = 0.05 + 0.05*(i-1)
        end
    end

    r_het = r_het_1
    R_markov = mc_r.p
    q_r = find_steady_state(R_markov)

    # Capital-output ratio: Analytically this is equal to capital-output ratio = α_k/(r_bar + δ)
    #k_o = (k_l_demand)^(1 - α_k)
    k_o_r = 0.33/(0.06 + 0.05)  ## This is the annual capital-output ratio stripped of the effects of compounding resulting from interest rates and depreciation.


    return (;T, r, ch, o, δ, α_k, β, r_bar, k_o_r, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pension, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand)
end



#= 
Baseline parameter vector

θ = [1.891914626923065, 0.08621988582156637, 0.20826426776554458, 1.6037696326646302, 0.9037909344624055, 5.996558359022116, 38.357584534305936]

And at these parameters and N = 10^6 and b_iter = 20, the benchmark model generates the following moments:
BtoA = 0.24
KtoY = 3.0 (r = 0.06)
tax_revenue =  66886

(the market almost clears k_l_demand = 0.107, and k_l_supply = 0.09)
=#

# #########################################################################################
# Find the τ_w that results in a balanced budget in a general equilibrium Setting

global best_params = nothing
global lowest_loss = Inf

function objective_bb(θ::Vector{Float64})
    """
    Objective_bb::Objective_budget_balance
    # Arguments:
    - θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: τ_w::Float64: Tax rate on wealth. (or τ_b: bequest tax rate). Strictly between 0 and 1
    - θ[2]: r̄::Float64: Interest rate. In the maximization algorithm, I'll assume it is strictly b/w (0,1)
    - other values of parameters are fixed at the estimated values from the previous part
    """
    params = olg_economy_1(;τ_w = θ[1], r_bar = ((1 + θ[2])^(12)-1),
                         γ = 1.891914626923065,μ_r = 0.08621988582156637, ρ_r = 0.20826426776554458,
                            σ_r = 1.6037696326646302, β= (0.9037909344624055)^12,  κ = 5.996558359022116, a̲ = 38.357584534305936)
    k_l_demand = params[end]

    # Solve the model with the updated parameters
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params; tax_regime = 2);

    # Simulate the model with the updated parameters
    N = 10^5 # number of simulated agents
    b_iter = 10 # iterations over simulated generations in order for the wealth distribution to converge
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_annual, r_mean, pen_total_1, simTax_1, KtoY, KtoL = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4; tax_regime = 2)
    # k_l_supply = sum(simA_1)/sum(simY_1)

    moments = [k_l_demand,  simTax_1]
    targets = [KtoL,  66886]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments), length(moments)))
    #W[1, 1] = 1  # Weight on the capital-labor ratio
    # Objective function
    L = ((moments .- targets)./targets)' * W * ((moments .- targets)./targets)
    @info "Current objective: $L"
    @info "Current parameters: $(θ)"

    if isnan(L)
        return Inf
    end

    # Update best parameters and lowest loss if the current loss is lower
    if L < lowest_loss
        global best_params = θ
        global lowest_loss = L
        open("log_revenue_neutral_wealth_tax.txt", "a") do file
            write(file, "Best parameters: $best_params\n")
            write(file, "Lowest loss: $lowest_loss\n\n")
        end
    end

    return L
end

using PyCall
scipy_optimize = pyimport("scipy.optimize")
py_obj_fun = PyObject(function (θ) objective_bb(θ) end)
# Define bounds for the variables
bounds = [(0.0, 0.08), (0.0, 0.1)]

# Perform the optimization
solution = scipy_optimize["differential_evolution"](
    py_obj_fun,
    bounds,
    strategy="best1bin",
    maxiter=2000,
    tol=1e-3,
    mutation=(0.5, 1),
    recombination=0.7,
    disp=true,
    polish=true)

# Extract results
params = solution["x"]
x, y = params[1], params[2]