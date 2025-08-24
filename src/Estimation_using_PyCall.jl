using Distributions, Plots, PyPlot, LaTeXStrings, IterTools, QuantEcon, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, CSVFiles
using Statistics, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, BenchmarkTools, MacroTools, Base.Threads
using Optim, GLM, FreqTables, ForwardDiff, PyCall, PlotlyJS, HTTP, CovarianceMatrices, StatsBase,Printf
using JuMP, Ipopt, NLopt, StatsBase, Econometrics, CategoricalArrays, PyCall,  RCall, PrettyTables,FixedEffectModels, XLSX, BlockArrays,BlockBandedMatrices, NLsolve, Dates, IJulia, Interact
using IJulia, Base.Threads, DelimitedFiles
using BlackBoxOptim


include("tools_new.jl")

function olg_economy(;T = 6, r = 4, ch = 4, o = 1.0, δ = 0.46, α_k = 0.33, β = 0.85, r_bar = ((1.02)^(12-1) - 1),
    A = 1.0,  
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

    return (;T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pension, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand)
end


# #=
# Targets:
# - 8 wealth distribution moments
# - r_bar (market clearning condition)

# Parameters that need to be estimated:
# - γ: risk aversion paramter on bequest motives
# - r_het: vector of heterogeneity in returns to wealth (r_5, r_4, r_3, r_2, r_1)
# - κ: strength of bequest motives
# - a̲: threshold of bequest motives 
# - r̄: market rental rate
# =#


# # Objective function for the estimation of the model parameters

# function objective_estimation(θ)
#     """
#     Objective function for the estimation of the model parameters.
    
#     # Arguments:
#     - `θ::Vector{Float64}`: Vector of parameters to estimate.
#     - θ[1]: risk aversion paramter on bequest motives
#     - θ[2]: r_1
#     - θ[3]: r_2
#     - θ[4]: r_3
#     - θ[5]: r_4
#     - θ[6]: r_5
#     - θ[7]: r_bar # this is b/w 0 and 1
#     - θ[8]: κ
#     - θ[9]: a̲
#     - params: ModelParameters (defined outside the function)
#     - target[1:8]: wealth dist moments
#     """

#     params = olg_economy(;r_bar = ((1 + θ[7])^(12-1) - 1), γ = θ[1], r_het = θ[2:6],κ = θ[8], a̲ = θ[9])
#     k_l_demand = params[end]
    
#     # Solve the model with the updated parameters
#     Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_4(params);

#     #Step-2: Simulate the model
#     N = 100000    # number of simulated agents
#     b_iter = 10   # iterations over simulated generations in order for the wealth distribution to converge
#     #tol = 0.0002  # tolerance level for convergence of the wealth distribution
#     simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1 = sim_4(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4)
#     k_l_supply = sum(simA_1)/sum(simY_1)   


#     wealth_dist_model = sort(vcat(simM_1...), rev = false)
#     cum_wealth = cumsum(wealth_dist_model)
#     total_wealth = cum_wealth[end]
#     N_20 = Int(round(0.2*length(wealth_dist_model)))
#     N_40 = Int(round(0.4*length(wealth_dist_model)))
#     N_60 = Int(round(0.6*length(wealth_dist_model)))
#     N_80 = Int(round(0.8*length(wealth_dist_model)))
#     N_90 = Int(round(0.9*length(wealth_dist_model)))
#     N_95 = Int(round(0.95*length(wealth_dist_model)))
#     N_99 = Int(round(0.99*length(wealth_dist_model)))
    
#     moment_1 = sum(wealth_dist_model[1:N_20])/total_wealth
#     moment_2 = sum(wealth_dist_model[N_20+1:N_40])/total_wealth
#     moment_3 = sum(wealth_dist_model[N_40+1:N_60])/total_wealth
#     moment_4 = sum(wealth_dist_model[N_60+1:N_80])/total_wealth
#     moment_5 = sum(wealth_dist_model[N_80+1:N_90])/total_wealth
#     moment_6 = sum(wealth_dist_model[N_90+1:N_95])/total_wealth
#     moment_7 = sum(wealth_dist_model[N_95+1:N_99])/total_wealth
#     moment_8 = sum(wealth_dist_model[N_99+1:end])/total_wealth
#     moment_9 = k_l_demand

#     moments = [moment_1, moment_2, moment_3, moment_4, moment_5, moment_6, moment_7, moment_8, moment_9]
#     targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336, k_l_supply]
#     @info "Current moments: $moments"
#     @info "Current targets: $targets"
#     # Identity as weight matrix
#     W = Diagonal(ones(length(moments)))
#     # Objective function
#     L = ((moments .- targets)./(targets .+ 1))' * W * ((moments .- targets)./(targets .+ 1))
#     @info "Current objective: $L"
#     @info "Current parameters: $θ"
#     return L
# end

# using PyCall
# scipy_optimize = pyimport("scipy.optimize")
# py_obj_fun = PyObject(function (θ) objective_estimation(θ) end)

# #=Define bounds for the variables:
# - γ ∈ [1, 2]
# - r_1 ∈ [0.5, 1.0]
# - r_2 ∈ [0.8, 1.5]
# - r_3 ∈ [1.3, 2.0]
# - r_4 ∈ [1.8, 4.0]
# - r_5 ∈ [2.0, 10.0]
# - r_bar ∈ [0, 1]
# - κ ∈ [1, 5]
# - a̲ ∈ [5, 40]
# =#
# bounds = [(1.0, 2.0), (0.5, 1.0), (0.8, 1.5), (1.3, 2.0), (1.8, 4.0), (2.0, 10.0), (0.0, 0.1), (1.0, 5.0), (5.0, 40.0)]

# # Run the optimization
# # Perform the optimization
# solution = scipy_optimize["differential_evolution"](
#     py_obj_fun,
#     bounds,
#     strategy="best1bin",
#     maxiter=5000,
#     tol=1e-5,
#     mutation=(0.5, 1),
#     recombination=0.7,
#     disp=true,
#     polish=true)



#=
Targets:
- 8 wealth distribution moments
- r_bar (market clearning condition)

Parameters that need to be estimated:
- γ: risk aversion paramter on bequest motives
- \mu_r: mean of the AR(1) process for the returns to wealth
- \rho_r: persistence of the AR(1) process for the returns to wealth
- \sigma_r: standard deviation of the AR(1) process for the returns to wealth
- κ: strength of bequest motives
- a̲: threshold of bequest motives 
- β: discount factor
- p_4: percetange of people rceiving returns to wealth of r_4
- p_5: percetange of people rceiving returns to wealth of r_5
- r̄: market rental rate
=#


# Objective function for the estimation of the model parameters

function objective_estimation(θ)
    """
    Objective function for the estimation of the model parameters.
    
    # Arguments:
    - `θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: γ ≡ risk aversion paramter on bequest motives
    - θ[2]: μ_r
    - θ[3]: ρ_r
    - θ[4]: σ_r
    - θ[5]: β
    - θ[6]: p_4 ∈ [0, 0.15]
    - θ[7]: r_bar # this is b/w 0 and 1
    - θ[8]: κ
    - θ[9]: a̲
    - params: ModelParameters (defined outside the function)
    - target[1:8]: wealth dist moments
    """

    params = olg_economy(;r_bar = ((1 + θ[7])^(12-1) - 1), γ = θ[1],μ_r = θ[2], ρ_r = θ[3],
                         σ_r = θ[4], β = (θ[5])^12, p_4 = θ[6],  κ = θ[8], a̲ = θ[9])
    k_l_demand = params[end]
    
    # Solve the model with the updated parameters
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params);

    #Step-2: Simulate the model
    N = 100000    # number of simulated agents
    b_iter = 10   # iterations over simulated generations in order for the wealth distribution to converge
    #tol = 0.0002  # tolerance level for convergence of the wealth distribution
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1, KtoY, KtoL = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4)
    k_l_supply = sum(simA_1)/sum(simY_1)   


    wealth_dist_model = sort(vcat(simM_1...), rev = false)
    cum_wealth = cumsum(wealth_dist_model)
    total_wealth = cum_wealth[end]
    N_20 = Int(round(0.2*length(wealth_dist_model)))
    N_40 = Int(round(0.4*length(wealth_dist_model)))
    N_60 = Int(round(0.6*length(wealth_dist_model)))
    N_80 = Int(round(0.8*length(wealth_dist_model)))
    N_90 = Int(round(0.9*length(wealth_dist_model)))
    N_95 = Int(round(0.95*length(wealth_dist_model)))
    N_99 = Int(round(0.99*length(wealth_dist_model)))
    
    moment_1 = sum(wealth_dist_model[1:N_20])/total_wealth
    moment_2 = sum(wealth_dist_model[N_20+1:N_40])/total_wealth
    moment_3 = sum(wealth_dist_model[N_40+1:N_60])/total_wealth
    moment_4 = sum(wealth_dist_model[N_60+1:N_80])/total_wealth
    moment_5 = sum(wealth_dist_model[N_80+1:N_90])/total_wealth
    moment_6 = sum(wealth_dist_model[N_90+1:N_95])/total_wealth
    moment_7 = sum(wealth_dist_model[N_95+1:N_99])/total_wealth
    moment_8 = sum(wealth_dist_model[N_99+1:end])/total_wealth
    moment_9 = k_l_demand

    moments = [moment_1, moment_2, moment_3, moment_4, moment_5, moment_6, moment_7, moment_8, moment_9]
    targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336, k_l_supply]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments)))
    # Objective function
    L = ((moments .- targets)./(targets .+ 1))' * W * ((moments .- targets)./(targets .+ 1))
    @info "Current objective: $L"
    @info "Current parameters: $θ"
    return L
end

using PyCall
scipy_optimize = pyimport("scipy.optimize")
py_obj_fun = PyObject(function (θ) objective_estimation(θ) end)

#=Define bounds for the variables:
- γ ∈ [1, 2]
- μ_r ∈ [0.0, 1.0]
- ρ_r ∈ [0.2, 1.0]
- σ_r ∈ [0.01, 1.0]
- β ∈ [0.9, 1.0]
- r_bar ∈ [0, 1]
- κ ∈ [1, 5]
- a̲ ∈ [5, 40]
=#
bounds = [(1.0, 2.0), (0.0, 1.0), (0.2, 1.0), (0.01, 1.0), (0.9, 1.0),  (0.0, 0.1), (1.0, 5.0), (5.0, 40.0)]

# Run the optimization
# Perform the optimization
solution = scipy_optimize["differential_evolution"](
    py_obj_fun,
    bounds,
    strategy="best1bin",
    maxiter=5000,
    tol=1e-5,
    mutation=(0.5, 1),
    recombination=0.7,
    disp=true,
    polish=true)


#=
    Gini coefficient is 0.7897563344214069
    [ Info: Current moments: [-1.0628462499086393e-8, 0.0013758729086046206, 0.03685947775053056, 0.1122200673052686, 0.1267121104911768, 0.11545023646095326, 0.18953024109695388, 0.417852004614975, 0.32844948192946083]
    [ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.19575336980007382]
    [ Info: Current objective: 0.019919988134866416
    [ Info: Current parameters: [1.0373158337864115, 0.610890822236949, 0.523911568217978, 0.1534604220946339, 0.9019954288544385, 0.025268486991449714, 0.01943302698054841, 4.985506172597935, 22.227452886223144]

    Gini coefficient is 0.7467301374354274
    [ Info: Current moments: [-2.7970114201988938e-8, 0.0031543722968500523, 0.047897375496133064, 0.13830651476359596, 0.15203110838028858, 0.1348045670420864, 0.20855251735724153, 0.3152535726339186, 0.15857900842823006]
    [ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.09849268420725596]
    [ Info: Current objective: 0.007210112475255945
    [ Info: Current parameters: [1.5801590358425104, 0.4780977739070976, 0.5438986342173077, 0.3602548251198273, 0.9090958275108415, 0.12145383103800378, 0.04791284753194818, 4.134715435715584, 30.420090796113115]

    Model is simulated
    Gini coefficient is 0.7840888225692872
    [ Info: Current moments: [-5.263569035996611e-9, 0.007339658362633215, 0.040656722156436835, 0.10683510352095779, 0.11935944428129983, 0.11306280386393419, 0.2215372421955756, 0.3912090308827317, 0.3839227561658826]
    [ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.6281823916096266]
    [ Info: Current objective: 0.025583896702875017
    [ Info: Current parameters: [1.159187712551161, 0.32005114348938757, 0.3055920297053414, 0.8127235011785717, 0.993584381135709, 0.04895567224261037, 0.014116222983322872, 4.83112865454178, 22.880912328726705]

    Model is simulated
Gini coefficient is 0.7569456550629732
[ Info: Current moments: [-1.1734896071922805e-8, 0.0059044976822098475, 0.046906796621779545, 0.12663366926695627, 0.13686733587620628, 0.12101871378906574, 0.18865020963064366, 0.37401878886803475, 0.3704377172539187]
[ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.2867724872135324]
[ Info: Current objective: 0.009370021230969854
[ Info: Current parameters: [1.632962663983627, 0.15928316404189613, 0.8278772422633452, 0.8486318860910818, 0.9638647103321605, 0.11107561781818809, 0.015309881171175335, 2.1237295761337665, 17.574853656954026]

Gini coefficient is 0.7710257087554071
[ Info: Current moments: [-1.8121629413207255e-8, 0.0026425597408648543, 0.042073133270425736, 0.12212057111583001, 0.13506564663029286, 0.12087436534560321, 0.19155967520607062, 0.3856640668125421, 0.18605145948771246]
[ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.1595444315557763]
[ Info: Current objective: 0.005803069778608486
[ Info: Current parameters: [1.1565479602150837, 0.5519822979724376, 0.295077249390637, 0.1143987453976637, 0.9190607379320554, 0.08921853752302303, 0.04114875728998129, 3.447933966784906, 22.34817276623731]

Model is simulated
Gini coefficient is 0.7639208153356262
[ Info: Current moments: [-9.25561573606886e-9, 0.006162617896398869, 0.0458461445481452, 0.12302631296646821, 0.13403334476714426, 0.12072903125581601, 0.1997340234519002, 0.37046853436974303, 0.3942728355797555]
[ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.38052813171246097]
[ Info: Current objective: 0.003942638902889118
[ Info: Current parameters: [1.130774030155556, 0.3706046294036584, 0.4867626114068251, 0.7757795722185368, 0.9756001639003099, 0.07750717892626398, 0.013237601302745615, 3.9671538622513918, 38.612658112703436]

Model is simulated
Gini coefficient is 0.7483257890744222
[ Info: Current moments: [-1.0245122900101425e-8, 0.007161072320077926, 0.049993463006758825, 0.1333247400968109, 0.14553590217979565, 0.13184933729236856, 0.22230554971274355, 0.30982994563656757, 0.3648546587255785]
[ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 0.3410355354297059]
[ Info: Current objective: 0.0032440462575918606
[ Info: Current parameters: [1.1475493546589344, 0.48489691334398066, 0.48671760708436007, 0.21650920861043144, 0.9758656575550647, 0.1012530668538, 0.015821255049698238, 3.843053962577722, 28.135825217296784]
=#



#=


New Estimation: Added bequest/output ratio as the target and modified A so that K/Y = 3



=#


function olg_economy_1(;T = 6, r = 4, ch = 4, o = 1.0, δ = 0.46, α_k = 0.33, β = 0.85, r_bar = ((1.02)^(12-1) - 1),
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
    k_o =  α_k/(r_bar + δ)


    return (;T, r, ch, o, δ, α_k, β, r_bar, k_o, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pension, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand)
end




function objective_estimation_new(θ)
    """
    Objective function for the estimation of the model parameters.
    
    # Arguments:
    - `θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: γ ≡ risk aversion paramter on bequest motives
    - θ[2]: μ_r
    - θ[3]: ρ_r
    - θ[4]: σ_r
    - θ[5]: β
    - θ[6]: r_bar # this is b/w 0 and 1
    - θ[7]: κ
    - θ[8]: a̲
    - θ[9]: A
    - params: ModelParameters (defined outside the function)
    - target[1:8]: wealth dist moments
    - targets[9:10]: bequest/wealth ratio, capital-output ratio
    """

    params = olg_economy_1(;r_bar = ((1 + θ[6])^(12-1) - 1), γ = θ[1],μ_r = θ[2], ρ_r = θ[3],
                         σ_r = θ[4], β = (θ[5])^12,  κ = θ[7], a̲ = θ[8])
    k_l_demand = params[end]
    # k_o_r = (params[end]^(1 - params.α_k))/params.A
    
    # Solve the model with the updated parameters
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params);

    #Step-2: Simulate the model
    N = 100000    # number of simulated agents
    b_iter = 10   # iterations over simulated generations in order for the wealth distribution to converge
    #tol = 0.0002  # tolerance level for convergence of the wealth distribution
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1, KtoY, KtoL = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4)


    wealth_dist_model = sort(vcat(simM_1...), rev = false)
    cum_wealth = cumsum(wealth_dist_model)
    total_wealth = cum_wealth[end]
    N_20 = Int(round(0.2*length(wealth_dist_model)))
    N_40 = Int(round(0.4*length(wealth_dist_model)))
    N_60 = Int(round(0.6*length(wealth_dist_model)))
    N_80 = Int(round(0.8*length(wealth_dist_model)))
    N_90 = Int(round(0.9*length(wealth_dist_model)))
    N_95 = Int(round(0.95*length(wealth_dist_model)))
    N_99 = Int(round(0.99*length(wealth_dist_model)))
    
    moment_1 = sum(wealth_dist_model[1:N_20])/total_wealth
    moment_2 = sum(wealth_dist_model[N_20+1:N_40])/total_wealth
    moment_3 = sum(wealth_dist_model[N_40+1:N_60])/total_wealth
    moment_4 = sum(wealth_dist_model[N_60+1:N_80])/total_wealth
    moment_5 = sum(wealth_dist_model[N_80+1:N_90])/total_wealth
    moment_6 = sum(wealth_dist_model[N_90+1:N_95])/total_wealth
    moment_7 = sum(wealth_dist_model[N_95+1:N_99])/total_wealth
    moment_8 = sum(wealth_dist_model[N_99+1:end])/total_wealth
    # moment_9 = KtoY
    moment_9 = BtoA
    moment_10 = KtoL
    # moment_11 = k_o_r

    moments = [moment_1, moment_2, moment_3, moment_4, moment_5, moment_6, moment_7, moment_8, moment_9, moment_10]
    targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336, 0.012, k_l_demand]

    # moments = [moment_1,  moment_4,  moment_6, moment_7, moment_8, moment_9, moment_10, moment_11]
    # targets = [0.0, 0.112,  0.111, 0.267, 0.336, 0.012, k_l_demand, 3.0]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # @info "Capital-output ratio: $KtoY"
    # @info "Capital-output ratio-2: $k_o_r"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments)))
    # Modify the last 4 diagonal entries
    for i in 0:2
        W[end-i, end-i] = 10
    end
    # Objective function
    L = ((moments .- targets)./(targets .+ 1))' * W * ((moments .- targets)./(targets .+ 1))
    @info "Current objective: $L"
    @info "Current parameters: $θ"

    if isnan(L)
        return Inf
    else
        return L
    end
end

using PyCall
scipy_optimize = pyimport("scipy.optimize")
py_obj_fun = PyObject(function (θ) objective_estimation_new(θ) end)

#=Define bounds for the variables:
- γ ∈ [1, 2]
- μ_r ∈ [0.0, 1.0]
- ρ_r ∈ [0.2, 1.0]
- σ_r ∈ [0.01, 1.0]
- β ∈ [0.9, 1.0]
- r_bar ∈ [0, 1]
- κ ∈ [1, 5]
- a̲ ∈ [5, 40]

=#

bounds = [(0.8, 3.0), (0.001, 3.0), (0.001, 0.99), (0.001, 5.0), (0.4, 1.0),  (0.01, 0.3), (1.0, 10.0), (0.0, 100.0)]


solution = scipy_optimize["differential_evolution"](
    py_obj_fun,
    bounds,
    strategy="best1bin",
    maxiter=5000,
    tol=1e-5,
    mutation=(0.5, 1),
    recombination=0.7,
    disp=true,
    polish=true)





include("tools_new.jl")
# I am going to assume the below parameter values as the true values and now I will do the counterfactuals for this economy.
θ = [1.1475493546589344, 0.48489691334398066, 0.48671760708436007, 0.21650920861043144, 0.9758656575550647, 0.1012530668538, 0.015821255049698238, 3.843053962577722, 28.135825217296784]
@time objective_estimation(θ)  # The loss at these parameter values is the lowest I could get in a ge setting: 0.0032440462575918606

params = olg_economy(;r_bar = ((1 + θ[7])^(12-1) - 1), γ = θ[1],μ_r = θ[2], ρ_r = θ[3],
                         σ_r = θ[4], β = (θ[5])^12, p_4 = θ[6],  κ = θ[8], a̲ = θ[9])

(params[end]^(1 - params.α_k))/params.A

params.A


# Solve full model with ge rate of return
@time Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params; tax_regime = 1);               
# Simulating the model 
N = 10^5 # number of simulated agents
b_iter = 10 # iterations over simulated generations in order for the wealth distribution to converge
@time simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1, KtoY = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4);


plots_s1(params, simC_1, simM_1, simA_1, simMean_1, simStd_1, hi_children_1, ri_children_1, true, false);

# Making a plot for the Llorenz curve
# Your wealth ranks (x-axis of Lorenz curve)
default(dpi = 800)
wealth_ranks = [0.0002, 0.1027, 0.2021, 0.3051, 0.4203, 0.5429, 0.6640, 0.7757, 0.8682, 0.9449, 0.9861, 0.9963, 1]

# Wealth Distribution
wealth_dist_model = sort(vcat(simM_1...), rev = false)
cumulative_wealth = cumsum(wealth_dist_model)
total_wealth = cumulative_wealth[end]

# Compute the corresponding Lorenz curve points (y-axis)
lorenz_model = [sum(wealth_dist_model[1:floor(Int, x * length(wealth_dist_model))]) / total_wealth for x in wealth_ranks]
lorenz_data   = [-0.0002, -0.0054, -0.0051, -0.0031, 0.0048, 0.0230, 0.0565, 0.1098, 0.1925, 0.3351, 0.5792, 0.8810, 1.0000]


# Plotting the Lorenz curve for the model and data along with 45 degree line
Plots.plot(wealth_ranks, lorenz_model, label = "Model", xlabel = "Wealth ranks", ylabel = "Cumulative Percent of wealth", title = "Lorenz curve", legend = :topleft, color = :red, linewidth = 2, linestyle = :solid)
Plots.plot!(wealth_ranks, lorenz_data, label = "Data", color = :blue, linewidth = 2, linestyle = :dash)
Plots.plot!(wealth_ranks, wealth_ranks, label = "45 degree line", color = :black, linewidth = 2, linestyle = :dash)


# The simTax_1 is not constant. It varies everytime I run the simulation. It hovers around 69k, so that's what I will use.
println("The total tax revenue under capital income tax is: ", sum(simTax_1))
#= Counterfactual#1: Replacing capital income taxes with wealth taxes (τ_k = 0, τ_w = 0.25)
The goal is to compare the steady state outcomes at the initial steady state with the steady state outcomes after the policy change.
=#
# #########################################################################################
# Find the τ_w that results in a balanced budget in a general equilibrium Setting

function objective_bb(θ::Vector{Float64})
    """
    Objective_bb::Objective_budget_balance
    # Arguments:
    - θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: τ_w::Float64: Tax rate on wealth. (or τ_b: bequest tax rate). Strictly between 0 and 1
    - θ[2]: r̄::Float64: Interest rate. In the maximization algorithm, I'll assume it is strictly b/w (0,1)
    - other values of parameters are fixed at the estimated values from the previous part
    """
    params = olg_economy(;τ_w = θ[1], r_bar = ((1 + θ[2])^(12-1) - 1),
                         γ = 1.1475493546589344,μ_r = 0.48489691334398066, ρ_r = 0.48671760708436007,
                            σ_r = 0.21650920861043144, β= 0.9758656575550647, p_4 = 0.1012530668538,  κ = 3.843053962577722, a̲ = 28.135825217296784)
    k_l_demand = params[end]

    # Solve the model with the updated parameters
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params; tax_regime = 2);

    # Simulate the model with the updated parameters
    N = 10^5 # number of simulated agents
    b_iter = 10 # iterations over simulated generations in order for the wealth distribution to converge
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1 = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4; tax_regime = 2)
    k_l_supply = sum(simA_1)/sum(simY_1)

    moments = [k_l_demand,  simTax_1]
    targets = [k_l_supply,  69000]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments), length(moments)))
    #W[1, 1] = 1  # Weight on the capital-labor ratio
    # Objective function
    L = ((moments .- targets)./targets)' * W * ((moments .- targets)./targets)
    @info "Current objective: $L"
    @info "Current parameters: $(θ)"

    return L
end

py_obj_fun = PyObject(function (θ) objective_bb(θ) end)

# Define initial guess and constraints
initial_values = [0.05, 0.02] 
# Define bounds for the variables
bounds = [(0.0, 0.07), (0.0, 0.1)]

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

println("Optimal solution: (x, y) = ($x, $y)")

#=
Gini coefficient is 0.7364044544927191
[ Info: Current moments: [0.47040677032194267, 69004.78616000153]
[ Info: Current targets: [0.47043669031431895, 69000.0]
[ Info: Current objective: 8.856472144171888e-9
[ Info: Current parameters: [0.01201289591600022, 0.007609356616121853]

Gini coefficient is 0.736394874103687
[ Info: Current moments: [0.47043332328077897, 69001.59098837567]
[ Info: Current targets: [0.47039348812339343, 69000.0]
[ Info: Current objective: 7.703170020138403e-9
[ Info: Current parameters: [0.012016280072911372, 0.007607613447101612]

Gini coefficient is 0.7363928838891894
[ Info: Current moments: [0.47036985424484634, 68998.95751994448]
[ Info: Current targets: [0.47036040478512015, 69000.0]
[ Info: Current objective: 6.318651473178682e-10
[ Info: Current parameters: [0.012059609327685347, 0.007611780334019394]
=#



# #########################################################################################
# Find the τ_b that results in a balanced budget in a general equilibrium Setting

function objective_bequest(θ::Vector{Float64})
    """
    Objective_bb::Objective_budget_balance
    # Arguments:
    - θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: τ_w::Float64: Tax rate on wealth. (or τ_b: bequest tax rate). Strictly between 0 and 1
    - θ[2]: r̄::Float64: Interest rate. In the maximization algorithm, I'll assume it is strictly b/w (0,1)
    - other values of parameters are fixed at the estimated values from the previous part
    """
    params = olg_economy(;τ_b = θ[1], r_bar = ((1 + θ[2])^(12-1) - 1),
                         γ = 1.1475493546589344,μ_r = 0.48489691334398066, ρ_r = 0.48671760708436007,
                            σ_r = 0.21650920861043144, β= 0.9758656575550647, p_4 = 0.1012530668538,  κ = 3.843053962577722, a̲ = 28.135825217296784)
    k_l_demand = params[end]

    # Solve the model with the updated parameters
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params; tax_regime = 3);

    # Simulate the model with the updated parameters
    N = 10^5 # number of simulated agents
    b_iter = 10 # iterations over simulated generations in order for the wealth distribution to converge
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1 = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4; tax_regime = 3)
    k_l_supply = sum(simA_1)/sum(simY_1)

    moments = [k_l_demand,  simTax_1]
    targets = [k_l_supply,  69000]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments), length(moments)))
    #W[1, 1] = 1  # Weight on the capital-labor ratio
    # Objective function
    L = ((moments .- targets)./targets)' * W * ((moments .- targets)./targets)
    @info "Current objective: $L"
    @info "Current parameters: $(θ)"

    return L
end

using PyCall
scipy_optimize = pyimport("scipy.optimize")
py_obj_fun = PyObject(function (θ) objective_bequest(θ) end)

# Define initial guess and constraints
initial_values = [0.05, 0.02] 
# Define bounds for the variables
bounds = [(0.0, 0.8), (0.0, 0.1)]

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

println("Optimal solution: (x, y) = ($x, $y)")

#=
Gini coefficient is 0.7282079785448116
[ Info: Current moments: [0.44425852985984005, 70864.20954674142]
[ Info: Current targets: [0.4463243253917647, 69000.0]
[ Info: Current objective: 0.0007513695768763556
[ Info: Current parameters: [0.19538215684575447, 0.009393966655966611]

Model is simulated
Gini coefficient is 0.7317632657196432
[ Info: Current moments: [0.46022490542438244, 69044.64023801358]
[ Info: Current targets: [0.4600968312866081, 69000.0]
[ Info: Current objective: 4.96043410390452e-7
[ Info: Current parameters: [0.1149234540178316, 0.008287838960250177]

Gini coefficient is 0.731829440781905
[ Info: Current moments: [0.4603654405811213, 68999.9258961623]
[ Info: Current targets: [0.4603633877196988, 69000.0]
[ Info: Current objective: 2.103804775718579e-11
[ Info: Current parameters: [0.11387780656136964, 0.00827833542039668]
=#






# Gini coefficient is 0.9699969049246685
# [ Info: Current moments: [-3.8123894889212254e-8, 1.6066009671023028e-9, 0.003262480001142618, 0.012786485719788491, 0.014929581039129195, 0.01362465358144487, 0.02150878148408797, 0.9338880546917009, 0.20840498668840202, 1.0011407441192355, 0.09625979558130673]
# [ Info: Current targets: [0.0, 0.001, 0.045, 0.112, 0.12, 0.111, 0.267, 0.336, 3.0, 0.012, 0.037071138082480325]
# [ Info: Current objective: 16.52287007651885
# [ Info: Current parameters: [1.2773874586263954, 2.931222361028202, 0.2038144941536591, 4.978059732813568, 0.4854759710257428, 0.1218119634217788, 3.7655057431113725, 24.942511908663047]






