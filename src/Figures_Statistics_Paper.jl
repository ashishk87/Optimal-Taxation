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


global best_params = nothing
global lowest_loss = Inf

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
    - θ[6]: r_bar # this is b/w 0 and 1 # Note: this is no longer adjusted
    - θ[7]: κ
    - θ[8]: a̲
    - params: ModelParameters (defined outside the function)
    - target[1:8]: wealth dist moments
    - targets[9:10]: bequest/wealth ratio, capital-output ratio
    """

    # r is no longer part of estimation strategy
    params = olg_economy_1(;γ = θ[1],μ_r = θ[2], ρ_r = θ[3],
                         σ_r = θ[4], β = (θ[5])^12,  κ = θ[6], a̲ = θ[7])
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
    # moment_9 = BtoA
    moment_9 = KtoL
    # moment_11 = k_o_r

    moments = [moment_1, moment_2, moment_3, moment_4, moment_5, moment_6, moment_7, moment_8, moment_9]
    targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336, k_l_demand]

    # range_target=maximum(targets)−minimum(targets)+1e-8

    # moments = [moment_1,  moment_4,  moment_6, moment_7, moment_8, moment_9, moment_10, moment_11]
    # targets = [0.0, 0.112,  0.111, 0.267, 0.336, 0.012, k_l_demand, 3.0]
    @info "Current moments: $moments"
    @info "Current targets: $targets"
    # @info "Capital-output ratio: $KtoY"
    # @info "Capital-output ratio-2: $k_o_r"
    # Identity as weight matrix
    W = Diagonal(ones(length(moments)))
    # Modify the last 4 diagonal entries
    for i in 0:1
        W[end-i, end-i] = 10
    end
    # Objective function
    L = ((moments .- targets)./(1 .+ targets))' * W * ((moments .- targets)./(1 .+ targets))
    # L = ((moments .- targets))' * W * ((moments .- targets))
    @info "Current objective: $L"
    @info "Current parameters: $θ"

    if isnan(L)
        return Inf
    end
    # Update best parameters and lowest loss if the current loss is lower
    if L < lowest_loss
        global best_params = θ
        global lowest_loss = L
        open("log_estimation_w_bequest_ratio.txt", "a") do file
            write(file, "Best parameters: $best_params\n")
            write(file, "Lowest loss: $lowest_loss\n\n")
        end
    end
    
        
    return L
    
end



############################################
# Solving, Simulating at the Estimated values
############################################

#=Define bounds for the variables:
- γ ∈ [1, 2]
- μ_r ∈ [0.0, 1.0]
- ρ_r ∈ [0.2, 1.0]
- σ_r ∈ [0.01, 1.0]
- β ∈ [0.9, 1.0]
- r_bar ∈ [0, 1]  # This is no longer part of estimation process!!!!
- κ ∈ [1, 5]
- a̲ ∈ [5, 40]

=#

# Best parameters: [1.8853074473066045, 0.24997511017480784, 0.2665560882049375, 1.354245508478965, 0.9080689700856339, 6.570198564779724, 39.69109204745154]
# Lowest loss: 0.0037626415988087575

# θ = [1.8853074473066045, 0.24997511017480784, 0.2665560882049375, 1.354245508478965, 0.9080689700856339, 6.570198564779724, 39.69109204745154]
# KtoL =  0.11908912917573294

θ = [1.891914626923065, 0.08621988582156637, 0.20826426776554458, 1.6037696326646302, 0.9037909344624055, 5.996558359022116, 38.357584534305936]
# KtoL = 0.11908912917573294

# θ = [2.3280932336638136, 0.023711108062360653, 0.5526292712508588, 1.7186975952431194, 0.9060944470069096, 6.515969208131777, 21.00357381826005]

params = olg_economy_1(; γ = θ[1],μ_r = θ[2], ρ_r = θ[3],
                         σ_r = θ[4], β = (θ[5])^12, p_4 = θ[6],  κ = θ[6], a̲ = θ[7])


# Solve full model with ge rate of return
@time Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_5(params; tax_regime = 1);               
# Simulating the model 
N = 10^5 # number of simulated agents
b_iter = 20 # iterations over simulated generations in order for the wealth distribution to converge
@time simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_annual, r_mean, pen_total_1, simTax_1, KtoY, KtoL = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4);
KtoL
BtoA
# @time simY_2,simZ_2,simM_2,simC_2,simA_2,BtoA_2,simMean_2,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std, pen_total_1, simTax_1, KtoY, KtoL = sim_5(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,N,b_iter,1e-4);
params[end]




plots_s1(params, simC_1, simM_1, simA_1, simMean_1, simStd_1, hi_children_1, ri_children_1, true, false);


#=
Making Lorenz Curve
=#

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

# Save this plot
Plots.savefig("Draft_1_Ashish/Second_year_Presentation/Lorenz_curve.png")


# Computing the shares of wealth held between 0-20; 20-40; 40-60; 60-80; 80-90;90-95;95-99;99-100
wealth_dist_model = sort(vcat(simM_1...), rev = false)
cumulative_wealth = cumsum(wealth_dist_model)
total_wealth = cumulative_wealth[end]

N_20 = Int(round(0.2*length(wealth_dist_model)))
N_40 = Int(round(0.4*length(wealth_dist_model)))
N_60 = Int(round(0.6*length(wealth_dist_model)))
N_80 = Int(round(0.8*length(wealth_dist_model)))
N_90 = Int(round(0.9*length(wealth_dist_model)))
N_95 = Int(round(0.95*length(wealth_dist_model)))
N_99 = Int(round(0.99*length(wealth_dist_model)))

println("Share of wealth held by the bottom 20%: ", sum(wealth_dist_model[1:N_20])/total_wealth)
println("Share of wealth held by 20-40%: ", sum(wealth_dist_model[N_20+1:N_40])/total_wealth)
println("Share of wealth held by the 40-60%: ", sum(wealth_dist_model[N_40+1:N_60])/total_wealth)
println("Share of wealth held by the 60-80%: ", sum(wealth_dist_model[N_60+1:N_80])/total_wealth)
println("Share of wealth held by the 80-90%: ", sum(wealth_dist_model[N_80+1:N_90])/total_wealth)
println("Share of wealth held by the 90-95%: ", sum(wealth_dist_model[N_90+1:N_95])/total_wealth)
println("Share of wealth held by the 95-99%: ", sum(wealth_dist_model[N_95+1:N_99])/total_wealth)
println("Share of wealth held by the top 1%: ", sum(wealth_dist_model[N_99+1:end])/total_wealth)



# 90th percentile of the return distribution
return_dist_model = sort(r_annual, rev = false)
cumulative_return = cumsum(return_dist_model)

N_10 = Int(round(0.1*length(return_dist_model)))
N_90 = Int(round(0.9*length(return_dist_model)))


return_dist_model[N_90] - return_dist_model[N_10]
std(return_dist_model)
kurtosis(return_dist_model)

BtoA


