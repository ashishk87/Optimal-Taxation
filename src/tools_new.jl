# Loading some required packages
using Distributions, Plots, PyPlot, LaTeXStrings, IterTools, QuantEcon, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, CSVFiles
using Statistics, CSV, DataFrames, LinearAlgebra, Random, Statistics,Conda, BenchmarkTools, MacroTools, Base.Threads
using Optim, GLM, FreqTables, ForwardDiff, PyCall, PlotlyJS, HTTP, CovarianceMatrices, StatsBase,Printf
using JuMP, Ipopt, NLopt, StatsBase, Econometrics, CategoricalArrays, PyCall,  RCall, PrettyTables,FixedEffectModels, XLSX, BlockArrays,BlockBandedMatrices, NLsolve, Dates, IJulia, Interact
using IJulia, Base.Threads





"""
This file contains some useful functions for the project. These functions are the 
tools that will be used in several main functions of the project

Here's the index of all such tools and what they do.

1> nonlinspace: creates a non-linearly spaced vector of length n between x_min and x_max.

2> solveT: solves the last period's problem (deterministic no random shocks)

3> f_gini: computes the Gini-Coefficient

4> gauss_hermite: computes the nodes and weights for Gauss-Hermite quadrature
"""


#===================================
Function # 1: 
====================================#
function nonlinspace(x_min, x_max, n, phi)
    """
    This function generates a non-linearly spaced vector of length n between x_min and x_max. 
    The non-linearity is governed by the parameter phi. 
    Inputs:
    - x_min: minimum value of the vector
    - x_max: maximum value of the vector
    - n: length of the vector
    - phi: parameter that governs the non-linearity of the vector

    Outputs:
    - x: the non-linearly spaced vector

    ϕ = 1: linear spacing
    ϕ > 1: more points towards x_min
    """
    @assert x_max > x_min
    @assert n >= 2
    @assert phi >= 1

    # 1. Recursion
    y = zeros(n)

    y[1] =  x_min

    for i in 2:n
        y[i] = y[i-1] + (x_max - y[i-1])/(n-i+1)^phi
    end

    #3. assert increasing
    #@assert all(diff(y) .> 0)

    return y
end


#==========================================
Function # 2: Creates an exponential grid 
===========================================#
function create_exponential_grid(a, b, n; base=MathConstants.e)
    """
    This function generates an exponentially spaced vector of length n between a and b. 

    Inputs:
    - a: minimum value of the vector
    - b: maximum value of the vector
    - n: length of the vector
    - base: base of the exponential function

    Outputs:
    - grid: the exponentially spaced vector
    """
    @assert b > a "b must be greater than a"
    @assert n >= 2 "n must be at least 2"
    @assert a > 0 "a must be greater than 0 for exponential spacing"

    # Linearly space the exponents
    log_a = log(base, a)
    log_b = log(base, b)
    # This modification made to make autodiff work
    # log_a = log(a)
    # log_b = log(b)
    exponent_space = LinRange(log_a, log_b, n)

    # Apply the exponential function
    grid = base .^ exponent_space
    # This modification made to make autodiff work
    #grid = exp.(exponent_space)



    return grid
end



#===================================================
Function # 2: Solving the last period's problem
====================================================#
function solveT(par)
    """
    Solve static last period consumption choice problem

    input: Dictionary of parameters 'par'

    output: 
    """
    # Unpack parameters
    β = par["β"]
    ρ = par["ρ"]
    γ = par["γ"]
    κ = par["κ"]
    o = par["o"]
    a̲ = par["a̲"]
    𝒢_m_det = par["𝒢_m_det"]

    solvec = zeros(length(𝒢_m_det),1)  # solution storage
    
    for (im, m) in enumerate(𝒢_m_det)
        obj_fun = c -> ( (c/o)^(-ρ) - β*κ*((m - c + a̲)/o)^(-γ) )^2
        res  = Optim.optimize(obj_fun, 0, m + 1.0e-6; iterations = 100000, abs_tol = 1e-6 )      
        solvec[im] = Optim.minimizer(res)
    end

    return solvec
end


function solveT1_s4(model_params)
    """
    Solve static last period consumption choice problem

    input: Dictionary of parameters 'par'

    output: 
    """
    # Unpack parameters
    # β = model_params.β
    # ρ = model_params.ρ
    # γ = model_params.γ
    # κ = model_params.κ
    # o = model_params.o
    # a̲ = model_params.a̲
    # 𝒢_m_det = model_params.𝒢_m_det
    # 𝒢_a_det = model_params.𝒢_a_det
    # r_het = model_params.r_het
    # H = model_params.H
    # pen = model_params.pension

    # Unpacking parameters
    T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params

   



    H_Cstar_last = Matrix{Float64}(undef, length(H), length(𝒢_a_det))  # solution storage
    
    # 1) Loop over the skill levels (for pension)
    @threads for ih in 1:length(H)

        #solvec = zeros(Float64, length(𝒢_a_det),1)  # solution storage
        for (im, m) in enumerate(𝒢_a_det)
            m_plus = m + pen[ih]
            obj_fun = c -> ( (c/o)^(-ρ) - β*κ*((m_plus - c + a̲)/o)^(-γ) )^2
            res  = Optim.optimize(obj_fun, 0, m + 1.0e-6; iterations = 100000, abs_tol = 1e-6 )      
            H_Cstar_last[ih,im] = Optim.minimizer(res)
        end
        #H_Cstar_last[ih,:] = solvec
    end # End of loop over skill levels
    ###########################################################################################################

    return H_Cstar_last
end



# For ModelParameter struct
function solveT1(model_params)
    """
    Solve static last period consumption choice problem

    input: Dictionary of parameters 'par'

    output: 
    """
    # Unpack parameters
    # β = model_params.β
    # ρ = model_params.ρ
    # γ = model_params.γ
    # κ = model_params.κ
    # o = model_params.o
    # a̲ = model_params.a̲
    # 𝒢_m_det = model_params.𝒢_m_det
    # 𝒢_a_det = model_params.𝒢_a_det
    # r_het = model_params.r_het
    # H = model_params.H
    # pen = model_params.pension

    # Unpacking parameters
    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, 
    r_het, ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params



    H_Cstar_last = Matrix{Float64}(undef, length(H), length(𝒢_a_det))  # solution storage
    
    # 1) Loop over the skill levels (for pension)
    @threads for ih in 1:length(H)

        #solvec = zeros(Float64, length(𝒢_a_det),1)  # solution storage
        for (im, m) in enumerate(𝒢_a_det)
            m_plus = m + pen[ih]
            obj_fun = c -> ( (c/o)^(-ρ) - β*κ*((m_plus - c + a̲)/o)^(-γ) )^2
            res  = Optim.optimize(obj_fun, 0, m + 1.0e-6; iterations = 100000, abs_tol = 1e-6 )      
            H_Cstar_last[ih,im] = Optim.minimizer(res)
        end
        #H_Cstar_last[ih,:] = solvec
    end # End of loop over skill levels
    ###########################################################################################################

    return H_Cstar_last
end


function solveT1!(CT_vec::Vector{Float64}, model_params)
    """
    Solve static last period consumption choice problem

    input: Dictionary of parameters 'par'

    output: 
    """
    # Unpack parameters
    β = model_params.β
    ρ = model_params.ρ
    γ = model_params.γ
    κ = model_params.κ
    o = model_params.o
    a̲ = model_params.a̲
    𝒢_m_det = model_params.𝒢_m_det

    # Ensure Ct_vec is the correct length
    resize!(CT_vec, length(𝒢_m_det))
    
    for (im, m) in enumerate(𝒢_m_det)
        obj_fun = c -> ( (c/o)^(-ρ) - β*κ*((m - c + a̲)/o)^(-γ) )^2
        res  = Optim.optimize(obj_fun, 0, m + 1.0e-6; iterations = 100000, abs_tol = 1e-6 )      
        CT_vec[im] = Optim.minimizer(res)
    end

end

#===================================================
Function # 2: Computing the Gini-Coefficient
====================================================#
function f_gini(InputVector, strat) # Calculation of Gini for a given wealth vector
    """
    inputs:
    InputVector: which is a list or array of numeric values representing wealth
    strat: a numerical value that dictates the stratification or grouping level for the calculation

    output: returns the gini coefficient for the given wealth vector
    """
    if length(InputVector) < strat
        println("Input must have length greater than strat")
        return true
    end

    # Input vector may not be divisible by strat
    Dim = strat*floor(Int, length(InputVector)/strat)

    #= resamples the InputVector without replacement to create a new array of length Dim.
        This new array is then sorted in ascending order =#
    New  = sort(sample(InputVector, Dim, replace = false))

    #=
    reshapes the sorted array into a 2D array with strat number of columns and Dim/strat 
    number of rows, and then transposes it. This step organizes the data into groups for further analysis.
    =#
    Reshaped = reshape(New, Int(Dim/strat) ,strat)
    Colsum = sum(Reshaped, dims = 1) # sums the columns of the 2D array
    Perc =  Colsum./sum(Colsum) # calculates the percentage of total wealth held by each group
    # Preallocating
    Ginisum = zeros(strat, strat)
    
    for l in 1:strat
        for k in 1:strat
            Ginisum[l,k] = abs(Perc[l] - Perc[k]) # calculates the difference between the percentage of wealth held by each group
        end
    end

    return sum(sum(Ginisum))/(2*strat*sum(Perc)) # returns the gini coefficient
end




#===================================================
Function # 2: Computing the nodes and weights for Gauss-Hermite quadrature
====================================================#
function gauss_hermite(S)
    """
    Inputs:
    S: Number of grid points

    Output:
    (i): x: Grid points (Location of Gauss-Hermite nodes)
    (ii): w: Weights of Gauss-Hermite quadrature
    """
    # a. calculations
    a = sqrt.((1:S)./ 2)
    #= Used to create a diagonal matrix 
    The main diagonal consists of all the zeros
    The first diagonal above the main diagonal consists of a[1:end-1]
    The first diagonal below the main diagonal consists of a[1:end-1]
    =#
    CM = diagm(0 => zeros(S), 1 => a[1:end-1], -1 => a[1:end-1]) 
    L, V = eigen(CM)
    V = transpose(V[:, sortperm(L)])
 
    # b. nodes and weights
    x = sort(L)
    w = sqrt(pi) .* V[:, 1].^2

    return x, w
    
end

#===================================================
Function # 2: BiLinear Interpolation Functions
====================================================#

# Define the function binary_search with types specified for each input
function binary_search(imin::Int64, Nx::Int64, x::Vector{Float64} , xi::Float64)
    """
    inputs:
    imin: lowest index
    Nx: number of gridpoints
    x: Grid
    xi: Point to interpolate over

    output:
    ix: Index of the closest grid point to the left of xi

    """
    
    # a. checks
    # Check if the target value (xi) is less than or equal to the first element in the array
    # If so, return 0 as it's the first position
    if xi <= x[1]
        return 1
    # Check if the target value (xi) is greater than or equal to the second last element in the array
    # If so, return Nx-2 as it's the position before the last
    elseif xi >= x[Nx-1]
        return Nx-1
    end
    
    # b. binary search
    # Initialize half to half of Nx, this will be used to reduce the search space
    half = Nx ÷ 2  # Note: ÷ is integer division in Julia, equivalent to // in Python
    
    imin = 1  # Initialize the lower bound to 1
    
    while half > 0
        imid = imin + half  # Calculate the middle index
        # If the middle element is less than or equal to the target, move the search to the right half
        if x[imid] <= xi
            imin = imid
        end
        # Reduce the search space by half
        Nx -= half
        half = Nx ÷ 2
    end
    
    return imin
end



function _interp_2d(grid1::Array{Float64,1}, grid2::Array{Float64,1}, value::Array{Float64,2}, xi1::Float64, xi2::Float64, j1::Int64, j2::Int64)
    """
    2D interpolation for one point with known location.
    
    Args:
        grid1: 1D grid as an array of floats.
        grid2: 1D grid as an array of floats.
        value: 2D array of values at grid points.
        xi1: The x-coordinate of the input point.
        xi2: The y-coordinate of the input point.
        j1: The x-coordinate index in the grid where the input point falls.
        j2: The y-coordinate index in the grid where the input point falls.
        
    Returns:
        The interpolated value at the input point.
    """

    # a. Calculate the distances from the input points to the grid points on each axis.
    # These are used in the weighted average calculation for interpolation.
    nom_1_left = grid1[j1+1] - xi1
    nom_1_right = xi1 - grid1[j1]

    nom_2_left = grid2[j2+1] - xi2
    nom_2_right = xi2 - grid2[j2]

    # b. Perform the bilinear interpolation.
    # Calculate the denominator for the weighted average.
    #Area of the rectilinear cell in the grid that contains the input point.
    denom = (grid1[j1+1] - grid1[j1]) * (grid2[j2+1] - grid2[j2])
    
    # Initialize the numerator for the weighted average.
    nom = 0.0

    # Loop over the corners of the cell in the grid that contains the input point.
    # Calculate the contribution of each corner to the interpolated value.
    for k1 in 0:1
        nom_1 = k1 == 0 ? nom_1_left : nom_1_right
        for k2 in 0:1
            nom_2 = k2 == 0 ? nom_2_left : nom_2_right
            # Accumulate the weighted average.
            nom += nom_1 * nom_2 * value[j1+k1, j2+k2]
        end
    end

    # Return the interpolated value, which is the weighted average.
    return nom / denom
end


function interp_2d(grid1::Vector{Float64}, grid2::Vector{Float64}, value::Matrix{Float64}, xi1::Float64, xi2::Float64)
    """
    2d interpolation for one point. The point's location is known using the
    binary search algorithm. And then everything is fed into the function defined earlier

    Args:
        grid1 (AbstractArray): 1d grid
        grid2 (AbstractArray): 1d grid
        value (AbstractArray): value array (2d)
        xi1 (Number): input point
        xi2 (Number): input point

    Returns:
        yi (Number): output
    """

    # a. Search in each dimension
    j1 = binary_search(0, length(grid1), grid1, xi1)
    j2 = binary_search(0, length(grid2), grid2, xi2)


    return _interp_2d(grid1, grid2, value, xi1, xi2, j1, j2)
end



#=================================================================================================
=================================================================================================#
function interp_2d_to_rep(js::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, 
    value::Matrix{Float64}, xi1::Float64, xi2::Float64)::Float64
"""
2d interpolation for one point (with later repetition without search)

# Arguments
- `js`: Vector{Int64} for storing indices of search results
- `grid1`: Vector{Float64} representing the 1d grid for the first dimension
- `grid2`: Vector{Float64} representing the 1d grid for the second dimension
- `value`: Matrix{Float64} representing the 2d array of values
- `xi1`: Float64, the input point in the first dimension
- `xi2`: Float64, the input point in the second dimension

# Returns
- `Float64`: interpolated value at the point (xi1, xi2)
"""

    # a. Search in each dimension using binary search
    # Binary search is replaced with findfirst which is similar to np.searchsorted
    # Julia arrays are 1-based, hence the `-1` for conversion from 0-based indexing
    js[1] = j1 = binary_search(1, length(grid1), grid1, xi1)
    js[2] = j2 = binary_search(1, length(grid2), grid2, xi2)

    # b. Call a 2d interpolation function and return the result
    # _interp_2d is a placeholder for the actual interpolation logic, which needs to be defined separately
    return _interp_2d(grid1, grid2, value, xi1, xi2, j1, j2)

end

#=================================================================================================
=================================================================================================#
function interp_2d_from_rep(js::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, 
    value::Matrix{Float64}, xi1::Float64, xi2::Float64)::Float64
    # a. using stored indices
    j1 = js[1]
    j2 = js[2]

    return _interp_2d(grid1, grid2, value, xi1, xi2, j1, j2)
end

function interp_2d_vec(grid1::Vector{Float64}, grid2::Vector{Float64}, 
    value::Matrix{Float64}, xi1::Vector{Float64}, xi2::Vector{Float64}, yi::Vector{Float64})::Vector{Float64}
    """ 2d interpolation for vector of points
        
    Args:

        grid1 (numpy.ndarray): 1d grid
        grid2 (numpy.ndarray): 1d grid
        value (numpy.ndarray): value array (2d)
        xi1 (numpy.ndarray): input vector
        xi2 (numpy.ndarray): input vector
        yi (numpy.ndarray): output vector
    """

    for i in 1:length(yi)
        yi[i] = interp_2d(grid1, grid2, value, xi1[i], xi2[i])
    end

    return yi
end



#=================================================================================================
=================================================================================================#
function interp_2d_prep(grid1::Vector{Float64}, xi1::Float64, Nyi::Int64)::Vector{Int64}
    """
    Preparation for 2D interpolation of only the last dimension.

    Args:
        grid1: 1D grid.
        xi1: Input point.
        Nyi: Number of points to be evaluated.

    Returns:
        prep: Information for remaining operations.
    """

    # a. Search in non-last dimensions using a binary search algorithm.
    j1 = binary_search(1, length(grid1), grid1, xi1)  

    # b. Prepare the output array.
    # Initialize an array of zeros with Int64 type and size 1+Nyi
    prep = zeros(Int64, 1+Nyi)
    prep[end] = j1  # Assign the found index to the last position of the prep array

    return prep
end

#=================================================================================================
=================================================================================================#
function _interp_2d_only_last_vec(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, 
                                  value::Matrix{Float64}, xi1::Float64, xi2::Vector{Float64}, yi::Vector{Float64}, monotone::Bool, search::Bool)
    """
    2d interpolation for vector of points
        
    Args:

    - prep: information for remaining operations
    - grid1: 1d grid
    - grid2: 1d grid
    - value: value array (2d)
    - xi1: input point
    - xi2: vector of points
    - i.e. set of points to be interpolated are: (xi1, xi2[1]), (xi1, xi2[2]), ...)
    - yi: output vector
    - monotone: indicator for whether xi2 is monotone
    - search: indicator for whether search is needed at all

    """

    # a. search in last dimension
    Nyi = length(yi)
    j1 = prep[Nyi+1] # The last element of prep is the index of xi1 in grid1. 

    # Rest of the elements of prep are the indices of xi2 in grid2.

    # If the search flag is true, find the appropriate indices in grid2 for each xi2.
    if search
        # Loop through each xi2 point to find its position in the grid2.
        for i in 1:Nyi # (Note this loop is over 1:Nyi, to find the index of each xi2 point in grid2)

            # If the xi2 is monotonic (i.e., steadily increasing or decreasing) and not the first element,
            # optimize the search by starting from the previous found index.
            if monotone && i > 1
                j2 = prep[i-1]
                # Incrementally search through grid2 until the correct index is found.
                #=
                Components of the Loop:
                Condition 1 - xi2[i] >= grid2[j2 + 1]:
                This condition checks whether the current value of xi2[i] is greater than or equal to the next value in the grid (grid2[j2 + 1]).
                If this is true, it means that xi2[i] hasn't been located between grid2[j2] and grid2[j2 + 1] yet, and the search needs to continue to the next segment of grid2.
                Condition 2 - j2 < length(grid2) - 1:
                This ensures that the index j2 doesn't exceed the bounds of the grid2 array.
                length(grid2) - 1 is the second-to-last index in grid2, which is the furthest j2 can go while still allowing grid2[j2 + 1] to be a valid expression.
                j2 += 1:
                This statement increments j2 by one.
                It's executed if both conditions are true, meaning the correct segment hasn't been found yet and j2 hasn't reached the end of the grid.
                Incrementing j2 moves the search to the next segment in grid2.  
                =#
                while xi2[i] >= grid2[j2+1] && j2 < length(grid2)-1
                    j2 += 1
                end
                prep[i] = j2
            else
                prep[i] = binary_search(1, length(grid2), grid2, xi2[i])  # Adjusted for 1-based indexing
            end
        end
    end

    # b. initialize
    fill!(yi, 0.0)

    # c. interpolation
    nom_1_left = grid1[j1+1] - xi1
    nom_1_right = xi1 - grid1[j1]

    denom = (grid1[j1+1] - grid1[j1])
    for k1 in 0:1
        nom_1 = (k1 == 0 ? nom_1_left : nom_1_right)  
        for i in 1:length(yi)
            for k2 in 0:1
                j2 = prep[i]
                nom_2 = (k2 == 0 ? grid2[j2+1] - xi2[i] : xi2[i] - grid2[j2])            
                yi[i] += nom_1 * nom_2 * value[j1+k1, j2+k2]  # weighted average of the four corners. See the earlier function to understand the intuition. It is same, here we are only doing it over multiple points.
            end
        end
    end

    for i in 1:Nyi
        j2 = prep[i]
        yi[i] /= denom * (grid2[j2+1] - grid2[j2])
    end

    return yi
end

#=================================================================================================
Same function as above but for non-monotonic sequence of points in vector xi2
=================================================================================================#

function interp_2d_only_last_vec(prep::Vector{Int64}, grid1::Vector{Float64},
                                 grid2::Vector{Float64}, value::Matrix{Float64},
                                 xi1::Float64, xi2::Vector{Float64},yi::Vector{Float64})
    """ 2d interpolation for vector of points where xi2 is non-monotone
        
    Args:
                             
    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (2d)
    xi1 (double): input point
    xi2 (numpy.ndarray): vector of points
    yi (numpy.ndarray): output vector

    """

    return _interp_2d_only_last_vec(prep,grid1,grid2,value,xi1,xi2,yi,false,true)                             

    
end

#=================================================================================================
Same function as above but for monotonic sequence of points in vector xi2
=================================================================================================#

function interp_2d_only_last_vec_mon(prep::Vector{Int64}, grid1::Vector{Float64},
    grid2::Vector{Float64}, value::Matrix{Float64},
    xi1::Float64, xi2::Vector{Float64},yi::Vector{Float64})
    """ 2d interpolation for vector of points where xi2 is monotone

    Args:

    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (2d)
    xi1 (double): input point
    xi2 (numpy.ndarray): vector of points
    yi (numpy.ndarray): output vector

    """

    return _interp_2d_only_last_vec(prep,grid1,grid2,value,xi1,xi2,yi,true,true)                             


end



#=================================================================================================
Same function as above but for monotonic sequence of points in vector xi2
=================================================================================================#

function interp_2d_only_last_vec_mon(prep::Vector{Int64}, grid1::Vector{Float64},
    grid2::Vector{Float64}, value::Matrix{Float64},
    xi1::Float64, xi2::Vector{Float64},yi::Vector{Float64})
    """ 2d interpolation for vector of points where xi2 is monotone and search is not needed

    Args:

    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (2d)
    xi1 (double): input point
    xi2 (numpy.ndarray): vector of points
    yi (numpy.ndarray): output vector

    """

    return _interp_2d_only_last_vec(prep,grid1,grid2,value,xi1,xi2,yi,true,false)                             

end


#=================================================================================================
=================================================================================================#

function interp_linear_1d_scalar(grid::Vector{Float64}, value::Vector{Float64}, xi::Float64)
    """ 
    raw 1D interpolation
    inputs:
    grid: Grid to interpolate over
    value: Array of values defined over the grid
    xi: Point to interpolate over

    output:
    yi: Interpolated value
    """

    # a. search
    ix = binary_search(1, length(grid), grid, xi) # Find closest index to the left

    # b. relative positive
    rel_x = (xi - grid[ix])/(grid[ix+1] - grid[ix])

    # c. interpolate
    yi = value[ix] + rel_x*(value[ix+1] - value[ix])

    return yi

end


#=================================================================================================
=================================================================================================#

function interp_linear_1d(grid::Vector{Float64}, value::Vector{Float64}, X::Vector{Float64})
    """
    inputs
    grid: Grid to interpolate over
    value: Array of values defined over the grid
    X: Points (vector) to interpolate over

    output:
    Y: Interpolated values (vector)
    """
    Y = zeros(length(X))

    for i in eachindex(X)
        Y[i] = interp_linear_1d_scalar(grid, value, X[i])
    end
    return Y
end


#=================================================================================================
3D Interpolation
=================================================================================================#


#=================================================================================================
When the location of the point is known
=================================================================================================#

#=================================================================================================
When the location of the point is known
=================================================================================================#
function _interp_3d(grid1::Array{Float64,1}, grid2::Array{Float64,1}, grid3::Array{Float64,1},
                   value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Float64,
                   j1::Int64, j2::Int64, j3::Int64) :: Float64
    """
    3D interpolation for one point with known location in the grid.

    Args:
    - grid1, grid2, grid3: 1D grids representing the axes of the 3D space.
    - value: 3D array of values at each point in the grid.
    - xi1, xi2, xi3: The x, y, z coordinates of the input point for interpolation.
    - j1, j2, j3: The indices in the grid closest to the input point.

    Returns:
    - yi: The interpolated value at the input point.

    Example:
    # Define the interp_3d function as provided in the previous conversion

    # Define a simple 3D grid and value array
    grid1 = [0.0, 1.0]
    grid2 = [0.0, 1.0]
    grid3 = [0.0, 1.0]
    value = zeros(2,2,3)
    value[:,:,1] = [1 2; 2 3]
    value[:,:,2] = [3 4; 4 88]
    value[:,:,3] = [5 6; 6 7]
    xi1, xi2, xi3 = 0.5, 0.5, 0.5
    j1, j2, j3 = 1, 1, 1  # Julia is 1-indexed

    #Perform the interpolation
    result_jl = interp_3d(grid1, grid2, grid3, value, xi1, xi2, xi3, j1, j2, j3)
    println(result_jl)
    """

    # a. Calculate the distances to the left and right neighbors in each dimension
    nom_1_left = grid1[j1+1] - xi1
    nom_1_right = xi1 - grid1[j1]

    nom_2_left = grid2[j2+1] - xi2
    nom_2_right = xi2 - grid2[j2]

    nom_3_left = grid3[j3+1] - xi3
    nom_3_right = xi3 - grid3[j3]

    # b. Perform the trilinear interpolation
    denom = (grid1[j1+1] - grid1[j1]) * (grid2[j2+1] - grid2[j2]) * (grid3[j3+1] - grid3[j3])
    nom = 0.0
    for k1 in 0:1, k2 in 0:1, k3 in 0:1
        nom += ((k1 == 0 ? nom_1_left : nom_1_right) *
                (k2 == 0 ? nom_2_left : nom_2_right) *
                (k3 == 0 ? nom_3_left : nom_3_right) *
                value[j1+k1, j2+k2, j3+k3])
    end

    return nom / denom
end

#=================================================================================================
When the location of the point is unknown: Use the above function
=================================================================================================#
function interp_3d(grid1::Array{Float64,1}, grid2::Array{Float64,1}, grid3::Array{Float64,1},
    value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Float64) :: Float64
"""
3D interpolation for one point with unknown location in the grid.
`binary search` function is used to find the location of the point

Args:
- grid1, grid2, grid3: 1D grids representing the axes of the 3D space.
- value: 3D array of values at each point in the grid.
- xi1, xi2, xi3: The x, y, z coordinates of the input point for interpolation.
- j1, j2, j3: The indices in the grid closest to the input point.

Returns:
- yi: The interpolated value at the input point.

"""

    # a: search in each dimension
    j1 = binary_search(1, length(grid1), grid1, xi1)
    j2 = binary_search(1, length(grid2), grid2, xi2)
    j3 = binary_search(1, length(grid3), grid3, xi3)

    return _interp_3d(grid1, grid2, grid3, value, xi1, xi2, xi3, j1, j2, j3)

end

#=================================================================================================
3D interpolation for vector of points
=================================================================================================#
function interp_3d_vec(grid1::Array{Float64,1}, grid2::Array{Float64,1}, grid3::Array{Float64,1},
    value::Array{Float64,3}, xi1::Vector{Float64}, xi2::Vector{Float64}, xi3::Vector{Float64}, yi::Vector{Float64})::Vector{Float64}
    """
    3d interpolation for vector of points

    Args:
    - grid1, grid2, grid3: 1d grids representing the axes of the 3d space
    - value: 3d array of values at each point in the grid
    - xi1: input vector for the first dimension
    - xi2: input vector for the second dimension
    - xi3: input vector for the third dimension
    - yi: output vector

    Example:
    # Define a simple 3D grid and value array
    grid1 = [0.0, 1.0]
    grid2 = [0.0, 1.0]
    grid3 = [0.0, 1.0]
    value = zeros(2,2,3)
    value[:,:,1] = [1 2; 2 3]
    value[:,:,2] = [3 4; 4 88]
    value[:,:,3] = [5 6; 6 7]
    xi1, xi2, xi3 = [0.5, 0.7], [0.5,  0.6], [0.5,  0.3]
    yi = zeros(2)
    #Perform the interpolation
    result_jl = interp_3d_vec(grid1, grid2, grid3, value, xi1, xi2, xi3, yi)
    println(result_jl)

    """

    for i in eachindex(yi)
        yi[i] = interp_3d(grid1, grid2, grid3, value, xi1[i], xi2[i], xi3[i])
    end

    return yi
end



#=================================================================================================
Preparation for 3d interpolation of only the last dimension:
    This function is used to fix the index in the any two dimensions and then iterate over all 
    the points in the third dimension to interpolate over them. Same logic followed as was followed
    in the 2d case.
=================================================================================================#
function interp_3d_prep(grid1::Vector{Float64}, grid2::Vector{Float64}, grid3::Vector{Float64},
                        value::Array{Float64,3}, xi1::Float64, xi2::Float64, Nyi::Int64)::Vector{Int64}
    """
    preperation for 3d interpolation of only last dimension
        
        Args:
    
            grid1 : 1d grid
            grid2 : 1d grid
            grid3 : 1d grid
            value (numpy.ndarray): value array (3d)
            xi1 (double): input point
            xi2 (double): input point
            Nyi (int): number of points to be evaluated
    
        Returns:
    
            prep (numpy.ndarray): information for remaining operations
    """
    # a: search in non-last dimensions
    j1 = binary_search(1, length(grid1), grid1, xi1)
    j2 = binary_search(1, length(grid2), grid2, xi2)

    # b: prepare output array
    prep = zeros(Int64, 2+Nyi)
    prep[end-1] = j1
    prep[end] = j2

    return prep
end

#=================================================================================================
3D interpolation of only last dimension
=================================================================================================#
function interp_3d_only_last(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64},
                             grid3::Vector{Float64}, value::Array{Float64,3}, xi1::Float64,xi2::Float64, xi3::Float64)
    """ 3d interpolation of only last dimension
    
    Args:

    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    grid3 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (3d)
    xi1 (double): input point
    xi2 (double): input point
    xi3 (double): input point

    Returns:

        yi (double): output

    """

    # a: search in last dimension
    j1 = prep[1]
    j2 = prep[2]
    j3 = binary_search(1, length(grid3), grid3, xi3)

    return _interp_3d(grid1, grid2, grid3, value, xi1, xi2, xi3, j1, j2, j3)

end


#=================================================================================================
3D interpolation of only last dimension using the previous two functions: 
     for fixed points in two dimensions then iterating over points in the third dimension
=================================================================================================#

function _interp_3d_only_last_vec(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, grid3::Vector{Float64},
                                  value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Vector{Float64}, yi::Vector{Float64}, monotone::Bool, search::Bool)::Vector{Float64}



        """ 3d interpolation for vector of points

        Args:

            prep (numpy.ndarray): information for remaining operations
            grid1 (numpy.ndarray): 1d grid
            grid2 (numpy.ndarray): 1d grid
            grid3 (numpy.ndarray): 1d grid
            value (numpy.ndarray): value array (3d)
            xi1 (double): input point
            xi2 (double): input point
            xi3 (numpy.ndarray): input vector
            yi (numpy.ndarray): output vector
            monotone (bool): indicator for whether xi3 is monotone
            search (bool): indicator for whether search is needed at all


            Example:
            grid1 = [0.0, 1.0, 2.0]
            grid2 = [0.0, 1.0, 3.0]
            grid3 = [0.0, 1.0, 3.0]
            value = zeros(3,3,3)
            value[:,:,1] = [1 2 5; 2 3 6; 4  5  9]
            value[:,:,2] = [3 4 5; 4 5 8; 6  7  13]
            value[:,:,3] = [5 6 67; 6 7 58; 8  9  56]
            xi1, xi2, xi3 = 0.5, 0.7, [1.2,  1.3, 0.8]
            Nyi = length(xi3)   # Number of points to be evaluated
            yi = zeros(Nyi)
            prep = interp_3d_prep(grid1, grid2, grid3, value, xi1, xi2, Nyi)
            #Perform the interpolation
            result_jl =  _interp_3d_only_last_vec(prep, grid1, grid2, grid3, value, xi1, xi2, xi3, yi, false, true)
            println(result_jl)
        """
         
        # a: search in last dimension
        Nyi  = length(yi)
        j1 = prep[Nyi+1]
        j2 = prep[Nyi+2]

        # Same logic as in the 2d case. So, refer to that for intuition. Commenting only the differences.
        if search
            for i in 1:Nyi
                if monotone && i > 1
                    j3 = prep[i-1]
                    while xi3[i] >= grid3[j3+1] && j3 < length(grid3)-1
                        j3 += 1
                    end
                    prep[i] = j3
                else
                    prep[i] = binary_search(1, length(grid3), grid3, xi3[i])
                end
            end
        end
            
    # b: initialize
    fill!(yi, 0.0)

    # c: interpolation
    nom_1_left = grid1[j1+1] - xi1
    nom_1_right = xi1 - grid1[j1]

    nom_2_left = grid2[j2+1] - xi2
    nom_2_right = xi2 - grid2[j2]

    denom = (grid1[j1+1] - grid1[j1]) * (grid2[j2+1] - grid2[j2])

    for k1 in 0:1, k2 in 0:1
        nom_1 = (k1 == 0 ? nom_1_left : nom_1_right)
        nom_2 = (k2 == 0 ? nom_2_left : nom_2_right)
        for i in 1:Nyi
            for k3 in 0:1
                j3 = prep[i]
                nom_3 = (k3 == 0 ? grid3[j3+1] - xi3[i] : xi3[i] - grid3[j3])
                yi[i] += nom_1 * nom_2 * nom_3 * value[j1+k1, j2+k2, j3+k3]
            end
        end
    end

    for i in 1:Nyi
        j3 = prep[i]
        yi[i] /= denom * (grid3[j3+1] - grid3[j3])
    end
        

    return yi
end


#=================================================================================================
3D interpolation of only last dimension: Operationalizing the previous function
                                         Default: monotone = false, search = true
=================================================================================================#

function interp_3d_only_last_vec(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, grid3::Vector{Float64},
                                 value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Vector{Float64}, yi::Vector{Float64})::Vector{Float64}
    """ 3d interpolation for vector of points

    Args:

        prep (numpy.ndarray): information for remaining operations
        grid1 (numpy.ndarray): 1d grid
        grid2 (numpy.ndarray): 1d grid
        grid3 (numpy.ndarray): 1d grid
        value (numpy.ndarray): value array (3d)
        xi1 (double): input point
        xi2 (double): input point
        xi3 (numpy.ndarray): input vector
        yi (numpy.ndarray): output vector

    """

    return _interp_3d_only_last_vec(prep, grid1, grid2, grid3, value, xi1, xi2, xi3, yi, false, true)
end
    

#=================================================================================================
3D interpolation of only last dimension: Operationalizing the previous function
                                         Here: monotone = true, search = true
=================================================================================================#

function interp_3d_only_last_vec_mon(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, grid3::Vector{Float64},
    value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Vector{Float64}, yi::Vector{Float64})::Vector{Float64}
    """ 3d interpolation for vector of points where xi3 is monotone

    Args:

    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    grid3 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (3d)
    xi1 (double): input point
    xi2 (double): input point
    xi3 (numpy.ndarray): input vector
    yi (numpy.ndarray): output vector

    """

    return _interp_3d_only_last_vec(prep, grid1, grid2, grid3, value, xi1, xi2, xi3, yi, true, true)

end

    
#=================================================================================================
3D interpolation of only last dimension: Operationalizing the previous function
                                         Here: monotone = true, search = false
=================================================================================================#

function interp_3d_only_last_vec_mon_rep(prep::Vector{Int64}, grid1::Vector{Float64}, grid2::Vector{Float64}, grid3::Vector{Float64},
    value::Array{Float64,3}, xi1::Float64, xi2::Float64, xi3::Vector{Float64}, yi::Vector{Float64})::Vector{Float64}
    """ 3d interpolation for vector of points where xi3 is monotone and search is not needed

    Args:

    prep (numpy.ndarray): information for remaining operations
    grid1 (numpy.ndarray): 1d grid
    grid2 (numpy.ndarray): 1d grid
    grid3 (numpy.ndarray): 1d grid
    value (numpy.ndarray): value array (3d)
    xi1 (double): input point
    xi2 (double): input point
    xi3 (numpy.ndarray): input vector
    yi (numpy.ndarray): output vector

    """

    return _interp_3d_only_last_vec(prep, grid1, grid2, grid3, value, xi1, xi2, xi3, yi, true, false)

end



#=================================================================================================

Solving the full model


=================================================================================================#

function solve(par)

    # Unpacking parameters
    β = par["β"]
    γ = par["γ"]
    a̲ = par["a̲"]
    κ = par["κ"]
    σ_z = par["σ_z"]
    ψ = par["ψ"]
    T = par["T"]
    ch = par["ch"]
    o  = par["o"]
    R = par["R"]
    ρ = par["ρ"]
    S = par["S"]
    l = par["l"]
    H = par["H"]
    w = par["w"]
    α = par["α"]
    gridsize_z = par["gridsize_z"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    𝒢_m_det = par["𝒢_m_det"]
    𝒢_a_det = par["𝒢_a_det"]
    𝒢_z = par["𝒢_z"]
    H   = par["H"]

    # Allocating variables for the solution
    H_Cstar =  [ ] # List containining Cstar for different levels of h
    H_𝒢_MEn = [ ]  # List containing (endogenous) cash-on-hand grids for different levels of h
    Cstar_det = zeros(T, gridsize_deterministic_m) # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    𝒢_M_det = zeros(T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

    # Loading auss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
    ====================================================================#

    # Step-1) Solving the final period across all skill levels
    cT_vec = solveT(par)  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
    𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
    Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

    println("Start of solving the model")
    println("0.0%")

    # Step-2) Now solving all other deterministic periods
    for t in T-1:-1:T-ch+2  # iterating over the last two retirement periods
      for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
        mTmrw = R*a # cash-on-hand tomorrow
        C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], mTmrw) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
        Cstar_det[t, ia+1] = o*(R*β*ψ[t+1]*(C_plus/o)^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲)^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
        𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
      end

    end

  #===================================================================
    Part-2:Stochastic, non-deterministic problem
      - Parents could still be alive and agents will be in the work force in the next period
      - Agents face income shocks and potentially bequest shocks, no mortality risk
  ====================================================================#

  ############################################################################################################################################################
  # 0 ) Loop over skill levels
  for (ih, h) in enumerate(H)

    """
    Allocating storage to vector
    (i) Policy function: for a given skill level h, Cstar is a function of:
                          - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                          - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                          - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                          - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0

    (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

    Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
    """
    Cstar_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)
    𝒢_MEn_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)

    ############################################################################################################################################################
    # 1) Loop over last period productivity levels
    for (iz, z) in enumerate(𝒢_z)
      # Gauss-Hermite draws
      ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
      ez_shock = vec(ez)  # S shock nodes
      
      
      ############################################################################################################################################################
      # 2) Loop backwards over time periods
      for t in T-ch+1:-1:1  # iterating over the working period of agent's life
        # with T = 6 and ch = 4 we have t = 3, 2, 1
        A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
        𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z

        ##########################################################################################################################################################
        # 3 ) Loop over parents cash-on
        for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
          Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
          ap = mp - Cparents  # savings of parents
          mp_plus = repeat([R*ap], S) # cash-on-hand tomorrow for parents
          b = mp_plus  # potential bequest

          ##########################################################################################################################################################
          # 4 ) Parents Dead or Alive?
          for φ in 1:2 # 1 means parents are alive and 2 means parents are dead
             #######################################################################################################################################################
              # 5 ) Loop over child savings
              for (ia, a) in enumerate(𝒢_a_h)
                m_plus = (w*h*l[t+1].*ez_shock .+ R*a)' .+ (b .* [zeros(S) ones(S)])' # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                
                if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                    if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4
                        C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                        Cstar_sto[t, iz, ia+1, φ, imp] = (R*β*ψ[t+1]*dot(ω , C_plus.^(-ρ)) ).^(-1/ρ)       # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                    else # t=2,1 (Age = 2,1)
                        # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                        # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                        # optimal consumption tomorrow if parents survive
                        imp_plus_min = binary_search(1, gridsize_deterministic_m,𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                        imp_plus_max = imp_plus_min + 1
                      
                        # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                        # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                        #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                        C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                        C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ])
                        weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                        C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                        # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                        # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                        C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2 , 1], Cstar_sto[t+1, iz, :, 2, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                        
                        # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                        # Calculation of consumption today given expected consumption tomorrow.
                        #=
                        Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                        =#
                        exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                        Cstar_sto[t, iz, ia+1, φ, imp] =  (R*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                    end
                
                else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                    if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                        C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                    else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                        C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2,1],Cstar_sto[t+1,iz,:,2,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                    end
                    Cstar_sto[t, iz, ia+1, φ, imp] = ( R*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ) 
                
                end

                𝒢_MEn_sto[t, iz,ia+1, φ , imp] = a + Cstar_sto[t, iz, ia+1, φ, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1

                
              end # loop over assets end


            
          end # loop over parents dead or alive end

          
        end # loop over parents cash-on-hand end

        
      end # loop over time periods end
      


    end # loop over last period productivity levels end

    # Appending the policy function and endogenous grid for cash-on-hand to the list for any given skill level h
    push!(H_Cstar, Cstar_sto)
    push!(H_𝒢_MEn, 𝒢_MEn_sto)
    println("$( (ih) * 100 / length(H) )%")
    
  end  # loop over skill levels end

  # Return (i and (ii)): policy function and deterministic grid for retirement periods
  #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
  println("Model is solved")
  return Cstar_det,𝒢_M_det,H_Cstar,H_𝒢_MEn  


end


function simMortality(N, ψ)
    """
    # This function simulates mortality for all individuals in a generation
    
    # Inputs: 
    N : Number of individuals in the generation
    ψ : Mortality rates for each period of life

    # Outputs:
    JustDead : 1 in the single period where the individual dies // 0 otherwise
    DOA : 0 when the individual is alive // 1 if the individual is dead
    """

    #mortal_matrix = [rand(Binomial(1, 1 - p)) for i in 1:N, p in ψ] # matrix of mortality shocks for each individual in each period of life
    ones_matrix = ones(N, length(ψ))
    prob_matrix = reshape(1 .- ψ, 1, :) .* ones_matrix
    mortal_matrix = [rand(Binomial(1, p)) for p in prob_matrix]
    JustDead = cumsum(cumsum(mortal_matrix, dims = 2), dims = 2)    
    JustDead[JustDead .> 1] .= 0  # if the individual is already dead in a previous period, then he/she cannot die again
    DOA = cumsum(cumsum(mortal_matrix, dims = 2), dims = 2)  
    DOA[DOA .> 1] .= 1 # if the individual is already dead in a previous period, then he/she is dead in all future periods
    return JustDead, DOA
    
end


function Moments(simM, simA, DOA, par)
    """
    # This function calculates the moments of the simulated data

    # Inputs:
    simM : Simulated market resources distribution
    simA : Simulated assets distribution
    DOA : Dead or alive indicator matrix for the simulated data (when dead 1 thereafter; when alive 0)
    par : Parameters

    # Outputs:
    gini
    P60P80 : P80 - P60 wealth share
    """
    r = par["r"]
    T = par["T"]
    # if calculating gini based on the wealth of the retirees
    #gini = f_gini(simM[r+1,:],100)

    # if calculating gini based on the wealth of the entire population
    simM_1 = vcat(simM[1:end-1,:]...)
    gini =  f_gini(simM_1,100)

    AOD = float.(DOA)
    AOD[AOD .== 1] .= NaN
    AOD[AOD .== 0] .= 1    # 1 if alive, NaN if dead

    ActualA = (simA[2:T+1, :])' .* AOD[: , 1:T]  

    simA_sort =  sort(ActualA[:])[.!isnan.(sort(ActualA[:]))]

    N_80 = Int(round(0.8 * length(simA_sort)))
    N_60 = Int(round(0.6 * length(simA_sort)))
    P60P80 = sum(simA_sort[N_60:N_80-1]) / sum(simA_sort)
    return  gini, P60P80

end

function Moments_1(simM, simA, DOA, model_params)
    """
    # This function calculates the moments of the simulated data

    # Inputs:
    simM : Simulated market resources distribution
    simA : Simulated assets distribution
    DOA : Dead or alive indicator matrix for the simulated data (when dead 1 thereafter; when alive 0)
    par : Parameters

    # Outputs:
    gini
    P60P80 : P80 - P60 wealth share
    """
    # r = model_params.r
    # T = model_params.T

    # Unpacking parameters
    # T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    # τ_l, τ_w, τ_b,  R_markov, pension, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params

    T, r, ch, o, δ, α_k, β, r_bar,A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, ρ_r, μ_r, σ_r, n_r, τ_k, 
    τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    # if calculating gini based on the wealth of the retirees
    #gini = f_gini(simM[r+1,:],100)

    # if calculating gini based on the wealth of the entire population
    simM_1 = vcat(simM[1:end-1,:]...)
    gini =  f_gini(simM_1,100)

    AOD = float.(DOA)
    AOD[AOD .== 1] .= NaN
    AOD[AOD .== 0] .= 1    # 1 if alive, NaN if dead

    ActualA = (simA[2:T+1, :])' .* AOD[: , 1:T]  

    simA_sort =  sort(ActualA[:])[.!isnan.(sort(ActualA[:]))]

    N_80 = Int(round(0.8 * length(simA_sort)))
    N_60 = Int(round(0.6 * length(simA_sort)))
    P60P80 = sum(simA_sort[N_60:N_80-1]) / sum(simA_sort)
    return  gini, P60P80

end

function find_steady_state(transition_matrix)
    n = size(transition_matrix, 1)
    # Subtract I and transpose the matrix to prepare for solving linear system
    A = transpose(transition_matrix - I)
    # Add a constraint for the probabilities to sum to 1
    A = vcat(A, ones(1, n))
    b = [zeros(n); 1]  # The last element is the sum of probabilities constraint
    # Solve the linear system
    return A \ b
end


function sim(𝒢_M_det, Cstar_det, H_𝒢_MEn, H_Cstar, par, N, b_iter)
    """
    Inputs:
    - par: parameters
    - Cstar_det: policy function for deterministic periods
    - 𝒢_M_det:  cash-on-hand grid for deterministic periods
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ, mₜᵖ and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    -  gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """

    # Unpacking parameters
    σ_eps = par["σ_eps"]  # For conditional distribution of income shocks
    σ_z = par["σ_z"]  # For unconditional distribution of income shocks
    α   = par["α"]
    ψ   = par["ψ"]
    T   = par["T"]
    r   = par["r"]
    ch  = par["ch"]
    R   = par["R"]
    l   = par["l"]
    H   = par["H"]
    w   = par["w"]
    q   = par["q"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    gridsize_z = par["gridsize_z"]
    P_markov   = par["P_markov"]
    𝒢_z        = par["𝒢_z"]

    println("Start of model simulation")
    println("0.0%")

    # Setting the seed
    Random.seed!(2022)

    # Allocating skill types to simulated agents/ each skill should be represented according to pop share par["q"]
    hi_children = [ ]
    for (ih, h) in enumerate(H) # loop over skills
        push!(hi_children, repeat([ih], floor(Int64, q[ih]*N))) # append the skill type to the list according to the population share
    end
    hi_children = vcat(hi_children...) # convert the list to a vector
    mc =  MarkovChain(P_markov,collect(1:length(H)) ) # create a markov chain method based on P_markov to be used later

    # PreAllocation
    N = length(hi_children) # number of simulated agents
    MPguess = zeros(T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings
    simZ  = zeros(T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of income

    simMean = zeros(b_iter, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter, 1) # storage for std simM at retirement/ store it to evaluate convergence

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation


    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    for j in 1:b_iter
        # Filling out the skill level of children
        h_children = zeros(N)
        hi_parents = hi_children # Initializing // Children will also become parents
        hi_children = [simulate(mc, 1, init=state)[1] for state in hi_parents]
        h_children = H[hi_children] # from index to explicit h value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = w.*simY[1,:] # Cash-on-hand at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:]) 
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            for (i, h) in enumerate(h_children)
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead)

                𝒢_MEn_sto = H_𝒢_MEn[hi_children[i]] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h
                Cstar_sto = H_Cstar[hi_children[i]] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h

                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp)
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_max],Cstar_sto[t,iz_max,:,φi,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents
                    simB[t, i] = JustDead[i,t+ch]*R*(mp - Cparents) # bequests of parents
                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                    
                end

            end # loop over children-parent relation end

            simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[j] = mean(simM[5,:]) # agents retire at the end of period 4. So, wealth distribution is market resources in period 5.
        simStd[j]  = std(simM[5,:])
        println("$( (j) * 100 / b_iter )%")

    end
    # totA = (simA[1:T+1,:].T*(1-DOA)[:,0:T]).sum() # Total Wealth of the living
    # totB = simB.sum()*R # Total bequest    
    # BtoA = totB/totA # Bequest-to-wealth ratio    

    println("Model is simulated")
    gini, P60P80 = Moments(simM, simA, DOA, par)
    println("Gini coefficient is $gini")
    println("P60P80 is $P60P80")

    return simY, simZ, simM, simC, simA, simMean, simStd, hi_children, DOA # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents
    
end



function solve_1(par)

    # Unpacking parameters
    β = par["β"]
    γ = par["γ"]
    a̲ = par["a̲"]
    κ = par["κ"]
    σ_z = par["σ_z"]
    ψ = par["ψ"]
    T = par["T"]
    ch = par["ch"]
    o  = par["o"]
    R_safe = par["r_bar"]
    R = par["r_het"]
    ρ = par["ρ"]
    S = par["S"]
    l = par["l"]
    H = par["H"]
    w = par["w"]
    α = par["α"]
    gridsize_z = par["gridsize_z"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    𝒢_m_det = par["𝒢_m_det"]
    𝒢_a_det = par["𝒢_a_det"]
    𝒢_z = par["𝒢_z"]
    H   = par["H"]

    # Allocating variables for the solution
    # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
    H_Cstar =  Array{Array{Float64, 5}, 2}(undef, length(R), length(H)) # Matrix containining Cstar for different levels of h and R
    H_𝒢_MEn =  Array{Array{Float64, 5}, 2}(undef, length(R), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
    
    
    Cstar_det = zeros(T, gridsize_deterministic_m)# # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    𝒢_M_det = zeros(T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

    # Loading Gauss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
    ====================================================================#

    # Step-1) Solving the final period across all skill levels
    cT_vec = solveT(par)  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
    𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
    Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

    println("Start of solving the model")
    println("0.0%")

    # Step-2) Now solving all other deterministic periods
    for t in T-1:-1:T-ch+2  # iterating over the last two retirement periods
      for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
        m_plus = R_safe*a # cash-on-hand tomorrow
        C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
        Cstar_det[t, ia+1] = o*(R_safe*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
        𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
      end

    end

  #===================================================================
    Part-2:Stochastic, non-deterministic problem
      - Parents could still be alive and agents will be in the work force in the next period
      - Agents face income shocks and potentially bequest shocks, no mortality risk
  ====================================================================#

  ############################################################################################################################################################
  # 0) Loop over the interest rate assigned to the agent
  for (ir, r) in enumerate(R)

    ############################################################################################################################################################
    # 1 ) Loop over skill levels
    for (ih, h) in enumerate(H)
      """
      Allocating storage to vector
      (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                            - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                            - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                            - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                            - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0

      (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

      Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
      """
      Cstar_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)
      𝒢_MEn_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)

      ############################################################################################################################################################
      # 2) Loop over last period productivity levels
      for (iz, z) in enumerate(𝒢_z)
        # Gauss-Hermite draws
        ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
        ez_shock = vec(ez)  # S shock nodes

        ############################################################################################################################################################
        # 3) Loop backwards over time periods
        for t in T-ch+1:-1:1  # iterating over the working period of agent's life
          # with T = 6 and ch = 4 we have t = 3, 2, 1
          A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
          𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant grid even though M_max_a_h changes with h and z
          
          ##########################################################################################################################################################
          # 5) Loop over parents cash-on
          for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
            Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
            ap = mp - Cparents  # savings of parents
            mp_plus = repeat([R_safe*ap], S) # cash-on-hand tomorrow for parents. Note R is state-specific!
            b = mp_plus  # potential bequest

            ##########################################################################################################################################################
            # 6) Parents Dead or Alive?
            for φ in 1:2 # 1 means parents are alive and 2 means parents are dead
              #######################################################################################################################################################
                # 7) Loop over child savings
                for (ia, a) in enumerate(𝒢_a_h)
                  m_plus = (w*h*l[t+1].*ez_shock .+ R[ir]*a)' .+ (b .* [zeros(S) ones(S)])' # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest

                  if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                    if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4
                      C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                      Cstar_sto[t, iz, ia+1, φ, imp] = (R[ir]*β*ψ[t+1]*dot(ω , C_plus.^(-ρ)) ).^(-1/ρ)       # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                    else # t=2,1 (Age = 2,1)
                      # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                      # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                      # optimal consumption tomorrow if parents survive
                      imp_plus_min = binary_search(1, gridsize_deterministic_m,𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                      imp_plus_max = imp_plus_min + 1
                    
                      # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                      # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                      #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                      C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                      C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ])
                      weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                      C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                      # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                      # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                      C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2 , 1], Cstar_sto[t+1, iz, :, 2, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                      
                      # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                      # Calculation of consumption today given expected consumption tomorrow.
                      #=
                      Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                      =#
                      exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                      Cstar_sto[t, iz, ia+1, φ, imp] =  (R[ir]*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                    end
                  
                  else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                    if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                      C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                    else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                      C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2,1],Cstar_sto[t+1,iz,:,2,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                    end
                    Cstar_sto[t, iz, ia+1, φ, imp] = ( R[ir]*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ) 
                  
                  end

                  𝒢_MEn_sto[t, iz,ia+1, φ , imp] = a + Cstar_sto[t, iz, ia+1, φ, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
  
                  
                end # loop over assets end
  
  
              
            end # loop over parents dead or alive end
  
            
          end # loop over parents cash-on-hand end


        end # loop over time periods end
        


      end # loop over last period productivity levels end

      # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
      H_Cstar[ir, ih] = Cstar_sto
      H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 

    end  # loop over skill levels end
    
    println("$( (ir) * 100 / length(R) )%")

  end # loop over interest rates end

  # Return (i and (ii)): policy function and deterministic grid for retirement periods
  #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
  println("Model is solved")
  return Cstar_det,𝒢_M_det,H_Cstar,H_𝒢_MEn  


end


function sim_1(𝒢_M_det, Cstar_det, H_𝒢_MEn, H_Cstar, par, N, b_iter)
    """
    Inputs:
    - par: parameters
    - Cstar_det: policy function for deterministic periods
    - 𝒢_M_det:  cash-on-hand grid for deterministic periods
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ, mₜᵖ and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    -  gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """

    # Unpacking parameters
    σ_eps = par["σ_eps"]  # For conditional distribution of income shocks
    σ_z = par["σ_z"]  # For unconditional distribution of income shocks
    α   = par["α"]
    ψ   = par["ψ"]
    T   = par["T"]
    r   = par["r"]
    ch  = par["ch"]
    R_safe   = par["R"]
    R   = par["R_het"]
    l   = par["l"]
    H   = par["H"]
    w   = par["w"]
    q   = par["q"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    gridsize_z = par["gridsize_z"]
    P_markov   = par["P_markov"]
    R_markov = par["R_markov"]
    𝒢_z        = par["𝒢_z"]

    println("Start of model simulation")
    println("0.0%")

    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ih, h) in enumerate(H) # loop over skills
        for (ir, r) in enumerate(G) 
            push!(hi_ri_children, repeat([(ih, ir)], floor(Int64, q[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H)) ) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(R)) ) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings
    simZ  = zeros(T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of income

    simMean = zeros(b_iter, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter, 1) # storage for std simM at retirement/ store it to evaluate convergence

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation


    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    for j in 1:b_iter
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov Matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [ (simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]


        ri_children = [item[1] for item in hi_ri_children] # rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # skill level of children
        
        h_children = H[hi_children] # from index to explicit h value
        r_children = R[ri_children] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = w.*simY[1,:] # Cash-on-hand at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:]) 
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            for (i, h) in enumerate(h_children)
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead)

                # Selecting state specific (H = h, R = r) policy function and endogenous grid
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the guess of the parent of i from the previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_max],Cstar_sto[t,iz_max,:,φi,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    simB[t, i] = JustDead[i,t+ch]*R_safe*(mp - Cparents) # bequests of parents. After retirement, everyone earns the safe rate of return
                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                simM[t+1,i] =  w*simY[t+1,i] + r_children[i]*(simM[t,i] - simC[t,i]) + simB[t,i] 

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[j] = mean(simM[5,:]) # agents retire at the end of period 4. So, wealth distribution is market resources in period 5.
        simStd[j]  = std(simM[5,:])
        println("$( (j) * 100 / b_iter )%")

    end
    # totA = (simA[1:T+1,:].T*(1-DOA)[:,0:T]).sum() # Total Wealth of the living
    # totB = simB.sum()*R # Total bequest    
    # BtoA = totB/totA # Bequest-to-wealth ratio    

    println("Model is simulated")
    gini, P60P80 = Moments(simM, simA, DOA, par)
    println("Gini coefficient is $gini")
    println("P60P80 is $P60P80")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    return simY, simZ, simM, simC, simA, simMean, simStd, hi_children, ri_children, DOA # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

    
end


function plots_s(par, simC, simM, simA, simMean, simStd, hi_children, ri_children, ror = true, savefig = false)
    default(dpi=800)
    saveto = "plots/simulations/"
    r = par["r"]
    M_max = par["M_max"]

    # consumption by skill level
    Ch1 = mean(simC[:,hi_children .== 1], dims = 2)
    Ch2 = mean(simC[:,hi_children .== 2], dims = 2)
    Ch3 = mean(simC[:,hi_children .== 3], dims = 2)
    Ch4 = mean(simC[:,hi_children .== 4], dims = 2)
    Ch5 = mean(simC[:,hi_children .== 5], dims = 2)
    x   = collect(1:1:6)

    p1 = Plots.plot(x, [Ch1 Ch2 Ch3 Ch4 Ch5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Consumption", title = "Consumption by skill level", legend = :topleft, legendfontsize = 5)

    # consumption by people with different rate of returns
    if ror
        Cr1 = mean(simC[:,ri_children .== 1], dims = 2)
        Cr2 = mean(simC[:,ri_children .== 2], dims = 2)
        Cr3 = mean(simC[:,ri_children .== 3], dims = 2)
        Cr4 = mean(simC[:,ri_children .== 4], dims = 2)
        Cr5 = mean(simC[:,ri_children .== 5], dims = 2)
        x   = collect(1:1:6)

        p2 = Plots.plot(x, [Cr1 Cr2 Cr3 Cr4 Cr5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Consumption", title = "Consumption by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Cash-on-hand by skill level
    Mh1 = mean(simM[:,hi_children .== 1], dims = 2)
    Mh2 = mean(simM[:,hi_children .== 2], dims = 2)
    Mh3 = mean(simM[:,hi_children .== 3], dims = 2)
    Mh4 = mean(simM[:,hi_children .== 4], dims = 2)
    Mh5 = mean(simM[:,hi_children .== 5], dims = 2)
    x1   = collect(1:1:7)

    p3 = Plots.plot(x1, [Mh1 Mh2 Mh3 Mh4 Mh5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Cash-on-hand", title = "Cash-on-hand by skill level", legend = :topleft, legendfontsize = 5)

    # Cash-on-hand by people with different rate of returns
    if ror
        Mr1 = mean(simM[:,ri_children .== 1], dims = 2)
        Mr2 = mean(simM[:,ri_children .== 2], dims = 2)
        Mr3 = mean(simM[:,ri_children .== 3], dims = 2)
        Mr4 = mean(simM[:,ri_children .== 4], dims = 2)
        Mr5 = mean(simM[:,ri_children .== 5], dims = 2)
        x1   = collect(1:1:7)

        p4 = Plots.plot(x1, [Mr1 Mr2 Mr3 Mr4 Mr5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Cash-on-hand", title = "Cash-on-hand by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Assets by skill level
    Ah1 = mean(simA[:,hi_children .== 1], dims = 2)
    Ah2 = mean(simA[:,hi_children .== 2], dims = 2)
    Ah3 = mean(simA[:,hi_children .== 3], dims = 2)
    Ah4 = mean(simA[:,hi_children .== 4], dims = 2)
    Ah5 = mean(simA[:,hi_children .== 5], dims = 2)
    x2   = collect(0:1:6)
    p5 = Plots.plot(x2, [Ah1 Ah2 Ah3 Ah4 Ah5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Assets", title = "Assets by skill level", legend = :topleft, legendfontsize = 5)

    # Assets by people with different rate of returns
    if ror
        Ar1 = mean(simA[:,ri_children .== 1], dims = 2)
        Ar2 = mean(simA[:,ri_children .== 2], dims = 2)
        Ar3 = mean(simA[:,ri_children .== 3], dims = 2)
        Ar4 = mean(simA[:,ri_children .== 4], dims = 2)
        Ar5 = mean(simA[:,ri_children .== 5], dims = 2)
        x2   = collect(0:1:6)
        p6 = Plots.plot(x2, [Ar1 Ar2 Ar3 Ar4 Ar5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Assets", title = "Assets by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Wealth distribution at retirement with bins = 100
    p7 = Plots.histogram(simM[r+1,:], bins = 500, seriestype = :histogram,  xlabel = "Wealth", ylabel = "Frequency", title = "Wealth distribution", xlims = (0, M_max), label = "")


    # Convergence of mean cash-on-hand at retirement
    p8 = Plots.plot(simMean, label = "", xlabel = "Iteration", ylabel = "Mean cash-on-hand", title = "Convergence of mean cash-on-hand")

    # Convergence of std cash-on-hand at retirement
    p9 = Plots.plot(simStd, label = "", xlabel = "Iteration", ylabel = "Std cash-on-hand", title = "Convergence of std cash-on-hand")


    # Saving plots
    if savefig 
        Plots.savefig(p1, "Draft_1_Ashish/latex-slides/p1.png")
        if ror
            Plots.savefig(p2, "Draft_1_Ashish/latex-slides/p2.png")
            Plots.savefig(p4, "Draft_1_Ashish/latex-slides/p4.png")
            Plots.savefig(p6, "Draft_1_Ashish/latex-slides/p6.png")
        end
        Plots.savefig(p3, "Draft_1_Ashish/latex-slides/p3.png")
        Plots.savefig(p5, "Draft_1_Ashish/latex-slides/p5.png")
        Plots.savefig(p7, "Draft_1_Ashish/latex-slides/p7.png")
        Plots.savefig(p8, "Draft_1_Ashish/latex-slides/p8.png")
        Plots.savefig(p9, "Draft_1_Ashish/latex-slides/p9.png")
    end
    
    # Showing plots
    display(p1)
    if ror
        display(p2)
        display(p4)
        display(p6)
    end
    display(p3)
    display(p5)
    display(p7)
    display(p8)
    display(p9)
end




function plots_s1(model_params, simC, simM, simA, simMean, simStd, hi_children, ri_children, ror = true, savefig = false)
    default(dpi=800)
    saveto = "Draft_1_Ashish/Second_year_Presentation/"
    # r = model_params.r
    # M_max = model_params.M_max

    # T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k, τ_l, τ_w, τ_b,
    # R_markov, pension, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, 
    M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    # consumption by skill level
    Ch1 = mean(simC[:,hi_children .== 1], dims = 2)
    Ch2 = mean(simC[:,hi_children .== 2], dims = 2)
    Ch3 = mean(simC[:,hi_children .== 3], dims = 2)
    Ch4 = mean(simC[:,hi_children .== 4], dims = 2)
    Ch5 = mean(simC[:,hi_children .== 5], dims = 2)
    x   = collect(1:1:6)

    p1 = Plots.plot(x, [Ch1 Ch2 Ch3 Ch4 Ch5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Consumption", title = "Consumption by skill level", legend = :topleft, legendfontsize = 5)

    # consumption by people with different rate of returns
    if ror
        Cr1 = mean(simC[:,ri_children .== 1], dims = 2)
        Cr2 = mean(simC[:,ri_children .== 2], dims = 2)
        Cr3 = mean(simC[:,ri_children .== 3], dims = 2)
        Cr4 = mean(simC[:,ri_children .== 4], dims = 2)
        Cr5 = mean(simC[:,ri_children .== 5], dims = 2)
        x   = collect(1:1:6)

        p2 = Plots.plot(x, [Cr1 Cr2 Cr3 Cr4 Cr5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Consumption", title = "Consumption by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Cash-on-hand by skill level
    Mh1 = mean(simM[:,hi_children .== 1], dims = 2)
    Mh2 = mean(simM[:,hi_children .== 2], dims = 2)
    Mh3 = mean(simM[:,hi_children .== 3], dims = 2)
    Mh4 = mean(simM[:,hi_children .== 4], dims = 2)
    Mh5 = mean(simM[:,hi_children .== 5], dims = 2)
    x1   = collect(1:1:7)

    p3 = Plots.plot(x1, [Mh1 Mh2 Mh3 Mh4 Mh5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Cash-on-hand", title = "Cash-on-hand by skill level", legend = :topleft, legendfontsize = 5)

    # Cash-on-hand by people with different rate of returns
    if ror
        Mr1 = mean(simM[:,ri_children .== 1], dims = 2)
        Mr2 = mean(simM[:,ri_children .== 2], dims = 2)
        Mr3 = mean(simM[:,ri_children .== 3], dims = 2)
        Mr4 = mean(simM[:,ri_children .== 4], dims = 2)
        Mr5 = mean(simM[:,ri_children .== 5], dims = 2)
        x1   = collect(1:1:7)

        p4 = Plots.plot(x1, [Mr1 Mr2 Mr3 Mr4 Mr5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Cash-on-hand", title = "Cash-on-hand by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Assets by skill level
    Ah1 = mean(simA[:,hi_children .== 1], dims = 2)
    Ah2 = mean(simA[:,hi_children .== 2], dims = 2)
    Ah3 = mean(simA[:,hi_children .== 3], dims = 2)
    Ah4 = mean(simA[:,hi_children .== 4], dims = 2)
    Ah5 = mean(simA[:,hi_children .== 5], dims = 2)
    x2   = collect(0:1:6)
    p5 = Plots.plot(x2, [Ah1 Ah2 Ah3 Ah4 Ah5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Assets", title = "Assets by skill level", legend = :topleft, legendfontsize = 5)

    # Assets by people with different rate of returns
    if ror
        Ar1 = mean(simA[:,ri_children .== 1], dims = 2)
        Ar2 = mean(simA[:,ri_children .== 2], dims = 2)
        Ar3 = mean(simA[:,ri_children .== 3], dims = 2)
        Ar4 = mean(simA[:,ri_children .== 4], dims = 2)
        Ar5 = mean(simA[:,ri_children .== 5], dims = 2)
        x2   = collect(0:1:6)
        p6 = Plots.plot(x2, [Ar1 Ar2 Ar3 Ar4 Ar5], label = ["Low" "Medium" "High" "Very High" "Top"], xlabel = "Age", ylabel = "Assets", title = "Assets by rate of return", legend = :topleft, legendfontsize = 5)
    end

    # Wealth distribution at retirement with bins = 100
    p7 = Plots.histogram(simM[r+1,:], bins = 500, seriestype = :histogram,  xlabel = "Wealth", ylabel = "Frequency", title = "Wealth distribution", xlims = (0, M_max), label = "")


    # Convergence of mean cash-on-hand at retirement
    p8 = Plots.plot(simMean, label = "", xlabel = "Iteration", ylabel = "Mean cash-on-hand", title = "Convergence of mean cash-on-hand")

    # Convergence of std cash-on-hand at retirement
    p9 = Plots.plot(simStd, label = "", xlabel = "Iteration", ylabel = "Std cash-on-hand", title = "Convergence of std cash-on-hand")


    # Saving plots
    if savefig 
        Plots.savefig(p1, "Draft_1_Ashish/Second_year_Presentation/p1.png")
        if ror
            Plots.savefig(p2, "Draft_1_Ashish/Second_year_Presentation/p2.png")
            Plots.savefig(p4, "Draft_1_Ashish/latex-slides/p4.png")
            Plots.savefig(p6, "Draft_1_Ashish/latex-slides/p6.png")
        end
        Plots.savefig(p3, "Draft_1_Ashish/Second_year_Presentation/p3.png")
        Plots.savefig(p5, "Draft_1_Ashish/Second_year_Presentation/p5.png")
        Plots.savefig(p7, "Draft_1_Ashish/Second_year_Presentation/p7.png")
        Plots.savefig(p8, "Draft_1_Ashish/Second_year_Presentation/p8.png")
        Plots.savefig(p9, "Draft_1_Ashish/Second_year_Presentation/p9.png")
    end
    
    # Showing plots
    display(p1)
    if ror
        display(p2)
        display(p4)
        display(p6)
    end
    display(p3)
    display(p5)
    display(p7)
    display(p8)
    display(p9)
end

#=
`solve_2:` Added $\tau_k$ and introduced efficiency units of capital. Agent i supplies  
$r_{i}\bar{r}a_{i}$ amount of efficient units of capital where $r_{i}$ is persistent individual specific interest rate, 
and $\bar{r}$ is the market rate of interest, and $a_i$ is the raw units of capital supplied by agent i. 
=#

function solve_2(par)
  
    # Unpacking parameters
    β = par["β"]
    γ = par["γ"]
    a̲ = par["a̲"]
    κ = par["κ"]
    σ_z = par["σ_z"]
    ψ = par["ψ"]
    T = par["T"]
    ch = par["ch"]
    o  = par["o"]
    r_bar = par["r_bar"] # equilibrium rate of return (decided in general equilibrium)
    r_het = par["r_het"] # rᵢ : heterogeneous interest rate assigned to the agent. This will scale the capital to efficiency units of capital
    τ_k = par["τ_k"]
    ρ = par["ρ"]
    S = par["S"]
    l = par["l"]
    H = par["H"]
    w = par["w"]
    α = par["α"]
    gridsize_z = par["gridsize_z"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    𝒢_m_det = par["𝒢_m_det"]
    𝒢_a_det = par["𝒢_a_det"]
    𝒢_z = par["𝒢_z"]
    H   = par["H"]

    # Allocating variables for the solution
    # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
    H_Cstar =  Array{Array{Float64, 5}, 2}(undef, length(r_het), length(H)) # Matrix containining Cstar for different levels of h and R
    H_𝒢_MEn =  Array{Array{Float64, 5}, 2}(undef, length(r_het), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
    
    
    Cstar_det = zeros(T, gridsize_deterministic_m)# # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    𝒢_M_det = zeros(T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

    # Loading Gauss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
    ====================================================================#

    # Step-1) Solving the final period across all skill levels
    cT_vec = solveT(par)  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
    𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
    Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

    println("Start of solving the model")
    println("0.0%")

    # Step-2) Now solving all other deterministic periods
    #=
    Assumption: Once agent retires, it only earns r̄ as rate of interest on capital. It ceases to provide, efficient units of capital to the economy.
                This is a simplifying assumption coz otherwise the policy function of retirees will depend on their idiosyncratic rate of return which is fed to the stochastic period, so another state variable to keep track of. 
                This can be relaxed and in subsequent iterations, it will be relaxed.
    =#
    for t in T-1:-1:T-ch+2
        # iterating over the last two retirement periods
        for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
            m_plus = (1 + (1 - τ_k)*r_bar)*a # cash-on-hand tomorrow after adjusting for the interest rate and capital income tax
            C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
            Cstar_det[t, ia+1] = o*((1 + (1 - τ_k)*r_bar)*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
            𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
        end

    end
    

    #===================================================================
        Part-2:Stochastic, non-deterministic problem
        - Parents could still be alive and agents will be in the work force in the next period
        - Agents face income shocks and potentially bequest shocks, no mortality risk
    ====================================================================#

    ############################################################################################################################################################
    # 0) Loop over the interest rate assigned to the agent
    for (ir, r) in enumerate(r_het)
        
        ############################################################################################################################################################
        # 1 ) Loop over skill levels
        for (ih, h) in enumerate(H)
            """
            Allocating storage to vector
            (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                                    - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                                    - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                                    - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                                    - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0

            (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

            Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
            """
            Cstar_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)
            𝒢_MEn_sto = zeros(T, gridsize_z, gridsize_m, 2, gridsize_deterministic_m)

            ############################################################################################################################################################
            # 2) Loop over last period productivity levels
            for (iz, z) in enumerate(𝒢_z)
                # Gauss-Hermite draws
                ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
                ez_shock = vec(ez)  # S shock nodes

                ############################################################################################################################################################
                # 3) Loop backwards over time periods
                for t in T-ch+1:-1:1  # iterating over the working period of agent's life

                    # with T = 6 and ch = 4 we have t = 3, 2, 1
                    A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
                    𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z
                    
                    ##########################################################################################################################################################
                    # 5) Loop over parents cash-on
                    for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
                        Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
                        ap = mp - Cparents  # savings of parents
                        mp_plus = repeat([(1 + (1 - τ_k)*r_bar)*ap], S) # cash-on-hand tomorrow for parents. Note once retired, agents earn r_bar on their savings. The idiosyncratic component disappears.
                        b = mp_plus  # potential bequest

                        ##########################################################################################################################################################
                        # 6) Parents Dead or Alive?
                        for φ in 1:2 # 1 means parents are alive and 2 means parents are dead

                            #######################################################################################################################################################
                                # 7) Loop over child savings
                            for (ia, a) in enumerate(𝒢_a_h)
                                # Note: rᵢaᵢ is the effective units of capital supplied by agents, i.e. the capital in efficiency units
                                m_plus = (w*h*l[t+1].*ez_shock .+ (1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*a)' .+ (b .* [zeros(S) ones(S)])' # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest

                                if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                                    if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4

                                        C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                                        # Note: (1 + (1 - τ_k)*(r_het[ir]*r_bar)) = R in the sense of a normal Euler equation
                                        Cstar_sto[t, iz, ia+1, φ, imp] = ( (1 .+ (1 .- τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                    else # t=2,1 (Age = 2,1)
                                        # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                                        # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                                        # optimal consumption tomorrow if parents survive
                                        imp_plus_min = binary_search(1, gridsize_deterministic_m,𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                                        imp_plus_max = imp_plus_min + 1
                                    
                                        # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                                        # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                                        #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                                        C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                                        C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_max], m_plus[1,: ])
                                        weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                                        C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                                        # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                                        # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                                        C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2 , 1], Cstar_sto[t+1, iz, :, 2, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                                        
                                        # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                                        # Calculation of consumption today given expected consumption tomorrow.
                                        #=
                                        Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                                        =#
                                        exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                                        Cstar_sto[t, iz, ia+1, φ, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                    end
                                
                                else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                                    if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                                        C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                                    else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                                        C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2,1],Cstar_sto[t+1,iz,:,2,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                                    end
                                    Cstar_sto[t, iz, ia+1, φ, imp] = ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ) 
                                
                                end

                                𝒢_MEn_sto[t, iz,ia+1, φ , imp] = a + Cstar_sto[t, iz, ia+1, φ, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
            
                            
                            end # loop over assets end
        
        
                    
                        end # loop over parents dead or alive end
        
                    
                    end # loop over parents cash-on-hand end


                end # loop over time periods end
                


            end # loop over last period productivity levels end

            # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
            H_Cstar[ir, ih] = Cstar_sto
            H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 

        end  # loop over skill levels end
        
        #println("$( (ir) * 100 / length(r_het) )%")

    end # loop over interest rates end

    # Return (i and (ii)): policy function and deterministic grid for retirement periods
    #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
    println("Model is solved")
    return Cstar_det,𝒢_M_det,H_Cstar,H_𝒢_MEn  

end

#=
Simulation to the modified solve function
=#

function sim_2(𝒢_M_det, Cstar_det, H_𝒢_MEn, H_Cstar, par, N, b_iter, toler)
    """
    Inputs:
    - par: parameters
    - Cstar_det: policy function for deterministic periods
    - 𝒢_M_det:  cash-on-hand grid for deterministic periods
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ, mₜᵖ and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution
    - toler: tolerance level for convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    - gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """

    # Unpacking parameters
    σ_eps = par["σ_eps"]  # For conditional distribution of income shocks
    σ_z = par["σ_z"]  # For unconditional distribution of income shocks
    α   = par["α"]
    ψ   = par["ψ"]
    T   = par["T"]
    r   = par["r"]
    ch  = par["ch"]
    r_bar   = par["r_bar"]
    r_het   = par["r_het"]
    τ_k     = par["τ_k"]
    l   = par["l"]
    H   = par["H"]
    w   = par["w"]
    q   = par["q"]
    q_r = par["q_r"]
    gridsize_m = par["gridsize_m"]
    gridsize_deterministic_m = par["gridsize_deterministic_m"]
    gridsize_z = par["gridsize_z"]
    P_markov   = par["P_markov"]
    R_markov = par["R_markov"]
    𝒢_z        = par["𝒢_z"]

    

    println("Start of model simulation")
    println("0.0%")

    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ir, r) in enumerate(r_het) # loop over skills
        for (ih, h) in enumerate(H) 
            push!(hi_ri_children, repeat([(ir, ih)], floor(Int64, q_r[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H))) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(r_het))) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings
    simZ  = zeros(T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of income

    simMean = zeros(b_iter+1, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter+1, 1) # storage for std simM at retirement/ store it to evaluate convergence

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation

    temp = 0 # keeping track of the no.of iterations
    has_converged = false # boolean to check convergence
    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    while temp < b_iter && !has_converged
        
        temp += 1  # rolling over the no.of iterations
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [(simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]


        ri_children = [item[1] for item in hi_ri_children] # index of rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # index of skill level of children
        
        h_children = H[hi_children] # from index to explicit h value
        r_children = r_het[ri_children] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = w.*simY[1,:] # Cash-on-hand at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:]) 
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            for (i, h) in enumerate(h_children)
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead)

                # Selecting state specific (H = h, R = r) policy function and endogenous grid
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the guess of the parent of i from the previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_min],Cstar_sto[t,iz_min,:,φi,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_min],Cstar_sto[t,iz_max,:,φi,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,ip_max],Cstar_sto[t,iz_min,:,φi,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,ip_max],Cstar_sto[t,iz_max,:,φi,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    simB[t, i] = JustDead[i,t+ch]*(1 + (1 - τ_k)*r_bar)*(mp - Cparents) # bequests of parents. After retirement, everyone earns the market rate of return.
                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                simM[t+1,i] =  w*simY[t+1,i] + (1 + (1 - τ_k)*(r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i] 

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[temp+1] = mean(MPguess)  # mean of the joint distribution of age and wealth
        simStd[temp+1]  = std(MPguess) # std of the joint distribution of age and wealth

        # Check convergence in the wealth distribution
        if abs(simMean[temp+1] - simMean[temp]) < toler && abs(simStd[temp+1] - simStd[temp]) < toler
            has_converged = true
            println("Convergence in the wealth distribution is achieved after $temp iterations")
        end
        
        #println("$( (temp) * 100 / b_iter )%")

    end # loop over iterations to check convergence in the wealth distribution end
    # Total Wealth of the living
    totA = sum((simA[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # Total bequest
    totB = sum(simB) * (1 + r_bar)
    # Bequest-to-wealth ratio
    BtoA = totB / totA

    println("Model is simulated")
    gini, P60P80 = Moments(simM, simA, DOA, par)
    println("Gini coefficient is $gini")
    println("P60P80 is $P60P80")
    println("BtoA is $BtoA")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    r_children = r_het[ri_children]  # from index to explicit r value

    # Calculating the mean of the rate of return of agents after convergence
    r_mean = mean(r_children .* r_bar)
    r_std  = std(r_children .* r_bar)

    return simY, simZ, simM, simC, simA, BtoA, simMean, simStd, hi_children, ri_children, DOA, r_mean, r_std # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

end


#=
Algorithm to find the general equilibrium r and w
=#

# Wrapping the process of finding general equilibrium r and w in a function

function general_equilib_r(par, k_start, niter, biter)
    """
    Inputs: 
    par: dictionary of parameters
    k_start: initial guess for the capital-labor ratio
    niter: number of iterations to find the general equilibrium r
    iterations over simulated generations in order for the wealth distribution to converge

    Output:
    k_l_iter: the general equilibrium capital-labor ratio
    r: the general equilibrium interest rate
    w: the general equilibrium wage rate
    """
    k_l_start = k_start

    x = [] # storage for x-values of iteration points
    y = [] # storage for y-values of iteration points
    push!(x, [k_l_start])
    push!(y, [k_l_start])
    r_mean = 0
    r_std = 0

    k_l_iter = k_l_start
    has_converged = false
    iter = 0

    while iter < niter && !has_converged
    
        iter += 1
        par["r_bar"] = par["α_k"]*(k_l_iter)^(par["α_k"]-1) - par["δ"]
        par["w"] = (1-par["α_k"])*(k_l_iter)^par["α_k"]
    
        # Step-1: Solve the model
        Cstar_det,𝒢_M_det,H_Cstar,H_𝒢_MEn = solve_2(par)
    
        # Step-2: Simulate the model
        N = 100000    # number of simulated agents
        b_iter = biter   # iterations over simulated generations in order for the wealth distribution to converge
        tol = 0.0002  # tolerance level for convergence of the wealth distribution
        simY,simZ,simM,simC,simA,BtoA,simMean,simStd,hi_children, ri_children ,DOA, r_m, r_s = sim_2(𝒢_M_det,Cstar_det,H_𝒢_MEn,H_Cstar,par,N,b_iter, tol);
    
        # Calculating model-implied capital-labor ratio
        k_l_iter_plus = sum(simA)/sum(simY)
        push!(x, [k_l_iter])  # store x-value
        push!(y, [k_l_iter_plus]) # store y-value
    
        println("Iteration: ", iter, " k_l_iter: ", k_l_iter, " k_l_iter_plus: ", k_l_iter_plus)
    
        # Step-3: Check for convergence
        if abs(k_l_iter_plus - k_l_iter) < 1e-3
            has_converged = true
            r_mean = r_m
            r_std = r_s
        end
    
        k_l_iter = k_l_iter_plus
        
    end
    # println(log_file, "Convergence achieved after ", iter, " iterations")
    # flush(log_file)
    # #println("Equilibrium k_l ratio: ", k_l_iter)
    # println(log_file, "Equilibrium r: ", par["r_bar"])
    # flush(log_file)
    # println(log_file, "Equilibrium w: ", par["w"])
    # flush(log_file)
    # println(log_file, "Equilibrium r_mean: ", r_mean)
    # flush(log_file)
    # println(log_file, "Equilibrium r_std: ", r_std)
    # flush(log_file)

    println("Convergence achieved after ", iter, " iterations")
    println("Equilibrium k_l ratio: ", k_l_iter)
    println("Equilibrium r: ", par["r_bar"])
    println("Equilibrium w: ", par["w"])
    println("Equilibrium r_mean: ", r_mean)
    println("Equilibrium r_std: ", r_std)


    
    return k_l_iter, par["r_bar"], par["w"], r_mean, r_std
    
end


function objective_2(x, y)
    """
    Objective function for the calibration of the model

    Input:
    θ: vector of parameters
    θ[1]: γ - risk aversion on bequest motives
    θ[2]: r_5 - highest interest rate in the r_het vector
    targets: vector of targets
    targets[1]: r_mean = 0.0306 - taken from Benhabib et al. (2019) Table 4
    targets[2]: r_std = 0.0269 - taken from Benhabib et al. (2019) Table 4
    par: dictionary of parameters

    Output:
    Loss: scalar value of the loss function
    """
    


    global k_array
    global temp
    targets = [0.0306, 0.0269]
    X = [0.0011, 0.0094, 0.0258, 0.0560, 0.0841] 
    
    par["γ"] = x
    r_5 = y
    r_4 = X[4]*r_5/X[5]
    r_3 = X[3]*r_4/X[4]
    r_2 = X[2]*r_3/X[3]
    r_1 = X[1]*r_2/X[2]
    par["r_het"] = [r_1, r_2, r_3, r_4, r_5]
    println(log_file, "r_5 guess: ", r_5)
    flush(log_file)
    println(log_file, "γ guess: ", par["γ"])
    flush(log_file)
    println(log_file, "Optimization Iteration #: ", temp)
    flush(log_file)
    target_1 = targets[1] # actual r_mean should match r_mean from data which is Eᵢ[r̄rᵢ]
    target_2 = targets[2] # actual r_std should match r_std from data which is std(r̄rᵢ)

    # Given the above parameters solving for general equilibrium- solving and simulating the model
    k_l_start = k_array[temp]  # if iter = 0 then k_l_start = 0.5 else k_l_start = k_l_iter from the previous iteration
    niter = 10
    biter = 10
    k_l_equib, r_star, w_star, r_mean, r_std = general_equilib_r(par, k_l_start, niter, biter)

    push!(k_array, k_l_equib)
    println(log_file ,"Updated k_l_equib: ", k_array[temp+1])

    moment_1 = r_mean
    moment_2 = r_std

    W = [1 0; 0 1] # Identity as weight matrix
    L = [(moment_1 - target_1) / target_1, (moment_2 - target_2) / target_2]

    # Calculate the Loss
    Loss = transpose(L)*W*L

    println(log_file, "Loss from the objective function: ", Loss)
    flush(log_file)
    temp += 1

    return Loss
end



function objective_k(x)
    """
    Objective function for the calibration of the model

    Input:
    θ: vector of parameters
    θ: r_5 - highest interest rate in the r_het vector
    targets: vector of targets
    targets[1]: r_mean = 0.0306 - taken from Benhabib et al. (2019) Table 4
    targets[2]: r_std = 0.0269 - taken from Benhabib et al. (2019) Table 4
    par: dictionary of parameters

    Output:
    Loss: scalar value of the loss function
    """
    global k_array
    global temp
    targets = [0.0306, 0.0269]
    X = [0.0011, 0.0094, 0.0258, 0.0560, 0.0841] 
    
    r_5 = x
    r_4 = X[4]*r_5/X[5]
    r_3 = X[3]*r_4/X[4]
    r_2 = X[2]*r_3/X[3]
    r_1 = X[1]*r_2/X[2]
    par["r_het"] = [r_1, r_2, r_3, r_4, r_5]
    #println("γ guess: ", par["γ"])
    println(log_file, "r_5 guess: ", r_5)
    flush(log_file)
    println(log_file, "Optimization Iteration #: ", temp)
    flush(log_file)

    target_1 = targets[1] # actual r_mean should match r_mean from data which is Eᵢ[r̄rᵢ]
    target_2 = targets[2] # actual r_std should match r_std from data which is std(r̄rᵢ)

    # Given the above parameters solving for general equilibrium- solving and simulating the model
    k_l_start = k_array[temp]  # if iter = 0 then k_l_start = 0.5 else k_l_start = k_l_iter from the previous iteration
    niter = 10
    biter = 10
    k_l_equib, r_star, w_star, r_mean, r_std = general_equilib_r(par, k_l_start, niter, biter)

    push!(k_array, k_l_equib)
    println(log_file, "Updated k_l_equib: ", k_array[temp+1])
    flush(log_file)

    moment_1 = r_mean
    #moment_2 = r_std

    #W = [1 0; 0 1] # Identity as weight matrix
    #L = [(moment_1 - target_1) / target_1, (moment_2 - target_2) / target_2]

    # Calculate the Loss
    Loss = ((moment_1 - target_1)/target_1)^2

    println(log_file, "Loss from the objective function: ", Loss)
    flush(log_file)
    temp += 1

    return Loss

end

" Solver after parallelizing"

function solve_3(model_params)
# function solve_3(par)

    """
    Addition to solve_2: - Introducing pension system in before retirement periods
                         - Therefore policy function and endogenous grid for cash-on-hand for deterministic periods are also updated 
                           (now they are permanent-type specific and return specific)
                         - Also, the policy function and endogenous grid for cash-on-hand for stochastic periods are also updated 
                           (since parents permanent type and return type enter as state variables in the kids problem to compute bequests)
    """
  
    # Unpacking parameters
    β = model_params.β
    γ = model_params.γ
    a̲ = model_params.a̲
    κ = model_params.κ
    σ_z = model_params.σ_z
    ψ = model_params.ψ
    T = model_params.T
    ch = model_params.ch
    o  = model_params.o
    r_bar = model_params.r_bar
    r_het = model_params.r_het
    τ_k = model_params.τ_k
    ρ = model_params.ρ
    S = model_params.S
    l = model_params.l
    H = model_params.H
    w = model_params.w
    α = model_params.α
    gridsize_z = model_params.gridsize_z
    gridsize_m = model_params.gridsize_m
    gridsize_deterministic_m = model_params.gridsize_deterministic_m
    𝒢_m_det = model_params.𝒢_m_det
    𝒢_a_det = model_params.𝒢_a_det
    𝒢_z = model_params.𝒢_z
    pen = model_params.pension


    # Unpacking parameters
    # β = par["β"]
    # γ = par["γ"]
    # a̲ = par["a̲"]
    # κ = par["κ"]
    # σ_z = par["σ_z"]
    # ψ = par["ψ"]
    # T = par["T"]
    # ch = par["ch"]
    # o  = par["o"]
    # r_bar = par["r_bar"] # equilibrium rate of return (decided in general equilibrium)
    # r_het = par["r_het"] # rᵢ : heterogeneous interest rate assigned to the agent. This will scale the capital to efficiency units of capital
    # τ_k = par["τ_k"]
    # ρ = par["ρ"]
    # S = par["S"]
    # l = par["l"]
    # H = par["H"]
    # w = par["w"]
    # α = par["α"]
    # gridsize_z = par["gridsize_z"]
    # gridsize_m = par["gridsize_m"]
    # gridsize_deterministic_m = par["gridsize_deterministic_m"]
    # 𝒢_m_det = par["𝒢_m_det"]
    # 𝒢_a_det = par["𝒢_a_det"]
    # 𝒢_z = par["𝒢_z"]
    # pen = par["pension"]
    # Allocating variables for the solution
    # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
    """
    solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ) enter the state space in before retirement periods to compute bequests.
                    So, the Arrays dimension goes from 5 to 7.
    """
    H_Cstar =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H)) # Matrix containining Cstar for different levels of h and R
    H_𝒢_MEn =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
    
    
    """
    solve_3 change: Addition to state space- (hₜ, Rₜ) enter the state space in before retirement periods.
                    Total market resources dependeds on return-type of agents and pensions that agents receive (which depends on the permanent income).
                    So, the Arrays dimension goes from 5 to 7.
    """
    
    H_Cstar_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Policy function for deterministic periods-skill and return specific
    H_𝒢_M_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Endogenous grid for cash-on-hand for deterministic periods-skill and return specific

    # Loading Gauss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
      - However, agents receive pensions in the next period and pension is skill and return specific
    ====================================================================#
    # println("Start of solving the model")
    # println("0.0%")


    # 0) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        ############################################################################################################################################################
        # 1 ) Loop over skill levels
        for (ih, h) in enumerate(H)

            """
            solve_3 innovation: Here pension should be made skill specific (i.e. pension should be different for different permanent income levels)
            """

            # pension = f(h)

            # These policy functions will be appended to the H_Cstar_det and H_𝒢_M_det
            Cstar_det = zeros(Float64, T, gridsize_deterministic_m) # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
            𝒢_M_det = zeros(Float64, T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

            ############################################################################################################################################################
            # Step-1) Solving the final period across all skill levels
            # Step-1) Solving the final period across all skill levels
            cT_vec = solveT1(model_params)[ih,:]  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
            𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
            Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

            ############################################################################################################################################################

            ############################################################################################################################################################
            # Step-2) Now solving all other deterministic periods
            for t in T-1:-1:T-ch+2
                # iterating over the last two retirement periods
                for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
                    """
                    solve_3 innovation: added pension and ror heterogeneity
                    """
                    m_plus = (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and capital income tax
                    C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                    Cstar_det[t, ia+1] = o*((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
                    𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
                end
                
            end

             # Append the policy function and endogenous grid to the list
            H_Cstar_det[ir, ih] = Cstar_det
            H_𝒢_M_det[ir, ih] = 𝒢_M_det

        end # loop over skill levels end

    end # loop over interest rates end

    #===================================================================
        Part-2:Stochastic, non-deterministic problem
        - Parents could still be alive and agents will be in the work force in the next period
        - Agents face income shocks and potentially bequest shocks, no mortality risk
    ====================================================================#

    ############################################################################################################################################################
    # 1) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        
        ############################################################################################################################################################
        # 2) Loop over skill levels
        for (ih, h) in enumerate(H)
        # @threads for ih in 1:length(H)
        #     h = H[ih]
            """
            Allocating storage to vector
            (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                                    - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                                    - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                                    - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                                    - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0
                                    - market resources of parents further depend on parents skill type (coz of pensions dependence on permanent income) and their rate of return type (asset accumulation)

            (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

            Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
            """

            """
            solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ)- so state space goes from 5 to 7
            """
            Cstar_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
            𝒢_MEn_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)

            ############################################################################################################################################################
            # 3) Loop over last period productivity levels
            for (iz, z) in enumerate(𝒢_z)
                # Gauss-Hermite draws
                ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
                ez_shock = vec(ez)  # S shock nodes

                ############################################################################################################################################################
                # 4) Loop backwards over time periods
                for t in T-ch+1:-1:1  # iterating over the working period of agent's life

                    # with T = 6 and ch = 4 we have t = 3, 2, 1
                    A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
                    𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z
                    
                    ############################################################################################################################################################
                    # 5) Loop over the parents rate of return types
                    for (irp, rp) in enumerate(r_het)

                        ########################################################################################################################################################
                        # 6) Loop over the parents skill levels
                        for (ihp, hp) in enumerate(H)

                            Cstar_det = H_Cstar_det[irp, ihp] # policy function for deterministic periods for parents of agent i
                            𝒢_M_det = H_𝒢_M_det[irp, ihp] # endogenous grid for cash-on-hand for deterministic periods for parents of agent i
                            
                            ##########################################################################################################################################################
                            # 7) Loop over parents cash-on
                            for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
                                Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
                                ap = mp - Cparents  # savings of parents
                                mp_plus = Float64.(repeat([(1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*ap], S))# cash-on-hand tomorrow for parents. Note once retired, agents earn r_bar on their savings. The idiosyncratic component disappears.
                                b = mp_plus  # potential bequest

                                ##########################################################################################################################################################
                                # 8) Parents Dead or Alive?
                                for φ in 1:2 # 1 means parents are alive and 2 means parents are dead

                                    #######################################################################################################################################################
                                        # 9) Loop over child savings
                                    for (ia, a) in enumerate(𝒢_a_h)
                                        # Note: rᵢaᵢ is the effective units of capital supplied by agents, i.e. the capital in efficiency units
                                        m_plus = Float64.((w*h*l[t+1].*ez_shock .+ (1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest

                                        if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                                            if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4

                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                                                # Note: (1 + (1 - τ_k)*(r_het[ir]*r_bar)) = R in the sense of a normal Euler equation
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (1 .- τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                            else # t=2,1 (Age = 2,1)
                                                # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                                                # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                                                # optimal consumption tomorrow if parents survive
                                                imp_plus_min = binary_search(1, gridsize_deterministic_m,𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                                                imp_plus_max = imp_plus_min + 1
                                            
                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                                                # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                                                #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                                                C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_min], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_min], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                                                C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_max], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_max], m_plus[1,: ])
                                                weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                                                C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                                                # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                                                C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2, irp, ihp , 1], Cstar_sto[t+1, iz, :, 2, irp, ihp, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                                                
                                                # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                                                # Calculation of consumption today given expected consumption tomorrow.
                                                #=
                                                Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                                                =#
                                                exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                            end
                                        
                                        else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                                            if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                                            else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                                                C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2, irp, ihp,1],Cstar_sto[t+1,iz,:,2, irp, ihp,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                                            end
                                            Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ) 
                                        
                                        end

                                        𝒢_MEn_sto[t, iz,ia+1, φ, irp, ihp, imp] = a + Cstar_sto[t, iz, ia+1, φ,irp, ihp, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
                    
                                    
                                    end # loop over assets end
                
                
                            
                                end # loop over parents dead or alive end
                
                            
                            end # loop over parents cash-on-hand end

                        end  # loop over the parents skill levels end


                    end # loop over the parents rate of return types end


                end # loop over time periods end
                


            end # loop over last period productivity levels end

            # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
            H_Cstar[ir, ih] = Cstar_sto
            H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 

        end  # loop over skill levels end
        
        # println("$( (ir) * 100 / length(r_het) )%")

    end # loop over interest rates end

    # Return (i and (ii)): policy function and deterministic grid for retirement periods
    #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
    # println("Model is solved")
    return H_Cstar_det,H_𝒢_M_det,H_Cstar,H_𝒢_MEn  

end





"""
Solver and Simulator after incorporating pensions
 - parallelizing the code
 - managing the preallocations
 (Turned out this is useless). Takes more time than solve_3
"""

function solve_31(model_params)
    """
    Addition to solve_2: - Introducing pension system in before retirement periods
                         - Therefore policy function and endogenous grid for cash-on-hand for deterministic periods are also updated 
                           (now they are permanent-type specific and return specific)
                         - Also, the policy function and endogenous grid for cash-on-hand for stochastic periods are also updated 
                           (since parents permanent type and return type enter as state variables in the kids problem to compute bequests)
    """
  
    # Unpacking parameters
    β = model_params.β
    γ = model_params.γ
    a̲ = model_params.a̲
    κ = model_params.κ
    σ_z = model_params.σ_z
    ψ = model_params.ψ
    T = model_params.T
    ch = model_params.ch
    o  = model_params.o
    r_bar = model_params.r_bar
    r_het = model_params.r_het
    τ_k = model_params.τ_k
    ρ = model_params.ρ
    S = model_params.S
    l = model_params.l
    H = model_params.H
    w = model_params.w
    α = model_params.α
    gridsize_z = model_params.gridsize_z
    gridsize_m = model_params.gridsize_m
    gridsize_deterministic_m = model_params.gridsize_deterministic_m
    𝒢_m_det = model_params.𝒢_m_det
    𝒢_a_det = model_params.𝒢_a_det
    𝒢_z = model_params.𝒢_z
    pen = model_params.pension
    # Allocating variables for the solution
    # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
    """
    solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ) enter the state space in before retirement periods to compute bequests.
                    So, the Arrays dimension goes from 5 to 7.
    """
    H_Cstar =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H)) # Matrix containining Cstar for different levels of h and R
    H_𝒢_MEn =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
    
    
    """
    solve_3 change: Addition to state space- (hₜ, Rₜ) enter the state space in before retirement periods.
                    Total market resources dependeds on return-type of agents and pensions that agents receive (which depends on the permanent income).
                    So, the Arrays dimension goes from 5 to 7.
    """
    
    H_Cstar_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Policy function for deterministic periods-skill and return specific
    H_𝒢_M_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Endogenous grid for cash-on-hand for deterministic periods-skill and return specific

    # Loading Gauss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
      - However, agents receive pensions in the next period and pension is skill and return specific
    ====================================================================#
    # println("Start of solving the model")
    # println("0.0%")

    ############################################################################################################################################################
    # Preallocating temp variables
    ############################################################################################################################################################
    Cstar_det = zeros(Float64, T, gridsize_deterministic_m) # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    𝒢_M_det = zeros(Float64, T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    cT_vec = zeros(gridsize_deterministic_m) # Temporary storage for the solution of the last period
    # 0) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        ############################################################################################################################################################
        # 1 ) Loop over skill levels
        for (ih, h) in enumerate(H)

            """
            solve_3 innovation: Here pension should be made skill specific (i.e. pension should be different for different permanent income levels)
            """

            # pension = f(h)

            # These policy functions will be appended to the H_Cstar_det and H_𝒢_M_det
            fill!(Cstar_det, 0.0)# # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
            fill!(𝒢_M_det, 0.0) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

            ############################################################################################################################################################
            # Step-1) Solving the final period across all skill levels
            solveT1!(cT_vec, model_params)  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
            𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
            Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

            ############################################################################################################################################################

            ############################################################################################################################################################
            # Step-2) Now solving all other deterministic periods
            for t in T-1:-1:T-ch+2
                # iterating over the last two retirement periods
                for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
                    """
                    solve_3 innovation: added pension and ror heterogeneity
                    """
                    m_plus = (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and capital income tax
                    C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                    Cstar_det[t, ia+1] = o*((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
                    𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
                end
                
            end

             # Append the policy function and endogenous grid to the list
            H_Cstar_det[ir, ih] = Cstar_det
            H_𝒢_M_det[ir, ih] = 𝒢_M_det

        end # loop over skill levels end

    end # loop over interest rates end

    #===================================================================
        Part-2:Stochastic, non-deterministic problem
        - Parents could still be alive and agents will be in the work force in the next period
        - Agents face income shocks and potentially bequest shocks, no mortality risk
    ====================================================================#

    ############################################################################################################################################################
    # Preallocating temp variables
    ############################################################################################################################################################
    Cstar_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
    𝒢_MEn_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
    ez_shock = zeros(Float64, S)
    𝒢_a_h = zeros(gridsize_m - 1)
    Cstar_det = zeros(Float64, T, gridsize_deterministic_m) 
    𝒢_M_det = zeros(Float64, T, gridsize_deterministic_m)
    mp_plus = zeros(Float64, S)
    b = zeros(Float64, S) 
    m_plus = zeros(Float64, 2, S)

    ############################################################################################################################################################
    # 1) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        
        ############################################################################################################################################################
        # 2) Loop over skill levels
        for (ih, h) in enumerate(H)
        # @threads for ih in 1:length(H)
        #     h = H[ih]
            """
            Allocating storage to vector
            (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                                    - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                                    - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                                    - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                                    - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0
                                    - market resources of parents further depend on parents skill type (coz of pensions dependence on permanent income) and their rate of return type (asset accumulation)

            (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

            Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
            """

            """
            solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ)- so state space goes from 5 to 7
            """
            fill!(Cstar_sto, 0.0)
            fill!(𝒢_MEn_sto, 0.0)

            ############################################################################################################################################################
            # 3) Loop over last period productivity levels
            for (iz, z) in enumerate(𝒢_z)
                # Gauss-Hermite draws
                ez_shock = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
                #ez_shock = vec(ez)  # S shock nodes

                ############################################################################################################################################################
                # 4) Loop backwards over time periods
                for t in T-ch+1:-1:1  # iterating over the working period of agent's life

                    # with T = 6 and ch = 4 we have t = 3, 2, 1
                    A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
                    𝒢_a_h   .= collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z
                    
                    ############################################################################################################################################################
                    # 5) Loop over the parents rate of return types
                    for (irp, rp) in enumerate(r_het)

                        ########################################################################################################################################################
                        # 6) Loop over the parents skill levels
                        for (ihp, hp) in enumerate(H)
                            copyto!(Cstar_det, H_Cstar_det[irp, ihp]) # policy function for deterministic periods for parents of agent i
                            copyto!(𝒢_M_det, H_𝒢_M_det[irp, ihp]) # endogenous grid for cash-on-hand for deterministic periods for parents of agent i
                            
                            ##########################################################################################################################################################
                            # 7) Loop over parents cash-on
                            for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
                                Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
                                ap = mp - Cparents  # savings of parents
                                # both are 7*1 vectors
                                fill!(mp_plus, (1 + (1 - τ_k) * (r_het[ir] * r_bar)) * ap) # cash-on-hand tomorrow for parents. Note once retired, agents earn r_bar on their savings. The idiosyncratic component disappears.
                                fill!(b, mp_plus[1])  # potential bequest

                                ##########################################################################################################################################################
                                # 8) Parents Dead or Alive?
                                for φ in 1:2 # 1 means parents are alive and 2 means parents are dead

                                    #######################################################################################################################################################
                                        # 9) Loop over child savings
                                    for (ia, a) in enumerate(𝒢_a_h)
                                        # Note: rᵢaᵢ is the effective units of capital supplied by agents, i.e. the capital in efficiency units
                                        #m_plus = ((w*h*l[t+1].*ez_shock .+ (1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                                        m_plus[1, :] = w * h * l[t+1] .* ez_shock .+ (1 .+ (1 - τ_k) * (r_het[ir] * r_bar)) * a  # Update the first row
                                        m_plus[2, :] = m_plus[1, :] .+ b  # Update the second row based on some logic for b

                                        if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                                            if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4

                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                                                # Note: (1 + (1 - τ_k)*(r_het[ir]*r_bar)) = R in the sense of a normal Euler equation
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (1 .- τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                            else # t=2,1 (Age = 2,1)
                                                # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                                                # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                                                # optimal consumption tomorrow if parents survive
                                                imp_plus_min = binary_search(1, gridsize_deterministic_m,𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                                                imp_plus_max = imp_plus_min + 1
                                            
                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                                                # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                                                #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                                                C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_min], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_min], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                                                C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_max], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_max], m_plus[1,: ])
                                                weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                                                C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                                                # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                                                C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2, irp, ihp , 1], Cstar_sto[t+1, iz, :, 2, irp, ihp, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                                                
                                                # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                                                # Calculation of consumption today given expected consumption tomorrow.
                                                #=
                                                Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                                                =#
                                                exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                            end
                                        
                                        else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                                            if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                                            else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                                                C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2, irp, ihp,1],Cstar_sto[t+1,iz,:,2, irp, ihp,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                                            end
                                            Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ) 
                                        
                                        end

                                        𝒢_MEn_sto[t, iz,ia+1, φ, irp, ihp, imp] = a + Cstar_sto[t, iz, ia+1, φ,irp, ihp, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
                    
                                    
                                    end # loop over assets end
                
                
                            
                                end # loop over parents dead or alive end
                
                            
                            end # loop over parents cash-on-hand end

                        end  # loop over the parents skill levels end


                    end # loop over the parents rate of return types end


                end # loop over time periods end
                


            end # loop over last period productivity levels end

            # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
            H_Cstar[ir, ih] = Cstar_sto
            H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 

        end  # loop over skill levels end
        
        # println("$( (ir) * 100 / length(r_het) )%")

    end # loop over interest rates end

    # Return (i and (ii)): policy function and deterministic grid for retirement periods
    #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
    # println("Model is solved")
    return H_Cstar_det,H_𝒢_M_det,H_Cstar,H_𝒢_MEn  

end




function sim_3(H_𝒢_M_det, H_Cstar_det, H_𝒢_MEn, H_Cstar, model_params, N, b_iter, toler)
    """
    Addition to sim_3: - Modifying it based on the changes in solve_3
    """

    """
    Inputs:
    - par: parameters
    - H_Cstar_det: policy function for deterministic periods (now skill and return specific)
    - H_𝒢_M_det:  cash-on-hand grid for deterministic periods (now skill and return specific)
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ,rᵖ, hᵖ ,mₜᵖ and return type r and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution
    - toler: tolerance level for convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    - gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """

    # Unpacking parameters
    σ_eps = model_params.σ_eps  # For conditional distribution of income shocks
    σ_z = model_params.σ_z  # For unconditional distribution of income shocks
    α   = model_params.α
    ψ   = model_params.ψ
    T   = model_params.T
    r   = model_params.r
    ch  = model_params.ch
    r_bar   = model_params.r_bar
    r_het   = model_params.r_het
    τ_k     = model_params.τ_k
    l   = model_params.l
    H   = model_params.H
    w   = model_params.w
    q   = model_params.q
    q_r = model_params.q_r
    gridsize_m = model_params.gridsize_m
    gridsize_deterministic_m = model_params.gridsize_deterministic_m
    gridsize_z = model_params.gridsize_z
    P_markov   = model_params.P_markov
    R_markov = model_params.R_markov
    𝒢_z        = model_params.𝒢_z
    pen = model_params.pension

    # Unpacking parameters
    # σ_eps = par["σ_eps"]  # For conditional distribution of income shocks
    # σ_z = par["σ_z"]  # For unconditional distribution of income shocks
    # α   = par["α"]
    # ψ   = par["ψ"]
    # T   = par["T"]
    # r   = par["r"]
    # ch  = par["ch"]
    # r_bar   = par["r_bar"]
    # r_het   = par["r_het"]
    # τ_k     = par["τ_k"]
    # l   = par["l"]
    # H   = par["H"]
    # w   = par["w"]
    # q   = par["q"]
    # q_r = par["q_r"]
    # gridsize_m = par["gridsize_m"]
    # gridsize_deterministic_m = par["gridsize_deterministic_m"]
    # gridsize_z = par["gridsize_z"]
    # P_markov   = par["P_markov"]
    # R_markov = par["R_markov"]
    # 𝒢_z        = par["𝒢_z"]
    # pen = par["pension"]

    # println("Start of model simulation")
    # println("0.0%")

    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ir, r) in enumerate(r_het) # loop over skills
        for (ih, h) in enumerate(H) 
            push!(hi_ri_children, repeat([(ir, ih)], floor(Int64, q_r[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H))) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(r_het))) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(Float64,T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings (or efficiency unit of capital supplied by agents)
    simZ  = zeros(Float64,T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of  efficiency adjusted labor hours) (not multiplied by w-then it would be labor income) 
    simG  = 0               # storage for the total government spending

    simMean = zeros(b_iter+1, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter+1, 1) # storage for std simM at retirement/ store it to evaluate convergence

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation

    temp = 0 # keeping track of the no.of iterations
    has_converged = false # boolean to check convergence
    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    while temp < b_iter && !has_converged
        
        temp += 1  # rolling over the no.of iterations
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [(simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]
        

        ri_children = [item[1] for item in hi_ri_children] # index of rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # index of skill level of children
        h_children = H[hi_children] # from index to explicit h value
        r_children = r_het[ri_children] # from index to explicit r value

        ri_parents = [item[1] for item in hi_ri_parents] # index of rate of return of parents
        hi_parents = [item[2] for item in hi_ri_parents] # index of skill level of parents
        h_parents = H[hi_parents] # from index to explicit h value
        r_parents = r_het[ri_parents] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = w.*simY[1,:] # Cash-on-hand at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            """
            Coz of persistent nature of productivity shocks this loop cannot be parallelized
            - new productivity shock is dependent on the previous period's productivity shock
            """
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:]) 
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            #for (i, h) in enumerate(h_children)
            @threads for i in 1:length(h_children)
                h = h_children[i]
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead)


                # Selcting state specific (H = h, R = r) policy function and endogenous grid for parents
                𝒢_M_det = H_𝒢_M_det[hi_ri_parents[i]...]
                Cstar_det = H_Cstar_det[hi_ri_parents[i]...]

                # Selecting state specific (H = h, R = r) policy function and endogenous grid for kids
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                # index for parents return and skill type
                irp = ri_parents[i]
                ihp = hi_parents[i]
                
                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the guess of the parent of i from the previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp, ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. 
                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                simM[t+1,i] =  w*simY[t+1,i] + (1 + (1 - τ_k)*(r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i] 

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[temp+1] = mean(MPguess)  # mean of the joint distribution of age and wealth
        simStd[temp+1]  = std(MPguess) # std of the joint distribution of age and wealth

        # Check convergence in the wealth distribution
        if abs(simMean[temp+1] - simMean[temp]) < toler && abs(simStd[temp+1] - simStd[temp]) < toler
            has_converged = true
            println("Convergence in the wealth distribution is achieved after $temp iterations")
        end
        
        #println("$( (temp) * 100 / b_iter )%")

    end # loop over iterations to check convergence in the wealth distribution end
    # Total Wealth of the living
    totA = sum((simA[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # Total bequest
    totB = sum(simB) * (1 + r_bar)
    # Bequest-to-wealth ratio
    BtoA = totB / totA

    # println("Model is simulated")
    # gini, P60P80 = Moments_1(simM, simA, DOA, model_params)
    # println("Gini coefficient is $gini")
    # println("P60P80 is $P60P80")
    # println("BtoA is $BtoA")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    r_children = r_het[ri_children]  # from index to explicit r value
    #h_children = H[hi_children]  # from index to explicit h value

    # Calculating the mean of the rate of return of agents after convergence
    r_mean = mean(r_children .* r_bar)
    r_std  = std(r_children .* r_bar)

    return simY, simZ, simM, simC, simA, BtoA, simMean, simStd ,hi_children, ri_children, DOA, r_mean, r_std # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

end


# Objective function for the estimation of the model parameters

function objective_multicore(θ)
    """
    Objective function for the estimation of the model parameters.
    
    # Arguments:
    - `θ::Vector{Float64}`: Vector of parameters to estimate.
    - θ[1]: risk aversion paramter on bequest motives
    - θ[2]: r_5
    - θ[3]: r_4
    - θ[4]: r_3
    - θ[5]: r_2
    - θ[6]: r_1
    - θ[7]: r_bar
    - θ[8]: w
    - params: ModelParameters (defined outside the function)
    - target[1:8]: wealth dist moments
    """
    #targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336]
    params.γ = θ[1]
    params.r_het = θ[2:6]
    params.r_bar = θ[7]
    params.w = θ[8]
    # Update the pension
    params.pension = params.w * 0.7 * params.l[4] .* params.H
    # Update M_max
    params.M_max = params.H[end] * params.w * params.r * params.l[params.r] * quantile(LogNormal(0, params.σ_z), 0.99)
    params.𝒢_m_det = create_exponential_grid(10e-6, params.M_max, params.gridsize_deterministic_m - 1)
    params.𝒢_a_det = create_exponential_grid(10e-6, params.M_max, params.gridsize_deterministic_m - 1)
    
    Cstar_det_1,𝒢_M_det_1,H_Cstar_1,H_𝒢_MEn_1 =  solve_3(params);
    # Step-2: Simulate the model
    #N = 100000    # number of simulated agents
    #b_iter = 10   # iterations over simulated generations in order for the wealth distribution to converge
    #tol = 0.0002  # tolerance level for convergence of the wealth distribution
    simY_1,simZ_1,simM_1,simC_1,simA_1,BtoA,simMean_1,simStd_1 ,hi_children_1, ri_children_1 ,DOA_1, r_mean, r_std = sim_3(𝒢_M_det_1,Cstar_det_1,H_𝒢_MEn_1,H_Cstar_1,params,10^5,10,1e-4);
    k_l = sum(simA_1)/sum(simY_1)
    w_model = (1 - params.α_k) * (k_l)^(params.α_k)
    r_model = params.α_k * (k_l)^(params.α_k - 1) - params.δ 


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
    moment_9 = r_model
    moment_10 = w_model

    moments = [moment_1, moment_2, moment_3, moment_4, moment_5, moment_6, moment_7, moment_8, moment_9, moment_10]
    targets = [0.0, 0.001, 0.045, 0.112, 0.120, 0.111, 0.267, 0.336, θ[7], θ[8]]

    # Identity as weight matrix
    W = Diagonal(ones(length(moments)))
    # Objective function
    L = (moments .- targets)' * W * (moments .- targets)
    @info "Current objective: $L"
    @info "Current parameters: $θ"
    return L
end


#= Algorithm to compute the balanced budget taxes for the benchmark economy
    - Objective: Find the tax rate τ_k that balances the government budget (i.e. total pensions = total capital taxes)
    - This needs to be done for a general equilibrium level of prices and interest rates

    Alternative-1: Make this an optimization problem. The objective function takes in τ_k and r and return the difference between total pensions and total capital taxes 
                   and capital demanded and supplied. The objective function is minimized over τ_k and r. 
=#




" Solver after parallelizing"

function solve_4(model_params;tax_regime = 1)
# function solve_3(par)

    """
    Addition to solve_2: - Introducing pension system in before retirement periods
                         - Therefore policy function and endogenous grid for cash-on-hand for deterministic periods are also updated 
                           (now they are permanent-type specific and return specific)
                         - Also, the policy function and endogenous grid for cash-on-hand for stochastic periods are also updated 
                           (since parents permanent type and return type enter as state variables in the kids problem to compute bequests)
                        

    Addition to solve_3: - Adding labor income taxes
                          -ifelse condition for wealth or bequest tax_regime = {1:capital_income,2:wealth,3:bequest}
                          - Assumption:kids pay the bequest taxes, i.e. when parents die in their last period, they do not pay the bequest taxes
    """
  
    # # Unpacking parameters
    # β = model_params.β
    # γ = model_params.γ
    # a̲ = model_params.a̲
    # κ = model_params.κ
    # σ_z = model_params.σ_z
    # ψ = model_params.ψ
    # T = model_params.T
    # ch = model_params.ch
    # o  = model_params.o
    # r_bar = model_params.r_bar
    # r_het = model_params.r_het
    # τ_k = model_params.τ_k
    # τ_l = model_params.τ_l
    # ρ = model_params.ρ
    # S = model_params.S
    # l = model_params.l
    # H = model_params.H
    # w = model_params.w
    # α = model_params.α
    # gridsize_z = model_params.gridsize_z
    # gridsize_m = model_params.gridsize_m
    # gridsize_deterministic_m = model_params.gridsize_deterministic_m
    # 𝒢_m_det = model_params.𝒢_m_det
    # 𝒢_a_det = model_params.𝒢_a_det
    # 𝒢_z = model_params.𝒢_z
    # pen = model_params.pension
    
    # Unpacking parameters
    # Unpacking parameters
    T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params

   
    # Allocating variables for the solution
    # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
    """
    solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ) enter the state space in before retirement periods to compute bequests.
                    So, the Arrays dimension goes from 5 to 7.
    """
    H_Cstar =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H)) # Matrix containining Cstar for different levels of h and R
    H_𝒢_MEn =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
    
    
    """
    solve_3 change: Addition to state space- (hₜ, Rₜ) enter the state space in before retirement periods.
                    Total market resources dependeds on return-type of agents and pensions that agents receive (which depends on the permanent income).
                    So, the Arrays dimension goes from 5 to 7.
    """
    
    H_Cstar_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Policy function for deterministic periods-skill and return specific
    H_𝒢_M_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Endogenous grid for cash-on-hand for deterministic periods-skill and return specific

    # Loading Gauss Hermite weights and nodes
    x, wi = gauss_hermite(S)
    ω = wi./sqrt(pi)         # Scaling weights

    #===================================================================
    Part-1:Deterministic Problem
      - Parents are dead and in the next period agents are retired
      - There are no income and bequest shocks => thus 'deterministic'
      - The only risk left is mortality risk
      - However, agents receive pensions in the next period and pension is skill and return specific
    ====================================================================#
    # println("Start of solving the model")
    # println("0.0%")


    # 0) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        ############################################################################################################################################################
        # 1 ) Loop over skill levels
        for (ih, h) in enumerate(H)

            """
            solve_3 innovation: Here pension should be made skill specific (i.e. pension should be different for different permanent income levels)
            """

            # pension = f(h)

            # These policy functions will be appended to the H_Cstar_det and H_𝒢_M_det
            Cstar_det = zeros(Float64, T, gridsize_deterministic_m) # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
            𝒢_M_det = zeros(Float64, T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)

            ############################################################################################################################################################
            # Step-1) Solving the final period across all skill levels
            # Step-1) Solving the final period across all skill levels
            cT_vec = solveT1_s4(model_params)[ih,:]  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
            𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
            Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption

            ############################################################################################################################################################

            ############################################################################################################################################################
            # Step-2) Now solving all other deterministic periods
            for t in T-1:-1:T-ch+2
                # iterating over the last two retirement periods
                for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
                    """
                    solve_3 innovation: added pension and ror heterogeneity

                    solve_4 innovation: added multiple tax regimes
                    """
                    if tax_regime == 1
                        m_plus = (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and capital income tax
                        C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                        Cstar_det[t, ia+1] = o*((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
                    elseif tax_regime == 2
                        m_plus = (1 - τ_w)*(1 + (r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and wealth tax
                        C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                        Cstar_det[t, ia+1] = o*(((1 - τ_w)*(1 + (r_het[ir]*r_bar)))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Under wealth tax regime
                    else
                        m_plus = (1 + (r_het[ir]*r_bar))*a + pen[ih] # under bequest tax regime, kids pay taxes when inheritance is passed on
                        C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                        Cstar_det[t, ia+1] = o*(((1 + (r_het[ir]*r_bar)))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Under wealth tax regime
                    end
                    𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
                end
                
            end
             # Append the policy function and endogenous grid to the list
            H_Cstar_det[ir, ih] = Cstar_det
            H_𝒢_M_det[ir, ih] = 𝒢_M_det

        end # loop over skill levels end

    end # loop over interest rates end

    #===================================================================
        Part-2:Stochastic, non-deterministic problem
        - Parents could still be alive and agents will be in the work force in the next period
        - Agents face income shocks and potentially bequest shocks, no mortality risk
    ====================================================================#

    ############################################################################################################################################################
    # 1) Loop over the interest rate assigned to the agent
    @threads for ir in 1:length(r_het)
        
        ############################################################################################################################################################
        # 2) Loop over skill levels
        for (ih, h) in enumerate(H)
        # @threads for ih in 1:length(H)
        #     h = H[ih]
            """
            Allocating storage to vector
            (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                                    - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                                    - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                                    - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                                    - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0
                                    - market resources of parents further depend on parents skill type (coz of pensions dependence on permanent income) and their rate of return type (asset accumulation)

            (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)

            Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
            """

            """
            solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ)- so state space goes from 5 to 7
            """
            Cstar_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
            𝒢_MEn_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)

            ############################################################################################################################################################
            # 3) Loop over last period productivity levels
            for (iz, z) in enumerate(𝒢_z)
                # Gauss-Hermite draws
                ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
                ez_shock = vec(ez)  # S shock nodes

                ############################################################################################################################################################
                # 4) Loop backwards over time periods
                for t in T-ch+1:-1:1  # iterating over the working period of agent's life

                    # with T = 6 and ch = 4 we have t = 3, 2, 1
                    A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
                    𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z
                    
                    ############################################################################################################################################################
                    # 5) Loop over the parents rate of return types
                    for (irp, rp) in enumerate(r_het)

                        ########################################################################################################################################################
                        # 6) Loop over the parents skill levels
                        for (ihp, hp) in enumerate(H)

                            Cstar_det = H_Cstar_det[irp, ihp] # policy function for deterministic periods for parents of agent i
                            𝒢_M_det = H_𝒢_M_det[irp, ihp] # endogenous grid for cash-on-hand for deterministic periods for parents of agent i
                            
                            ##########################################################################################################################################################
                            # 7) Loop over parents cash-on
                            for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
                                Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
                                ap = mp - Cparents  # savings of parents
                                if tax_regime == 1
                                    mp_plus = repeat([(1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under capital income tax regime.
                                elseif tax_regime == 2
                                    mp_plus = repeat([(1 - τ_w)*(1 .+ (r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under wealth tax regime.
                                else
                                    mp_plus = repeat([(1 .+ (r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under bequest tax regime.
                                end 
                                b = mp_plus  # potential bequest

                                ##########################################################################################################################################################
                                # 8) Parents Dead or Alive?
                                for φ in 1:2 # 1 means parents are alive and 2 means parents are dead

                                    #######################################################################################################################################################
                                        # 9) Loop over child savings
                                    for (ia, a) in enumerate(𝒢_a_h)
                                        # Note: rᵢaᵢ is the effective units of capital supplied by agents, i.e. the capital in efficiency units
                                        if tax_regime == 1
                                            m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                                        elseif tax_regime == 2
                                            m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 - τ_w)*(1 .+ (r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                                        else
                                            m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 .+ (r_het[ir]*r_bar))*a)' .+ (b*(1 - τ_b) .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest. Note: kids pay the bequest taxes.
                                        end

                                        if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                                            if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4
                                                # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                                                # Under bequest tax regime, bequest yaxes has been paid while computing market resources in the last step
                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) 
                                                # Note: (1 + (1 - τ_k)*(r_het[ir]*r_bar)) = R in the sense of a normal Euler equation
                                                if tax_regime == 1
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (1 .- τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero
                                                elseif tax_regime == 2
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .- τ_w)*(1 .+ (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # under wealth tax regime
                                                else
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # under capital income tax regime
                                                end

                                            else # t=2,1 (Age = 2,1)
                                                # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                                                # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                                                # optimal consumption tomorrow if parents survive
                                                imp_plus_min = binary_search(1, gridsize_deterministic_m, 𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                                                imp_plus_max = imp_plus_min + 1
                                            
                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.

                                                # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                                                #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                                                C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_min], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_min], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                                                C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_max], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_max], m_plus[1,: ])
                                                weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                                                C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values

                                                # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.

                                                # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!

                                                C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2, irp, ihp , 1], Cstar_sto[t+1, iz, :, 2, irp, ihp, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                                                
                                                # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S

                                                # Calculation of consumption today given expected consumption tomorrow.
                                                #=
                                                Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                                                =#
                                                exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                                                if tax_regime == 1
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero
                                                elseif tax_regime == 2
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 - τ_w)*(1 + (r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # under wealth tax regime
                                                else
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # under bequest tax regime
                                                end
                                                # Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero

                                            end
                                        
                                        else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                                            if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                                                C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                                            else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                                                C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2, irp, ihp,1],Cstar_sto[t+1,iz,:,2, irp, ihp,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                                            end
                                            if tax_regime == 1
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                            elseif tax_regime == 2
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 - τ_w)*(1 + (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                            else
                                                Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                            end                                        
                                        end

                                        𝒢_MEn_sto[t, iz,ia+1, φ, irp, ihp, imp] = a + Cstar_sto[t, iz, ia+1, φ,irp, ihp, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
                    
                                    
                                    end # loop over assets end
                
                
                            
                                end # loop over parents dead or alive end
                
                            
                            end # loop over parents cash-on-hand end

                        end  # loop over the parents skill levels end


                    end # loop over the parents rate of return types end


                end # loop over time periods end
                


            end # loop over last period productivity levels end

            # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
            H_Cstar[ir, ih] = Cstar_sto
            H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 

        end  # loop over skill levels end
        
        # println("$( (ir) * 100 / length(r_het) )%")

    end # loop over interest rates end

    # Return (i and (ii)): policy function and deterministic grid for retirement periods
    #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
    # println("Model is solved")
    return H_Cstar_det,H_𝒢_M_det,H_Cstar,H_𝒢_MEn  

end



function sim_4(H_𝒢_M_det, H_Cstar_det, H_𝒢_MEn, H_Cstar, model_params, N, b_iter, toler; tax_regime = 1)
    """
    Addition to sim_3: - Modifying it based on the changes in solve_3
                       - Now calculating total pensions and total capital income taxes calculated from the model
                       - Also added labor income taxes (Assumptions: pensions are net of taxes. So, I did not deduct taxes from pensions)
                       - Added multiple tax regimes
    """

    """
    Inputs:
    - par: parameters
    - H_Cstar_det: policy function for deterministic periods (now skill and return specific)
    - H_𝒢_M_det:  cash-on-hand grid for deterministic periods (now skill and return specific)
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ,rᵖ, hᵖ ,mₜᵖ and return type r and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution
    - toler: tolerance level for convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    - gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """

    # Unpacking parameters
    # σ_eps = model_params.σ_eps  # For conditional distribution of income shocks
    # σ_z = model_params.σ_z  # For unconditional distribution of income shocks
    # α   = model_params.α
    # ψ   = model_params.ψ
    # T   = model_params.T
    # r   = model_params.r
    # ch  = model_params.ch
    # r_bar   = model_params.r_bar
    # r_het   = model_params.r_het
    # τ_k     = model_params.τ_k
    # τ_l     = model_params.τ_l
    # l   = model_params.l
    # H   = model_params.H
    # w   = model_params.w
    # q   = model_params.q
    # q_r = model_params.q_r
    # gridsize_m = model_params.gridsize_m
    # gridsize_deterministic_m = model_params.gridsize_deterministic_m
    # gridsize_z = model_params.gridsize_z
    # P_markov   = model_params.P_markov
    # R_markov = model_params.R_markov
    # 𝒢_z        = model_params.𝒢_z
    # pen = model_params.pension

    # Unpacking parameters
    T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params


    
    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ir, r) in enumerate(r_het) # loop over skills
        for (ih, h) in enumerate(H) 
            push!(hi_ri_children, repeat([(ir, ih)], floor(Int64, q_r[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H))) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(r_het))) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(Float64,T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings (or efficiency unit of capital supplied by agents)
    simZ  = zeros(Float64,T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of  efficiency adjusted labor hours) (not multiplied by w-then it would be labor income) 

    simMean = zeros(b_iter+1, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter+1, 1) # storage for std simM at retirement/ store it to evaluate convergence
    pen_tot = 0.0 # storage for total pension spending
    simTax = 0.0 # storage for total tax revenue
      

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation


    temp = 0 # keeping track of the no.of iterations
    has_converged = false # boolean to check convergence
    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    while temp < b_iter && !has_converged

        simTax = 0.0 # reset total tax revenue
        
        temp += 1  # rolling over the no.of iterations
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [(simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]
        

        ri_children = [item[1] for item in hi_ri_children] # index of rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # index of skill level of children
        h_children = H[hi_children] # from index to explicit h value
        r_children = r_het[ri_children] # from index to explicit r value

        ri_parents = [item[1] for item in hi_ri_parents] # index of rate of return of parents
        hi_parents = [item[2] for item in hi_ri_parents] # index of skill level of parents
        h_parents = H[hi_parents] # from index to explicit h value
        r_parents = r_het[ri_parents] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = (1 - τ_l).*w.*simY[1,:] # Cash-on-hand at birth
        simTax    += τ_l*w*sum(simY[1,:]) # Total labor income tax at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            """
            Coz of persistent nature of productivity shocks this loop cannot be parallelized
            - new productivity shock is dependent on the previous period's productivity shock
            """
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = (1 - τ_l).*l[t+1].*h_children.*exp.(simZ[t+1,:])
                simTax     += τ_l*w*sum(simY[t+1,:]) # Total labor income tax in year t for all individuals
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            #for (i, h) in enumerate(h_children)
            @threads for i in 1:length(h_children)
                h = h_children[i]
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead) while in DOA matrix they are 0 and 1 resp.


                # Selcting state specific (H = h, R = r) policy function and endogenous grid for parents
                𝒢_M_det = H_𝒢_M_det[hi_ri_parents[i]...]
                Cstar_det = H_Cstar_det[hi_ri_parents[i]...]

                # Selecting state specific (H = h, R = r) policy function and endogenous grid for kids
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                # index for parents return and skill type
                irp = ri_parents[i]
                ihp = hi_parents[i]
                
                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the guess of the parent of i from the previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp, ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. 
                    # If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. 
                    
                    if tax_regime == 1
                        simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    elseif tax_regime == 2
                        simB[t, i] = JustDead[i,t+ch]*((1 - τ_w)*(1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    else
                        simB[t, i] = JustDead[i,t+ch]*((1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. Under bequest tax regime, parents don't pay bequest tax. Kids pay when they receive bequests.
                    end

                    # IF parents are alive they pay capital income tax/wealth tax on their savings
                    if φi == 1
                        if tax_regime == 1
                            simTax += τ_k*(r_het[irp]*r_bar)*(mp - Cparents) # capital income tax of parents
                        elseif tax_regime == 2
                            simTax += τ_w*(1 + r_het[irp]*r_bar)*(mp - Cparents) # wealth tax of parents
                        else
                            simTax += 0 # parents don't pay bequest tax when they are alive or dead
                        end
                    end

                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                if tax_regime == 1
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (1 - τ_k)*(r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_k*(r_children[i]*r_bar)*(simM[t,i] - simC[t,i]) # Note labor income taxes were added earlier after 2nd loop
                elseif tax_regime == 2
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 - τ_w)*(1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_w*(1 + r_children[i]*r_bar)*(simM[t,i] - simC[t,i])
                else
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + (1 - τ_b)*simB[t,i] 
                    simTax = τ_b*simB[t,i] # bequest taxes
                end
                

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[temp+1] = mean(MPguess)  # mean of the joint distribution of age and wealth
        simStd[temp+1]  = std(MPguess) # std of the joint distribution of age and wealth

        # Check convergence in the wealth distribution
        if abs(simMean[temp+1] - simMean[temp]) < toler && abs(simStd[temp+1] - simStd[temp]) < toler
            has_converged = true
            println("Convergence in the wealth distribution is achieved after $temp iterations")
        end
        
        #println("$( (temp) * 100 / b_iter )%")

    end # loop over iterations to check convergence in the wealth distribution end
    # Total Wealth of the living
    totA = sum((simA[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # Total bequest
    totB = sum(simB) * (1 + r_bar)
    # Bequest-to-wealth ratio
    BtoA = totB / totA
    # pension spending
    pen_total = sum(pen.*(0.2)*N)
    
    println("Model is simulated")
    gini, P60P80 = Moments_1(simM, simA, DOA, model_params)
    println("Gini coefficient is $gini")
    # println("P60P80 is $P60P80")
    # println("BtoA is $BtoA")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    r_children = r_het[ri_children]  # from index to explicit r value
    #h_children = H[hi_children]  # from index to explicit h value

    # Calculating the mean of the rate of return of agents after convergence
    r_mean = mean(r_children .* r_bar)
    r_std  = std(r_children .* r_bar)
    
    return simY, simZ, simM, simC, simA, BtoA, simMean, simStd ,hi_children, ri_children, DOA, r_mean, r_std, pen_total, simTax # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

end


"""
solve_5 innovation: tauchen used to approximate the R_Markov and r_het
"""

function solve_5(model_params;tax_regime = 1)
    # function solve_3(par)
    
        """
        Addition to solve_2: - Introducing pension system in before retirement periods
                             - Therefore policy function and endogenous grid for cash-on-hand for deterministic periods are also updated 
                               (now they are permanent-type specific and return specific)
                             - Also, the policy function and endogenous grid for cash-on-hand for stochastic periods are also updated 
                               (since parents permanent type and return type enter as state variables in the kids problem to compute bequests)
                            
    
        Addition to solve_3: - Adding labor income taxes
                              -ifelse condition for wealth or bequest tax_regime = {1:capital_income,2:wealth,3:bequest}
                              - Assumption:kids pay the bequest taxes, i.e. when parents die in their last period, they do not pay the bequest taxes
        """
      
    
        
        # Unpacking parameters
        # Unpacking parameters
        # T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
        # τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params
        T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
        ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
        𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params
    
    
        #=
        Using Tauchen method to discretize the AR(1) process for the return on wealth
        =#
        # mc_r = tauchen(n_r, ρ_r, σ_r, μ_r)
        # r_het = collect(mc_r.state_values)     # r_het of mc_r will be used everytime.
        # # Turn -ve r_het values close to zero. Smallest -negative no. is assigned to 0.05, and next negative number is incremented by 0.05
        # for i in 1:length(r_het)
        #     if r_het[i] < 0
        #         r_het[i] = 0.05 + 0.05*(i-1)
        #     end
        # end

        # R_markov = mc_r.p
    
        """
        For the time being interest rate once assigned at the time of birth is fixed for the entire life of the agent.
        This assumption can be relaxed by uncommenting the following lines. And modifying the simulation part.
        """
        # mc_r_p = tauchen(n_r_p, ρ_r_p, σ_r_p, μ_r_p)
        # r_het_p = collect(mc_r_p.state_values)
        # R_markov_p = mc_r_p.p
    
       
        # Allocating variables for the solution
        # The ij-th entry in this matrix correspond to the policy function and endogenous grid for the agent with interest rate R[i] and skill level H[j]
        """
        solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ) enter the state space in before retirement periods to compute bequests.
                        So, the Arrays dimension goes from 5 to 7.
        """
        H_Cstar =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H)) # Matrix containining Cstar for different levels of h and R
        H_𝒢_MEn =  Array{Array{Float64, 7}, 2}(undef, length(r_het), length(H))  # Matrix containing (endogenous) cash-on-hand grids for different levels of h and R
        
        
        """
        solve_3 change: Addition to state space- (hₜ, Rₜ) enter the state space in before retirement periods.
                        Total market resources dependeds on return-type of agents and pensions that agents receive (which depends on the permanent income).
                        So, the Arrays dimension goes from 5 to 7.
        """
        
        H_Cstar_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Policy function for deterministic periods-skill and return specific
        H_𝒢_M_det = Array{Array{Float64,2}, 2}(undef, length(r_het), length(H)) # Endogenous grid for cash-on-hand for deterministic periods-skill and return specific
    
        # Loading Gauss Hermite weights and nodes
        x, wi = gauss_hermite(S)
        ω = wi./sqrt(pi)         # Scaling weights
    
        #===================================================================
        Part-1:Deterministic Problem
          - Parents are dead and in the next period agents are retired
          - There are no income and bequest shocks => thus 'deterministic'
          - The only risk left is mortality risk
          - However, agents receive pensions in the next period and pension is skill and return specific
        ====================================================================#
        # println("Start of solving the model")
        # println("0.0%")
    
    
        # 0) Loop over the interest rate assigned to the agent
        @threads for ir in 1:length(r_het)
            ############################################################################################################################################################
            # 1 ) Loop over skill levels
            for (ih, h) in enumerate(H)
    
                """
                solve_3 innovation: Here pension should be made skill specific (i.e. pension should be different for different permanent income levels)
                """
    
                # pension = f(h)
    
                # These policy functions will be appended to the H_Cstar_det and H_𝒢_M_det
                Cstar_det = zeros(Float64, T, gridsize_deterministic_m) # Policy function (Cstar) for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
                𝒢_M_det = zeros(Float64, T, gridsize_deterministic_m) # Endogenous grid for cash-on-hand for deterministic periods (Note: dimesnision 1 - 6, despite only three rows filled)
    
                ############################################################################################################################################################
                # Step-1) Solving the final period across all skill levels
                # Step-1) Solving the final period across all skill levels
                cT_vec = solveT1(model_params)[ih,:]  # solves for the optimal consumption in the final period // over the exogenous grid par['𝒢_m_det']
                𝒢_M_det[T,:] = vcat(0, 𝒢_m_det)  # Add a zero as first input (Savings > 0)
                Cstar_det[T,:] = vcat(0, cT_vec) # zero market resources => zero consumption
    
                ############################################################################################################################################################
    
                ############################################################################################################################################################
                # Step-2) Now solving all other deterministic periods
                for t in T-1:-1:T-ch+2
                    # iterating over the last two retirement periods
                    for (ia, a) in enumerate(𝒢_a_det) # iterating over the bank balances after the c_t has been decided, i.e. aₜ
                        """
                        solve_3 innovation: added pension and ror heterogeneity
    
                        solve_4 innovation: added multiple tax regimes
                        """
                        if tax_regime == 1
                            m_plus = (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and capital income tax
                            C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                            Cstar_det[t, ia+1] = o*((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Optimal consumption today-Euler (Note: ia+1 because the first element is zero since we added a state representing zero assests aₜ = 0 correspoding to which cₜ = 0)
                        elseif tax_regime == 2
                            m_plus = (1 - τ_w)*(1 + (r_het[ir]*r_bar))*a + pen[ih] # cash-on-hand tomorrow after adjusting for the interest rate and wealth tax
                            C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                            Cstar_det[t, ia+1] = o*(((1 - τ_w)*(1 + (r_het[ir]*r_bar)))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Under wealth tax regime
                        else
                            m_plus = (1 + (r_het[ir]*r_bar))*a + pen[ih] # under bequest tax regime, kids pay taxes when inheritance is passed on
                            C_plus = interp_linear_1d_scalar(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus) # consumption tomorrow at the point mTmrw based on the policy function calculated in the last step
                            Cstar_det[t, ia+1] = o*(((1 + (r_het[ir]*r_bar)))*β*ψ[t+1]*(C_plus/o).^(-ρ) + (1 - ψ[t+1])*κ*(a + a̲).^(-γ))^(-1/ρ) # Under wealth tax regime
                        end
                        𝒢_M_det[t, ia+1]  =  a + Cstar_det[t, ia+1] # Endogenous grid for cash-on-hand grid of the deterministic periods < T 
                    end
                    
                end
                 # Append the policy function and endogenous grid to the list
                H_Cstar_det[ir, ih] = Cstar_det
                H_𝒢_M_det[ir, ih] = 𝒢_M_det
    
            end # loop over skill levels end
    
        end # loop over interest rates end
    
        #===================================================================
            Part-2:Stochastic, non-deterministic problem
            - Parents could still be alive and agents will be in the work force in the next period
            - Agents face income shocks and potentially bequest shocks, no mortality risk
        ====================================================================#
    
        ############################################################################################################################################################
        # 1) Loop over the interest rate assigned to the agent
        @threads for ir in 1:length(r_het)
            
            ############################################################################################################################################################
            # 2) Loop over skill levels
            for (ih, h) in enumerate(H)
            # @threads for ih in 1:length(H)
            #     h = H[ih]
                """
                Allocating storage to vector
                (i) Policy function: for a given agent specific rate of return r and  skill level h, Cstar is a function of:
                                        - zₜ (income shock) in period t (gridsize_z reflects the number of possible states for this variable) 
                                        - mₜ (market resources at hand) in period t (gridsize_m reflects the number of possible states for this variable)
                                        - 2 here represnts two states ϕₜ can take (1 means parents have died and kids have received bequests and 0 means otherwise)
                                        - mₜᵖ (market resources of parents) (gridsize_deterministic_m reflects the number of possible states for this variable). Note if parents have died then mₜᵖ = 0
                                        - market resources of parents further depend on parents skill type (coz of pensions dependence on permanent income) and their rate of return type (asset accumulation)
    
                (ii) Endogenous grid: for a given skill level h, 𝒢_M is a function of the states as defined in (i)
    
                Both of these would be later appended to list H_Cstar, and H_𝒢_MEn 
                """
    
                """
                solve_3 change: Addition to state space-(hₜᵖ, Rₜᵖ)- so state space goes from 5 to 7
                """
                Cstar_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
                𝒢_MEn_sto = zeros(Float64, T, gridsize_z, gridsize_m, 2,length(r_het), length(H),gridsize_deterministic_m)
    
                ############################################################################################################################################################
                # 3) Loop over last period productivity levels
                for (iz, z) in enumerate(𝒢_z)
                    # Gauss-Hermite draws
                    ez = exp.(σ_z.*sqrt(2).*x  .+ α.*z)   # e^{z_t} = np.exp(σ*np.sqrt(2)*x + rho*z_{t-1} )
                    ez_shock = vec(ez)  # S shock nodes
    
                    ############################################################################################################################################################
                    # 4) Loop backwards over time periods
                    for t in T-ch+1:-1:1  # iterating over the working period of agent's life
    
                        # with T = 6 and ch = 4 we have t = 3, 2, 1
                        A_max_h = h.*w.*sum(l[1:t]).*quantile(LogNormal(0, σ_z), 0.99) # the t times 99 percentil would have this amount of cash-on-hand to potentionally be saved
                        𝒢_a_h   = collect(range(10e-6, A_max_h, gridsize_m-1)) # Constant gridsize even though M_max_a_h changes with h and z
                        
                        ############################################################################################################################################################
                        # 5) Loop over the parents rate of return types
                        for (irp, rp) in enumerate(r_het)
    
                            ########################################################################################################################################################
                            # 6) Loop over the parents skill levels
                            for (ihp, hp) in enumerate(H)
    
                                Cstar_det = H_Cstar_det[irp, ihp] # policy function for deterministic periods for parents of agent i
                                𝒢_M_det = H_𝒢_M_det[irp, ihp] # endogenous grid for cash-on-hand for deterministic periods for parents of agent i
                                
                                ##########################################################################################################################################################
                                # 7) Loop over parents cash-on
                                for (imp, mp) in enumerate(𝒢_M_det[t+ch-1,:])  # parents are in the deterministic periods of life
                                    Cparents = Cstar_det[t+ch-1, imp] # Cstar[T-1] and Cstar[T-2] is independent of grandparents wealth, because they have died
                                    ap = mp - Cparents  # savings of parents
                                    if tax_regime == 1
                                        mp_plus = repeat([(1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under capital income tax regime.
                                    elseif tax_regime == 2
                                        mp_plus = repeat([(1 - τ_w)*(1 .+ (r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under wealth tax regime.
                                    else
                                        mp_plus = repeat([(1 .+ (r_het[ir]*r_bar))*ap], S)# cash-on-hand tomorrow for parents under bequest tax regime.
                                    end 
                                    b = mp_plus  # potential bequest
    
                                    ##########################################################################################################################################################
                                    # 8) Parents Dead or Alive?
                                    for φ in 1:2 # 1 means parents are alive and 2 means parents are dead
    
                                        #######################################################################################################################################################
                                            # 9) Loop over child savings
                                        for (ia, a) in enumerate(𝒢_a_h)
                                            # Note: rᵢaᵢ is the effective units of capital supplied by agents, i.e. the capital in efficiency units
                                            if tax_regime == 1
                                                m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 .+ (1 - τ_k)*(r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                                            elseif tax_regime == 2
                                                m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 - τ_w)*(1 .+ (r_het[ir]*r_bar))*a)' .+ (b .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest
                                            else
                                                m_plus = (((1 - τ_l)*(w*h*l[t+1].*ez_shock) .+ (1 .+ (r_het[ir]*r_bar))*a)' .+ (b*(1 - τ_b) .* [zeros(Float64, S) ones(Float64, S)])') # cash-on-hand tomorrow dim=[2,S] first row without bequest, second row with bequest. Note: kids pay the bequest taxes.
                                            end
    
                                            if φ == 1 # parents haven't died yet and we might get bequest tomorrow
                                                if t == T-ch+1 # t=3 (Age = 3)// we know our parents (if they are still alive) will die in t==4
                                                    # consumption tomorrow based on the policy function calculated in the last step. Notice mplus now includes parents market resources, coz it's the second row of the mplus vector
                                                    # Under bequest tax regime, bequest yaxes has been paid while computing market resources in the last step
                                                    C_plus = interp_linear_1d(𝒢_M_det[t+1,:], Cstar_det[t+1,:], m_plus[2,:]) 
                                                    # Note: (1 + (1 - τ_k)*(r_het[ir]*r_bar)) = R in the sense of a normal Euler equation
                                                    if tax_regime == 1
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (1 .- τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero
                                                    elseif tax_regime == 2
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .- τ_w)*(1 .+ (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # under wealth tax regime
                                                    else
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ( (1 .+ (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω , C_plus .^(-ρ)) ).^(-1/ρ)    # under capital income tax regime
                                                    end
    
                                                else # t=2,1 (Age = 2,1)
                                                    # parents wealth tomorrow 'mp_plus' can jump off the endogous grid 𝒢_M_det[t+ch,:]
                                                    # This is why we are doing a binary search on the grid and then take a weighted average of corresponding 
                                                    # optimal consumption tomorrow if parents survive
                                                    imp_plus_min = binary_search(1, gridsize_deterministic_m, 𝒢_M_det[t+ch ,:], mp_plus[1]) # between which two gridpoints does parents wealth fall?
                                                    imp_plus_max = imp_plus_min + 1
                                                
                                                    # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents survive.
    
                                                    # Note: 𝒢_MEn_sto[t+1, iz, : , 1, imp_plus_min], Cstar_sto[t+1,iz,:,1, imp_plus_min] comes from the step of backward induction.
                                                    #        In particular, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 1 (parents alive), and imp_plus_min (parents wealth) over the entire grid of mₜ₊₁
                                                    C_plus0_min = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_min], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_min], m_plus[1,: ]) # mplus[1,] is the first row of mplus, i.e. without bequest. So, kids market resources do not include bequests yet!
                                                    C_plus0_max = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : , 1, irp, ihp, imp_plus_max], Cstar_sto[t+1,iz,:,1, irp, ihp, imp_plus_max], m_plus[1,: ])
                                                    weight = (mp_plus[1] - 𝒢_M_det[t+ch, imp_plus_min])/(𝒢_M_det[t+ch, imp_plus_max] - 𝒢_M_det[t+ch, imp_plus_min]) # weight for the weighted average
                                                    C_plus0 = (1 - weight).*C_plus0_min + weight.*C_plus0_max # weighted average of the two consumption values
    
                                                    # calculation of consumption tomorrow given cash-on-hand tomorrow `m_plus` is parents have died.
    
                                                    # This time, they reflect the endogenous grid and policy function for the next period (t+1) given state iz, 2 (parents dead), and  since parents are dead, mₜ₊₁ᵖ = 0 => the first index of gridsize_deterministic_m should be used which is effectively zero!
    
                                                    C_plus1 = interp_linear_1d(𝒢_MEn_sto[t+1, iz, : ,2, irp, ihp , 1], Cstar_sto[t+1, iz, :, 2, irp, ihp, 1], m_plus[2,: ]) # parents are dead, kids receive bequests this period, so mplus[2,] is the second row of mplus, i.e. with bequest. So, kids market resources include bequests!
                                                    
                                                    # Note: C_plus0 and C_plus1 are both vectors of size S, coz interpolation is done at each of the S nodes of the GH quadrature coz m_plus[1,] and m_plus[2,] are both of vectors of dimension S
    
                                                    # Calculation of consumption today given expected consumption tomorrow.
                                                    #=
                                                    Now to take expectation of consumption tomorrow, we need to multiply the two vectors C_plus0 and C_plus1 with the quadrature weights ω
                                                    =#
                                                    exp_uprime = ψ[t+ch]*dot(ω ,(C_plus0.^(-ρ))) + (1 - ψ[t+ch])*dot(ω,(C_plus1.^(-ρ)))
                                                    if tax_regime == 1
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero
                                                    elseif tax_regime == 2
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 - τ_w)*(1 + (r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # under wealth tax regime
                                                    else
                                                        Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # under bequest tax regime
                                                    end
                                                    # Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] =  ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*exp_uprime)^(-1/ρ) # optimal consumption in stochastic period for given m, z and mp. Again ia+1 is there coz in the first index consumption is zero and savings are zero
    
                                                end
                                            
                                            else # φ = 2 => parents are dead, already received bequests and we will not get bequest tomorrow
                                                if t == T-ch+1 # t = 3 (Age = 3) then we have to use the deterministic grid coz the policy function next period is based off deterministic grid
                                                    C_plus = interp_linear_1d(𝒢_M_det[t+1,:],Cstar_det[t+1,:],m_plus[1,: ]) # # consumption tomorrow given cash-on-hand. m_plus[1, ] is used coz parents are dead so no addition of bequests to next periods market resources. They have already been added.
                                                else  # t = 2,1 (Age = 2,1) then we have to use the endogenous grid coz the policy function next period is based off endogenous grid
                                                    C_plus = interp_linear_1d(𝒢_MEn_sto[t+1,iz,:,2, irp, ihp,1],Cstar_sto[t+1,iz,:,2, irp, ihp,1],m_plus[1,: ]) # consumption tomorrow given cash-on-hand 
                                                end
                                                if tax_regime == 1
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (1 - τ_k)*(r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                                elseif tax_regime == 2
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 - τ_w)*(1 + (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                                else
                                                    Cstar_sto[t, iz, ia+1, φ, irp, ihp, imp] = ((1 + (r_het[ir]*r_bar))*β*ψ[t+1]*dot(ω, (C_plus).^(-ρ)))^(-1/ρ)
                                                end                                        
                                            end
    
                                            𝒢_MEn_sto[t, iz,ia+1, φ, irp, ihp, imp] = a + Cstar_sto[t, iz, ia+1, φ,irp, ihp, imp] # endogenous grid for cash-on-hand for stochastic periods < T-ch+1
                        
                                        
                                        end # loop over assets end
                    
                    
                                
                                    end # loop over parents dead or alive end
                    
                                
                                end # loop over parents cash-on-hand end
    
                            end  # loop over the parents skill levels end
    
    
                        end # loop over the parents rate of return types end
    
    
                    end # loop over time periods end
                    
    
    
                end # loop over last period productivity levels end
    
                # Appending the policy function and endogenous grid for cash-on-hand to the list for a given skill level h and interest rate r
                H_Cstar[ir, ih] = Cstar_sto
                H_𝒢_MEn[ir, ih] = 𝒢_MEn_sto 
    
            end  # loop over skill levels end
            
            # println("$( (ir) * 100 / length(r_het) )%")
    
        end # loop over interest rates end
    
        # Return (i and (ii)): policy function and deterministic grid for retirement periods
        #        ((iii) and (iv)): policy function and endogenous grid for before retirement periods 
        # println("Model is solved")
        return H_Cstar_det,H_𝒢_M_det,H_Cstar,H_𝒢_MEn  
    
    end
    
"""
sim_5 innovation: tauchen used to approximate the R_markov and r_het
"""
function sim_5(H_𝒢_M_det, H_Cstar_det, H_𝒢_MEn, H_Cstar, model_params, N, b_iter, toler; tax_regime = 1)
    """
    Addition to sim_3: - Modifying it based on the changes in solve_3
                        - Now calculating total pensions and total capital income taxes calculated from the model
                        - Also added labor income taxes (Assumptions: pensions are net of taxes. So, I did not deduct taxes from pensions)
                        - Added multiple tax regimes
    """

    """
    Inputs:
    - par: parameters
    - H_Cstar_det: policy function for deterministic periods (now skill and return specific)
    - H_𝒢_M_det:  cash-on-hand grid for deterministic periods (now skill and return specific)
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ,rᵖ, hᵖ ,mₜᵖ and return type r and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution
    - toler: tolerance level for convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    - gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """


    # # Unpacking parameters
    # T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    # τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params

    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
    ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params


    #=
    Using Tauchen method to discretize the AR(1) process for the return on wealth
    =#
    # mc_r = tauchen(n_r, ρ_r, σ_r, μ_r)
    # r_het = collect(mc_r.state_values)     # r_het of mc_r will be used everytime.
    # for i in 1:length(r_het)
    #     if r_het[i] < 0
    #         r_het[i] = 0.05 + 0.05*(i-1)
    #     end
    # end
    # R_markov = mc_r.p


    
    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ir, r) in enumerate(r_het) # loop over skills
        for (ih, h) in enumerate(H) 
            push!(hi_ri_children, repeat([(ir, ih)], floor(Int64, q_r[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H))) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(r_het))) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(Float64,T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings (or efficiency unit of capital supplied by agents)
    simZ  = zeros(Float64,T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of  efficiency adjusted labor hours) (not multiplied by w-then it would be labor income) 

    simMean = zeros(b_iter+1, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter+1, 1) # storage for std simM at retirement/ store it to evaluate convergence
    pen_tot = 0.0 # storage for total pension spending
    simTax = 0.0 # storage for total tax revenue
        

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation


    temp = 0 # keeping track of the no.of iterations
    has_converged = false # boolean to check convergence
    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    while temp < b_iter && !has_converged

        simTax = 0.0 # reset total tax revenue
        
        temp += 1  # rolling over the no.of iterations
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [(simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]
        

        ri_children = [item[1] for item in hi_ri_children] # index of rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # index of skill level of children
        h_children = H[hi_children] # from index to explicit h value
        r_children = r_het[ri_children] # from index to explicit r value

        ri_parents = [item[1] for item in hi_ri_parents] # index of rate of return of parents
        hi_parents = [item[2] for item in hi_ri_parents] # index of skill level of parents
        h_parents = H[hi_parents] # from index to explicit h value
        r_parents = r_het[ri_parents] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = (1 - τ_l).*w.*simY[1,:] # Cash-on-hand at birth
        simTax    += τ_l*w*sum(simY[1,:]) # Total labor income tax at birth


        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            """
            Coz of persistent nature of productivity shocks this loop cannot be parallelized
            - new productivity shock is dependent on the previous period's productivity shock
            """
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:])
                # simTax     += τ_l*w*sum(simY[t+1,:]) # Total labor income tax in year t for all individuals
            end

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            #for (i, h) in enumerate(h_children)
            @threads for i in 1:length(h_children)
                h = h_children[i]
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead) while in DOA matrix they are 0 and 1 resp.


                # Selcting state specific (H = h, R = r) policy function and endogenous grid for parents
                𝒢_M_det = H_𝒢_M_det[hi_ri_parents[i]...]
                Cstar_det = H_Cstar_det[hi_ri_parents[i]...]

                # Selecting state specific (H = h, R = r) policy function and endogenous grid for kids
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                # index for parents return and skill type
                irp = ri_parents[i]
                ihp = hi_parents[i]
                
                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the guess of the parent of i from the previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i])
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp, ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. 
                    # If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    # simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. 
                    
                    if tax_regime == 1
                        simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    elseif tax_regime == 2
                        simB[t, i] = JustDead[i,t+ch]*((1 - τ_w)*(1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    else
                        simB[t, i] = JustDead[i,t+ch]*((1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. Under bequest tax regime, parents don't pay bequest tax. Kids pay when they receive bequests.
                    end

                    # IF parents are alive they pay capital income tax/wealth tax on their savings
                    if φi == 1
                        if tax_regime == 1
                            simTax +=  τ_k*(r_het[irp]*r_bar)*(mp - Cparents) # capital income tax of parents//parent's don't pay labor income taxes either
                        elseif tax_regime == 2
                            simTax +=  τ_w*(1 + r_het[irp]*r_bar)*(mp - Cparents) # wealth tax of parents// parents don't pay labor income taxes either
                        else
                            simTax += 0 # parents don't pay bequest tax when they are alive or dead// parents don't pay labor income taxes either
                        end
                    end

                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                if tax_regime == 1
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (1 - τ_k)*(r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_l*w*sum(simY[t+1,i]) +  τ_k*(r_children[i]*r_bar)*(simM[t,i] - simC[t,i]) # Labor income taxes and capital income taxes
                    
                elseif tax_regime == 2
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 - τ_w)*(1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_l*w*sum(simY[t+1,i]) + τ_w*(1 + r_children[i]*r_bar)*(simM[t,i] - simC[t,i])
                else
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + (1 - τ_b)*simB[t,i] 
                    simTax += τ_l*w*sum(simY[t+1,i]) + τ_b*simB[t,i] # bequest taxes
                end
                

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            """
            If household supply efficient units of capital to firms, then the question is 
            whether the below should be augmented by (1 + r_children[i])*simM[t,:] - simC[t,:] 
            to reflect efficient units of capital supplied.

            The answer is no, since simM[t,:] is the cash-on hand of hh, and that is essentially the efficient units of capital.
            """
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[temp+1] = mean(MPguess)  # mean of the joint distribution of age and wealth
        simStd[temp+1]  = std(MPguess) # std of the joint distribution of age and wealth

        # Check convergence in the wealth distribution
        if abs(simMean[temp+1] - simMean[temp]) < toler && abs(simStd[temp+1] - simStd[temp]) < toler
            has_converged = true
            println("Convergence in the wealth distribution is achieved after $temp iterations")
        end
        
        #println("$( (temp) * 100 / b_iter )%")

    end # loop over iterations to check convergence in the wealth distribution end
    # Total Wealth of the living
    totA = sum((simA[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # Total bequest
    totB = sum(simB)
    # Bequest-to-wealth ratio
    BtoA = totB / totA
    # pension spending
    pen_total = sum(pen.*(0.2)*N)
    # total labor of the living
    totL = sum((simY[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # total output
    if totA >0 && totL >0
        Y = A*(totA^α_k)*(totL^(1-α_k)) # total output
    else
        Y = 0.000001
    end
    # capital-output ratio
    KtoY = totA/Y
    # capital-labor ratio
    KtoL = totA/totL
    
    println("Model is simulated")
    gini, P60P80 = Moments_1(simM, simA, DOA, model_params)
    println("Gini coefficient is $gini")
    # println("P60P80 is $P60P80")
    # println("BtoA is $BtoA")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    r_children = r_het[ri_children]  # from index to explicit r value
    #h_children = H[hi_children]  # from index to explicit h value

    # Calculating the mean of the rate of return of agents after convergence
    r_annual =  (r_children .* r_bar .+  1).^(1/12)
    r_mean_annual = mean(r_annual)
    # r_std_annual  = std(r_children .* r_bar)
    
    return simY, simZ, simM, simC, simA, BtoA, simMean, simStd ,hi_children, ri_children, DOA, r_annual, r_mean_annual, pen_total, simTax, KtoY, KtoL # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

end





function value_func_det(H_𝒢_M_det, H_Cstar_det,model_params, age, m, r_type, h; tax_regime = 1, only_bequest = 0)
    """
    Inputs: 
    - H_𝒢_M_det: endogenous grid of deterministic market resources
    - H_Cstar_det: policy function for deterministic periods
    - model_params: dictionary of model parameters
    - age: age at which the value function is to be calculated
    - m: market resources-state variable
    - r: rate of return type-state variable
    - h: skill type-state variable

    Outputs:
    - Vstar_det_t: value function at age t
    """
    if age < 4 # throw an error if the age is less than 4
        error("Age cannot be less than 4 for deterministic periods.")
    end

    Vstar_t = 0.0

    # Unpacking the parameters
    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
    ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    # Defining the utility function
    u(c) = (c^(1 - ρ))/(1 - ρ)
    v(b) = ((b + a̲)^(1 - γ))/(1 - γ)

    # survival probability next period
    surv = ψ[age+1]

    # Note: All state variables are deterministic after agents are retired. So, we do not need any transition matrix for the state variables.

    #= Note: The state variables in deterministic periods are:
    (a) m: market resources
    (b) r: rate of return type
    (c) h: skill type
    =#
    ir = findall(x -> x == r_type, r_het)[1] # index of the rate of return type in the array of rate of return types
    ih = findall(x -> x == h, H)[1] # index of the skill type in the array of skill types

    
    # At the given ir and ih, find the associated policy function and endogenous grid
    𝒢_M_det = H_𝒢_M_det[ir, ih]
    Cstar_det = H_Cstar_det[ir, ih]

    
    
    # Now interpolating optimal consumption response based on the closest point on the endogenous Grid
    # conditional on age
    C_star = interp_linear_1d_scalar(𝒢_M_det[age,:], Cstar_det[age,:], m) # Optimal current consumption
    a = m - C_star # Optimal savings

    

    # Now finding next periods market resources based on tax regime we are in
    if tax_regime == 1
        m_plus = (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + pen[ih]
    elseif tax_regime == 2
        m_plus = m_plus = (1 - τ_w)*(1 + (r_het[ir]*r_bar))*a + pen[ih]
    else
        m_plus = (1 + (r_het[ir]*r_bar))*a + pen[ih]
    end

    if age == T
        Vstar_t = u(C_star) + v(a)
    else
        Vstar_t = u(C_star) + β*( surv*value_func_det(H_𝒢_M_det, H_Cstar_det, model_params, age + 1, m_plus, r_type, h) + (1 - surv)*v(m_plus)) 
    end

    return Vstar_t

    if age == T && only_bequest == 1
        return v(a)
    elseif only_bequest == 1
        return (1 - surv)*v(m_plus)
    else
        return Vstar_t
    end

end

# Function to compute age specific transition matrix

function compute_transition(model_params, age; method = 1)
    """
    Inputs:
    - model_params: dictionary of model parameters
    - age: age at which the transition matrix is to be calculated (Needs to be b/w 1 to ch-1)
           (coz agents only receive income and bequest shocks when they are active in the labor market)
    - method: method to compute the transition matrix over z-states, either "rouwenhorst" (1) or "tauchen" (2)

    Outputs:
    - zϕ_state: combined state space of z and ϕ
    - Pzϕ: transition matrix over z and ϕ states
    """

    """
    Ergodic Distribution of z_t is:

    z ≈ N(0, σ²/(1 - α²))
    """

    # Throw an error if age > 3
    if age > model_params.ch - 1
        error("Age cannot be greater than $(ch - 1) for stochastic periods.")
    end

    # Unpacking the parameters
    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
    ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    #= First we create a transition matrix over z-states
    For that, we use tauchen method to create a transition matrix over z-states
    Note: we only use transition matrix over z-states not the state values from tauchen routine
          coz state values are already defined in 𝒢_z
    =#
    if method == 1
        Pz = rouwenhorst(gridsize_z, α, σ_eps, 0.0).p
    else
        Pz = tauchen(gridsize_z, ρ, σ_eps, 0.0).p
    end

    # Second we create a transition matrix over ϕ states which are age dependent
    ϕ_state = [1, 2]  # 1 means parents are alive and 2 means they are dead

    # When kids are of age 1, next period their parents will die with probability 0.17
    if age == 1
        Pϕ = [0.83 0.17; 0.0 1.0]

    # When kids are of age 2, next period their parents will die with probability 0.42
    elseif age == 2
        Pϕ = [0.58 0.42; 0.0 1.0]

    # When kids are of age 3 and greater, next period their parents will die with probability 1
    else
        Pϕ = [0.0 1.0; 0.0 1.0]
    end

    # Now combining the states of z and ϕ
    zϕ_state = [(i, j) for i in 𝒢_z, j in ϕ_state]
    # Turn it into a vector
    zϕ_state = vec(xx)


    # Combining the transition matrices over z and ϕ states
    Pzϕ = zeros(gridsize_z*length(ϕ_state), gridsize_z*length(ϕ_state))

    for (i, zϕ) in enumerate(zϕ_state)
        z, ϕ = zϕ
        z_index = findall(x -> x == z, 𝒢_z)[1]
        ϕ_index = findall(x -> x == ϕ, ϕ_state)[1]
        for (j, zϕ_next) in enumerate(zϕ_state)
            z_next, ϕ_next = zϕ_next
            z_next_index = findall(x -> x == z_next, 𝒢_z)[1]
            ϕ_next_index = findall(x -> x == ϕ_next, ϕ_state)[1]
            Pzϕ[i, j] = Pz[z_index, z_next_index]*Pϕ[ϕ_index, ϕ_next_index]
        end
    end

    return zϕ_state ,Pzϕ
end



function value_func_sto(H_𝒢_M_det, H_Cstar_det,H_𝒢_M_sto, H_Cstar_sto, model_params, age, m, r_type,h,z_state, ϕ_state, parents_m, parents_r, parents_h; tax_regime = 1, only_bequest = 0)
        
    """
    Inputs: 
    - H_𝒢_M_det: endogenous grid of deterministic market resources
    - H_Cstar_det: policy function for deterministic periods
    - H_𝒢_M_sto: endogenous grid of stochastic market resources
    - H_Cstar_sto: policy function for stochastic periods
    - model_params: dictionary of model parameters
    - age: age at which the value function is to be calculated
    - m: market resources-state variable
    - r: rate of return type-state variable
    - h: skill type-state variable
    - z_state: productivity state variable
    - ϕ_state: bequest state variable
    - parents_m: parents market resources
    - parents_r: parents rate of return type
    - parents_h: parents skill type

    Outputs:
    - Vstar_det_t: value function at age t
    """
    Random.seed!(1234)

    # Unpacking the parameters
    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
    ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params

    if age == 1
        ϕ_state = 1 # parents are alive when agents are of age 1
    elseif age > T - ch + 1
        ϕ_state = 2 # parents are dead when agents are of age 4 and above
    else
        ϕ_state = ϕ_state # parents are alive or dead based on the input ϕ_state
    end

    Vstar_t = 0.0

    

    # Defining the utility function
    u(c) = (c^(1 - ρ))/(1 - ρ)
    v(b) = ((b + a̲)^(1 - γ))/(1 - γ)

    # survival probability next period
    surv = ψ[age+1]


    # If age is less than ch = 4 (i.e. agents are active in labor market then we use stochastic policy functions)
    if age < ch
        # Unpacking the z_state and ϕ_state and the aggregate transition_matrix
        zϕ_state, Pzϕ = compute_transition(model_params, age)

        # Finding index of r_het and H in the array of r_het and H
        ir = findall(x -> x == r_type, r_het)[1] # index of the rate of return type in the array of rate of return types
        ih = findall(x -> x == h, H)[1] # index of the skill type in the array of skill types
        iz = findall(x -> x == z_state, 𝒢_z)[1] # index of the productivity state in the array of productivity states
        irp = findall(x -> x == parents_r, r_het)[1] # index of the rate of return type in the array of rate of return type for parents
        ihp = findall(x -> x == parents_h, H)[1] # index of the skill type in the array of skill type for parenrs
        
        𝒢_M_det = H_𝒢_M_det[irp, ihp] # Parents endogenous grid
        Cstar_det = H_Cstar_det[irp, ihp] # Parents policy function

        𝒢_M_sto = H_𝒢_M_sto[ir, ih] # kids endogenous grid
        Cstar_sto = H_Cstar_sto[ir, ih] # kids policy function


        imp = binary_search(1, gridsize_m, 𝒢_M_det[age+3,:], parents_m) # finding the closest point on the endogenous grid 
        mp  = 𝒢_M_det[age+3,imp] # parents market resources
        # imp = findall(x -> x == parents_m, 𝒢_m_det)[1] # index of the parents market resources in the array of market resources

        # Now with all the states and associated indices, we can find the optimal consumption and savings
        C_star = interp_linear_1d_scalar(𝒢_M_sto[age, iz,:,ϕ_state, irp, ihp, imp], Cstar_sto[age, iz,:,ϕ_state, irp, ihp, imp], m) # Optimal current consumption
        a = m - C_star # Optimal savings

        
        # Now we need to first find next period z and ϕ states based on the current z and ϕ states and transition_matri
        current_zϕ = (z_state, ϕ_state)
        current_zϕ_index = findall(x -> x == current_zϕ, zϕ_state)[1]
        transition_prob = Pzϕ[current_zϕ_index, :]
        next_zϕ_index = sample(1:length(zϕ_state), Weights(transition_prob))
        z_next, ϕ_next = zϕ_state[next_zϕ_index]

        # If ϕ_state = 2, and agents current age is strictly less than 3 (coz parents policy functions are incremented by 3 years)
        # then we have to compute the bequests and add it to the next period's market resources, otherwise we find the market resources of parents next period
        if ϕ_next == 2 
            # Parents have died and kids receive bequests. bequests will be assets - consumption of parents after they have died
            Cparents = interp_linear_1d_scalar(𝒢_M_det[age+3,:], Cstar_det[age+3,:], mp) # Optimal consumption of parents; age difference b/w parents and kids is 3 years
            if tax_regime == 1
                bequest = ((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
            elseif tax_regime == 2
                bequest = ((1 - τ_w)*(1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
            else
                bequest = ((1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. Under bequest tax regime, parents don't pay bequest tax. Kids pay when they receive bequests.
            end
            # Parents die next period and kids receive bequests. After that parents market resources will be zero. So, we set mp_next = 0
            mp_next = 0.0
        else
            Cparents = interp_linear_1d_scalar(𝒢_M_det[age+3,:], Cstar_det[age+3,:], mp)
            if tax_regime == 1
                mp_next = ((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) + pen[ihp] 
            elseif tax_regime == 2
                mp_next = ((1 - τ_w)*(1 + (r_het[irp]*r_bar)))*(mp - Cparents) + pen[ihp] 
            else
                mp_next = ((1 + (r_het[irp]*r_bar)))*(mp - Cparents) + pen[ihp] 
            end  
            bequest = 0.0
        end
    
        # Now finding next periods market resources based on tax regime we are in
        if tax_regime ==1
            m_plus = (1 - τ_l)*w*l[age+1]*h*exp(z_next) + (1 + (1 - τ_k)*(r_het[ir]*r_bar))*a + bequest
        elseif tax_regime == 2
            m_plus = (1 - τ_l)*w*l[age+1]*h*exp(z_next) + (1 - τ_w)*(1 + (r_het[ir]*r_bar))*a + bequest
        else
            m_plus = (1 - τ_l)*w*l[age+1]*h*exp(z_next) + (1 + (r_het[ir]*r_bar))*a + (1 - τ_b)*bequest
        end

        if age < ch-1
            Vstar_t = u(C_star) + β*( surv*value_func_sto(H_𝒢_M_det, H_Cstar_det, H_𝒢_M_sto, H_Cstar_sto, model_params, age + 1, m_plus, r_type, h, z_next, ϕ_next, mp_next, parents_r, parents_h) + (1 - surv)*v(m_plus)) 
        else
            Vstar_t = u(C_star) + β*( surv*value_func_det(H_𝒢_M_det, H_Cstar_det, model_params, age + 1, m_plus, r_type, h) + (1 - surv)*v(m_plus)) 
        end

        if only_bequest == 1
            return (1 - surv)*v(m_plus)
        else
            return Vstar_t
        end

    else # when agents are of age t = 4, 5, 6 then we simply use the value_func_deterministic function
        Vstar_t = value_func_det(H_𝒢_M_det, H_Cstar_det, model_params, age, m, r_type, h; only_bequest = only_bequest)
        return Vstar_t
    end

end

# value_func_sto(𝒢_M_det_1, Cstar_det_1, H_𝒢_MEn_1, H_Cstar_1, params, 6, params.𝒢_m_det[8], 
# params.r_het[2], params.H[3], params.𝒢_z[10], 1, params.𝒢_m_det[18], params.r_het[4], params.H[3])




"""
sim_5 innovation: tauchen used to approximate the R_markov and r_het
"""
function sim_6(H_𝒢_M_det, H_Cstar_det, H_𝒢_MEn, H_Cstar, model_params, N, b_iter, toler; tax_regime = 1)
    """
    Addition to sim_3: - Modifying it based on the changes in solve_3
                        - Now calculating total pensions and total capital income taxes calculated from the model
                        - Also added labor income taxes (Assumptions: pensions are net of taxes. So, I did not deduct taxes from pensions)
                        - Added multiple tax regimes
    """

    """
    Inputs:
    - par: parameters
    - H_Cstar_det: policy function for deterministic periods (now skill and return specific)
    - H_𝒢_M_det:  cash-on-hand grid for deterministic periods (now skill and return specific)
    - H_Cstar: policy function for stochastic periods (i.e. policy function for a given z, φ,rᵖ, hᵖ ,mₜᵖ and return type r and skill level h)
    - H_𝒢_MEn: endogenous grid for stochastic periods
    - N: simulated number of families
    - b_iter: number of iterations for the to check convergence in the wealth distribution
    - toler: tolerance level for convergence in the wealth distribution

    Outputs:
    - m: simulated wealth distribution
    - gini: gini coefficient of the simulated wealth distribution
    - distribution of consumption, bequests, assets and cash-on-hand
    """


    # # Unpacking parameters
    # T, r, ch, o, δ, α_k, β, r_bar, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, τ_k,
    # τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand  = model_params

    T, r, ch, o, δ, α_k, β, r_bar, A, w, ρ, γ, a̲, κ, σ_eps, α, σ_z, S,ψ, l, quintiles_income, q, q_r, H, P_markov, r_het, 
    ρ_r, μ_r, σ_r, n_r, τ_k, τ_l, τ_w, τ_b, R_markov, pen, M_max, gridsize_m, gridsize_deterministic_m, gridsize_z, 
    𝒢_z, 𝒢_m_det, 𝒢_a_det, k_l_demand = model_params


    #= Initiating a 8-dimensional array which will store the distribution of people in different states of the world at the time of the birth.
    The dimensions are:
    1st dimesnion: agent's rate of return type-rᵢ
    2nd dimension: agent's skill type-hᵢ
    3rd dimension: agent's productivity type-zᵢ
    4th dimension: agent's bequest status-φᵢ
    5th dimension: agent's market resources-mₜᵢ
    6th dimension: agent's parents' market resources-mₜₚᵢ
    7th dimension: agent's parents' rate of return type-rᵖᵢ
    8th dimension: agent's parents' skill type-hᵖᵢ

    So, dist_birth[rᵢ, hᵢ, zᵢ, φᵢ, mₜᵢ, mₜₚᵢ, rᵖᵢ, hᵖᵢ] will give the number of agents born in the state (rᵢ, hᵢ, zᵢ, φᵢ, mₜᵢ, mₜₚᵢ, rᵖᵢ, hᵖᵢ)
    =#
    dist_birth  = Array{Float64, 8}(undef, length(r_het), length(H), length(𝒢_z), 2, gridsize_m, gridsize_m, length(r_het), length(H))

    #=
    Using Tauchen method to discretize the AR(1) process for the return on wealth
    =#
    # mc_r = tauchen(n_r, ρ_r, σ_r, μ_r)
    # r_het = collect(mc_r.state_values)     # r_het of mc_r will be used everytime.
    # for i in 1:length(r_het)
    #     if r_het[i] < 0
    #         r_het[i] = 0.05 + 0.05*(i-1)
    #     end
    # end
    # R_markov = mc_r.p


    
    # Setting the seed
    Random.seed!(2022)

    # Allocating skill and rate of return types to simulated agents/ each skill & ror should be represented according to pop share par["q"]
    hi_ri_children = [ ]
    for (ir, r) in enumerate(r_het) # loop over skills
        for (ih, h) in enumerate(H) 
            push!(hi_ri_children, repeat([(ir, ih)], floor(Int64, q_r[ir]*q[ih]*N))) # append the skill and ror type to the list according to the population share
        end
    end

    hi_ri_children = vcat(hi_ri_children...) # convert the list to a vector
    mc_h =  MarkovChain(P_markov,collect(1:length(H))) # create a markov chain method based on P_markov to be used later.
    mc_r =  MarkovChain(R_markov,collect(1:length(r_het))) # create a markov chain method based on R_markov to be used later.

    # PreAllocation
    N = length(hi_ri_children) # number of simulated agents
    MPguess = zeros(Float64,T+1, N)  # guess cash-on-hand distribution
    simM  = fill(NaN, T+1, N) # storage for the simulation of cash-on-hand
    simC  = fill(NaN, T, N) # storage for the simulation of consumption
    simB  = fill(NaN, T, N) # storage for the simulation of bequests
    simA  = zeros(T+1, N)   # storage for the simulation of savings (or efficiency unit of capital supplied by agents)
    simZ  = zeros(Float64,T+1, N)   # storage for the simulation of the productivity parameter z
    simY  = zeros(T+1, N)   # storage for the simulation of  efficiency adjusted labor hours) (not multiplied by w-then it would be labor income) 

    simMean = zeros(b_iter+1, 1) # storage for mean simM at retirement/ store it to evaluate convergence
    simStd  = zeros(b_iter+1, 1) # storage for std simM at retirement/ store it to evaluate convergence
    pen_tot = 0.0 # storage for total pension spending
    simTax = 0.0 # storage for total tax revenue
        

    JustDead, DOA =  simMortality(N, ψ) # simulate mortality for all individuals in the generation

    temp = 0 # keeping track of the no.of iterations
    has_converged = false # boolean to check convergence
    #=======================================================================================================================
    # 1) Loop over iterations to check convergence in the wealth distribution
    =======================================================================================================================#
    while temp < b_iter && !has_converged

        simTax = 0.0 # reset total tax revenue
        dist_birth .= 0.0 # reset the distribution of agents at birth
        
        temp += 1  # rolling over the no.of iterations
        # Filling out the skill level of children
        h_children = zeros(N)
        r_children = zeros(N)
        hi_ri_parents = hi_ri_children # Initializing // Children will also become parents

        # Skills transmission from parents to kids using Markov matrix P_markov
        # And rate of return transmission from parents to kids using Markov Matrix R_markov
        hi_ri_children = [(simulate(mc_r, 2, init = state[1])[2], simulate(mc_h, 2, init = state[2])[2]) for state in hi_ri_parents]
        

        ri_children = [item[1] for item in hi_ri_children] # index of rate of return of children
        hi_children = [item[2] for item in hi_ri_children] # index of skill level of children
        h_children = H[hi_children] # from index to explicit h value
        r_children = r_het[ri_children] # from index to explicit r value

        ri_parents = [item[1] for item in hi_ri_parents] # index of rate of return of parents
        hi_parents = [item[2] for item in hi_ri_parents] # index of skill level of parents
        h_parents = H[hi_parents] # from index to explicit h value
        r_parents = r_het[ri_parents] # from index to explicit r value

        # Initialize productivity and cash-on-hand in period t=1
        simZ[1,:] = rand(Normal(0, σ_z), N) # From the ergodic distribution of z
        simY[1,:] = l[1].*h_children.*exp.(simZ[1,:]) # # E[y] = exp(μ + σ_z**2/2) // Initial Productivity from Ergodic Dist.
        simM[1,:] = (1 - τ_l).*w.*simY[1,:] # Cash-on-hand at birth
        simTax    += τ_l*w*sum(simY[1,:]) # Total labor income tax at birth
        

        #=======================================================================================================================
        # 2) Loop over time periods of life
        =======================================================================================================================#
        for t in 1:T
            # draw productivity shock in the next period
            """
            Coz of persistent nature of productivity shocks this loop cannot be parallelized
            - new productivity shock is dependent on the previous period's productivity shock
            """
            if t < r # only compute shocks for periods in the labor market
                #simZ[t+1,:] = [rand(Normal(α * simZ[t, i], σ_eps)) for i in 1:length(simZ[t, :])] # From the conditional distribution of z]
                simZ[t+1,:] = [rand(Normal(α * item, σ_eps)) for item in simZ[t, :]] # From the conditional distribution of z
                simY[t+1,:] = l[t+1].*h_children.*exp.(simZ[t+1,:])
                # simTax     += τ_l*w*sum(simY[t+1,:]) # Total labor income tax in year t for all individuals
            end
            

            #=======================================================================================================================
            # 3) Loop over children-parent relation
            =======================================================================================================================#
            #for (i, h) in enumerate(h_children)
            @threads for i in 1:length(h_children)
                h = h_children[i]
                # the bequest shock
                # Since there is a fixed gap of age between parents and children (when parents are age ch (4), then kids enter the economy), we can use the same index + fixed constant (t +ch-1) to see whether parents are alive or dead
                # For instance when kids age: t = 1 then parents age = 4 (t + ch-1), then we see the DOA matrix which tells us whether parents are dead or alive in all periods and is constructed using φ
                φi = DOA[i,t+ch-1] + 1  # look up if parents are dead. 1 is added coz the states are 1 (alive) and 2 (dead) while in DOA matrix they are 0 and 1 resp.


                # Selcting state specific (H = h, R = r) policy function and endogenous grid for parents
                𝒢_M_det = H_𝒢_M_det[hi_ri_parents[i]...]
                Cstar_det = H_Cstar_det[hi_ri_parents[i]...]

                # Selecting state specific (H = h, R = r) policy function and endogenous grid for kids
                𝒢_MEn_sto = H_𝒢_MEn[hi_ri_children[i]...] # choosing endogenous grid (this is a function of state space) for cash-on-hand for stochastic periods for child with skill level h and rate of return r
                Cstar_sto = H_Cstar[hi_ri_children[i]...] # choosing policy function (this is a function of state space) for consumption for stochastic periods for child with skill level h and rate of return r

                # index for parents return and skill type
                irp = ri_parents[i]
                ihp = hi_parents[i]
                
                if t <= T-ch+1 # parents of i could still be alive when he's of age = 1,2, 3
                    mp = MPguess[t+ch-1, i] # cash-on-hands of parents of i

                    # Binary search for Parents Cash-on-hand
                    ip_min = binary_search(1, gridsize_m, 𝒢_M_det[t+ch-1,:], mp) # mp is the cash-on-hand  of the parent of i from the cash-on-hand distribution from previous iteration, and using endogenous grid of parents cash-on-hand we find the index closest to that point    
                    ip_max = ip_min + 1

                    # Binary search for Child productivity
                    iz_min = binary_search(1, gridsize_z, 𝒢_z, simZ[t, i]) # This is the index on productivity grid closest to the drawn shock
                    iz_max = iz_min + 1

                    # First step: varying Z given ip_min and ip_max
                    if ip_min == gridsize_deterministic_m && iz_min == gridsize_z
                        simC[t,i] = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])

                    elseif ip_min == gridsize_deterministic_m && iz_min < gridsize_z
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi, irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC[t,i] = simC_min*(1-weight_Z) + simC_max*weight_Z

                    elseif ip_min < gridsize_deterministic_m && iz_min == gridsize_z
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        simC_min = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp, ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC[t,i] = simC_min*(1-weight) + simC_max*weight
                    else
                        weight_Z = (simZ[t,i] - 𝒢_z[iz_min])/(𝒢_z[iz_max] - 𝒢_z[iz_min])
                        weight = (mp - 𝒢_M_det[t+ch-1,ip_min])/(𝒢_M_det[t+ch-1,ip_max] - 𝒢_M_det[t+ch-1,ip_min])
                        # First Stap: Varying Z for given P   
                        simC_min_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_min],simM[t,i])
                        simC_max_Z1 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_min],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_min],simM[t,i])  
                        simC_Z1 = (1-weight_Z)*simC_min_Z1 + weight_Z*simC_max_Z1 
                        simC_min_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_min,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_min,:,φi,irp, ihp,ip_max],simM[t,i])
                        simC_max_Z2 = interp_linear_1d_scalar(𝒢_MEn_sto[t,iz_max,:,φi,irp, ihp,ip_max],Cstar_sto[t,iz_max,:,φi,irp, ihp,ip_max],simM[t,i])  
                        simC_Z2 = (1-weight_Z)*simC_min_Z2 + weight_Z*simC_max_Z2 

                        # Second step: Interpolating the two new points over ip_min, ip_max
                        simC[t,i] = simC_Z1*(1-weight) + simC_Z2*weight   

                    end

                    Cparents = interp_linear_1d_scalar(𝒢_M_det[t+ch-1,:],Cstar_det[t+ch-1,:],mp) # consumption of parents

                    # Note that the R.H.S. is only +ve when parents are dead. And only during that period, kids receive bequests.
                    # `JustDead`: This matrix indicates the period in which each individual dies. If an individual dies in a particular period, that period will have a '1', and all other periods for that individual will have '0'. 
                    # If an individual is still alive at the end of the simulation, all periods except the last period for that individual will be '0'.
                    # So, if parents die before turning t = 6, then kids receive accidental bequests, and if they die in period 6, then kids receive voluntary bequests.
                    # simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. 
                    
                    if tax_regime == 1
                        simB[t, i] = JustDead[i,t+ch]*((1 + (1 - τ_k)*(r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    elseif tax_regime == 2
                        simB[t, i] = JustDead[i,t+ch]*((1 - τ_w)*(1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents.
                    else
                        simB[t, i] = JustDead[i,t+ch]*((1 + (r_het[irp]*r_bar)))*(mp - Cparents) # bequests of parents. Under bequest tax regime, parents don't pay bequest tax. Kids pay when they receive bequests.
                    end

                    # IF parents are alive they pay capital income tax/wealth tax on their savings
                    if φi == 1
                        if tax_regime == 1
                            simTax +=  τ_k*(r_het[irp]*r_bar)*(mp - Cparents) # capital income tax of parents//parent's don't pay labor income taxes either
                        elseif tax_regime == 2
                            simTax +=  τ_w*(1 + r_het[irp]*r_bar)*(mp - Cparents) # wealth tax of parents// parents don't pay labor income taxes either
                        else
                            simTax += 0 # parents don't pay bequest tax when they are alive or dead// parents don't pay labor income taxes either
                        end
                    end

                else # parents are dead for sure // when kids are of age  = 4,5,6
                    simC[t,i] = interp_linear_1d_scalar(𝒢_M_det[t,:],Cstar_det[t,:],simM[t,i])
                    simB[t,i] = 0.0
                end

                # cash-on-hand tomorrow. Note: r_children[i] is the rate of return of the child and varies across children
                if tax_regime == 1
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (1 - τ_k)*(r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_l*w*sum(simY[t+1,i]) +  τ_k*(r_children[i]*r_bar)*(simM[t,i] - simC[t,i]) # Labor income taxes and capital income taxes
                    
                elseif tax_regime == 2
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 - τ_w)*(1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + simB[t,i]
                    simTax += τ_l*w*sum(simY[t+1,i]) + τ_w*(1 + r_children[i]*r_bar)*(simM[t,i] - simC[t,i])
                else
                    simM[t+1,i] =  (1 - τ_l)*w*simY[t+1,i] + (1 + (r_children[i]*r_bar))*(simM[t,i] - simC[t,i]) + (1 - τ_b)*simB[t,i] 
                    simTax += τ_l*w*sum(simY[t+1,i]) + τ_b*simB[t,i] # bequest taxes
                end

                # Distribution of agents at birth
                if t == 1
                    im = binary_search(1, gridsize_m, 𝒢_M_det[t,:], simM[t,i]) # index of cash-on-hand of the child
                    dist_birth[ri_children[i], hi_children[i], iz_min, φi, im, ip_min, ri_parents[i], hi_parents[i]] += 1
                end

            end # loop over children-parent relation end

            #simM[t+1,:] =  w*simY[t+1,:] + R*(simM[t,:] - simC[t,:]) + simB[t,:]
            """
            If household supply efficient units of capital to firms, then the question is 
            whether the below should be augmented by (1 + r_children[i])*simM[t,:] - simC[t,:] 
            to reflect efficient units of capital supplied.

            The answer is no, since simM[t,:] is the cash-on hand of hh, and that is essentially the efficient units of capital.
            """
            simA[t+1,:] = simM[t,:] - simC[t,:]   
            
        end  # loop over time periods of life end

        MPguess = simM # update guess for cash-on-hand distribution
        JustDead, DOA = simMortality(N, ψ) # simulate mortality for all individuals in the generation (new bequest shock)

        # Compute mean and std of cash-on-hand at retirement
        simMean[temp+1] = mean(MPguess)  # mean of the joint distribution of age and wealth
        simStd[temp+1]  = std(MPguess) # std of the joint distribution of age and wealth

        # Check convergence in the wealth distribution
        if abs(simMean[temp+1] - simMean[temp]) < toler && abs(simStd[temp+1] - simStd[temp]) < toler
            has_converged = true
            println("Convergence in the wealth distribution is achieved after $temp iterations")
        end
        
        #println("$( (temp) * 100 / b_iter )%")

    end # loop over iterations to check convergence in the wealth distribution end
    # Total Wealth of the living
    totA = sum((simA[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # Total bequest
    totB = sum(simB)
    # Bequest-to-wealth ratio
    BtoA = totB / totA
    # pension spending
    pen_total = sum(pen.*(0.2)*N)
    # total labor of the living
    totL = sum((simY[2:T+1, :]') .* (1 .- DOA[:, 1:T]))
    # total output
    if totA >0 && totL >0
        Y = A*(totA^α_k)*(totL^(1-α_k)) # total output
    else
        Y = 0.000001
    end
    # capital-output ratio
    KtoY = totA/Y
    # capital-labor ratio
    KtoL = totA/totL
    
    println("Model is simulated")
    gini, P60P80 = Moments_1(simM, simA, DOA, model_params)
    println("Gini coefficient is $gini")
    # println("P60P80 is $P60P80")
    # println("BtoA is $BtoA")

    ri_children = [item[1] for item in hi_ri_children] # index of rate of return of agents after convergence
    hi_children = [item[2] for item in hi_ri_children] # index of skill level of agents after convergence

    r_children = r_het[ri_children]  # from index to explicit r value
    #h_children = H[hi_children]  # from index to explicit h value

    # Calculating the mean of the rate of return of agents after convergence
    r_annual =  (r_children .* r_bar .+  1).^(1/12)
    r_mean_annual = mean(r_annual)
    # r_std_annual  = std(r_children .* r_bar)
    dist_birth = dist_birth ./ length(hi_ri_children) # distribution of agents at birth
    
    return simY, simZ, simM, simC, simA, BtoA, simMean, simStd ,hi_children, ri_children, DOA, r_annual, r_mean_annual, pen_total, simTax, KtoY, KtoL, dist_birth # gini,P90P100 # gini,BperGDP,TsimM,TsimC,hi_children,hi_parents

end




