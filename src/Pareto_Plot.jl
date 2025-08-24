

#= Data Plot=#

# Load wealth data (Vermuelen Data)
V_Data = readdlm("USA_IM1.dat")

V_Data = V_Data[ :, 2:end]

# Sorting the second column of V_Data in ascending order
panel_a_V = sort(V_Data[:, 2])

# Getting the indices of the sorted order
ind_V = sortperm(V_Data[:, 2])

# Use the indices to reorder columns 1 and 3 of V_Data
weights_a_V = V_Data[ind_V, 3]
type_a_V = V_Data[ind_V, 1]

panel_aux = copy(panel_a_V); 
type_aux = copy(type_a_V);
panel_V = []     # Initialize arrays for panel, weights, and type
weights_V = []
type_V = []

w_min = 1000000;

while length(panel_aux) >= 1
    push!(panel_V, panel_aux[1])
    push!(weights_V, sum(weights_a_V[panel_a_V .== panel_aux[1]]))
    push!(type_V, type_aux[1])
    type_aux = type_aux[panel_aux .!= panel_aux[1]]
    panel_aux = panel_aux[panel_aux .!= panel_aux[1]]
end

# Select only observations with positive wealth
positive_indices = panel_V .> 0
weights_V = weights_V[positive_indices]
type_V = type_V[positive_indices]
# Adjusting for Exchange rate
w_min = w_min/maximum(panel_V[positive_indices])
panel_V = (panel_V[positive_indices])./maximum(panel_V[positive_indices])


# Values for Pareto plot
a_plot = 0.65
Data_Color = [0, 0.447, 0.741]
Data_Color_a = a_plot .* Data_Color + (1 - a_plot) .* [1, 1, 1]
Model_Color = [0.85, 0.325, 0.098]
Model_Color_a = a_plot .* Model_Color + (1 - a_plot) .* [1, 1, 1]

# Vermuele
x_V = -log.(panel_V[panel_V .> w_min])
y_V = log.(reverse(cumsum(reverse(weights_V[panel_V .> w_min]))) / sum(weights_V[panel_V .> w_min]))

# Plotting
fig_title = "Pareto Tail Above \$$w_min"
Plots.scatter(-x_V, y_V, label="US Data", marker=:o, linewidth=1, linestyle=:dot, color=:black, markersize=2)
xlabel!("Wealth (log scale)")
ylabel!("Log Counter-CDF")
#Plots.grid(true)
plot!(size=(800, 600), legend=:topright, fontfamily="Times New Roman", fontsize=8)

xlims!(log(w_min), maximum(-x_V))
ylims!(-16, 0)
xticks!(log.([1e6, 10e6, 100e6, 1e9, 10e9, 50e9]), ["\$1M", "\$10M", "\$100M", "\$1B", "\$10B", "\$50B"])
yticks!(-16:2:0)



# Model Plot

#= 
Making the Pareto Curve
=#

# Step 1: Sort the distribution values
sorted_df = sort(vec(simA_1))
weights_A = ones(length(sorted_df))

# # Step 2: Determine the index for the 0.026% quantile
# quantile_percentage = 0.026 / 100  # Convert percentage to a fraction
# index = ceil(Int, quantile_percentage * length(sorted_df))

# # Step 3: Retrieve the value at that index
# quantile_value = sorted_df[index]


sorted_df = round.(sorted_df, digits = 5)

# copy_df = copy(sorted_df)
# panel_A = []
# weights_AA = []
# temp = 0
# # while length(copy_df) >= 1 && temp < 699895
#     temp += 1
#     push!(panel_A, copy_df[1])
#     push!(weights_AA, sum(weights_A[sorted_df .== copy_df[1]]))
#     println(length(copy_df))
#     copy_df = copy_df[copy_df .!= copy_df[1]]
#     println(length(copy_df))
# end

df = DataFrame(value = sorted_df)
unique_df = combine(DataFrames.groupby(df, :value), nrow => :weight)


positive_indices = unique_df.value .> 0.0
weights_A = unique_df.weight[positive_indices]
panel_A = unique_df.value[positive_indices]./maximum(unique_df.value[positive_indices])
quantile_percentage = 5 / 100  # Convert percentage to a fraction
index = ceil(Int, quantile_percentage * length(panel_A))

# Step 3: Retrieve the value at that index
w_min = panel_A[index]

# Values for Pareto plot
a_plot = 0.65
Data_Color = [0, 0.447, 0.741]
Data_Color_a = a_plot .* Data_Color + (1 - a_plot) .* [1, 1, 1]
Model_Color = [0.85, 0.325, 0.098]
Model_Color_a = a_plot .* Model_Color + (1 - a_plot) .* [1, 1, 1]


# Vermuele
x_V = -log.(panel_A[panel_A .> w_min])
y_V = log.(reverse(cumsum(reverse(weights_A[panel_A .> w_min]))) / sum(weights_A[panel_A .> w_min]))

# Plotting

fig_title = "Pareto Tail Above \$$w_min"
Plots.scatter(-x_V, y_V, label="US Data", marker=:o, linewidth=1, linestyle=:dot, color=:black, markersize=2)
xlabel!("Wealth (log scale)")
ylabel!("Log Counter-CDF")
#Plots.grid(true)
plot!(size=(800, 600), legend=:topright, fontfamily="Times New Roman", fontsize=8)
xlims!(log(w_min), maximum(-x_V))
ylims!(-16, 0)
xticks!(log.([1e6, 10e6, 100e6, 1e9, 10e9, 50e9]), ["\$1M", "\$10M", "\$100M", "\$1B", "\$10B", "\$50B"])
yticks!(-16:2:0)





