import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
plt.set_loglevel("ERROR")


def plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti,
         est_cv_mc_opti=None, include_CV_MC=False, save_as=None, approximate=False):
    """
    Plots results with boxplots and Relative Variance Reduction (RVR) values.

    Parameters
    ----------
    mean_A, mean_C : floats
        Expectations of variables A and C, to plot the reference value of the ratio.
    est_monte_carlo, est_classical, est_gordon, est_opti : numpy arrays
        Estimations with MC/MC and CV/CV method with different coefficients (classical, Gordon et al., optimal).
    est_cv_mc_optimal : numpy array, optional
        Estimations with CV/MC method with optimal coefficient.
    include_CV_MC : boolean, default=False
        Include CV/MC method results or not in the plot.
    save_as : string
        Path to save the plot.
    approximate : boolean
        Whether the Approximate Control Variates or (exact) Control Variates estimator is used, to adapt the legend.
    """
    if include_CV_MC:
        if not approximate:
            method_names =[r"$\widehat{R}_{\frac{MC}{MC}}$", r"$\widehat{R}_{\frac{CV}{MC}}(\widehat{\alpha_o'})$",
                       r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_c}, \widehat{\beta_c})$", r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_g}, \widehat{\beta_g})$", r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_o}, \widehat{\beta_o})$"]
        else:
            method_names =[r"$\widehat{R}_{\frac{MC}{MC}}$", r"$\widehat{R}_{\frac{ACV}{MC}}(\widehat{\alpha_o'})$",
                       r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_c}, \widehat{\beta_c})$", r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_g}, \widehat{\beta_g})$", r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_o}, \widehat{\beta_o})$"]
        
        values = [est_monte_carlo, est_cv_mc_opti, est_classical, est_gordon, est_opti]
    else:
        if not approximate:
            method_names =[r"$\widehat{R}_{\frac{MC}{MC}}$", r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_c}, \widehat{\beta_c})$", r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_g}, \widehat{\beta_g})$", r"$\widehat{R}_{\frac{CV}{CV}}(\widehat{\alpha_o}, \widehat{\beta_o})$"]
        else:
            method_names =[r"$\widehat{R}_{\frac{MC}{MC}}$", r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_c}, \widehat{\beta_c})$", r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_g}, \widehat{\beta_g})$", r"$\widehat{R}_{\frac{ACV}{ACV}}(\widehat{\alpha_o}, \widehat{\beta_o})$"]
        
        values = [est_monte_carlo, est_classical, est_gordon, est_opti]

    # Create result array
    results = {"Method": [], "Value": []}
    for method, val in zip(method_names, values):
        results["Method"].extend([method] * len(val))
        results["Value"].extend(val)

    # Compute RVR values
    var_mc_mc = np.var(est_monte_carlo)
    rvr = []
    for val in values[1:]:
        rvr += [(var_mc_mc-np.var(val))/var_mc_mc]
    formatted_rvr = [f"{float(value_rvr) * 100:.1f}%" for value_rvr in rvr]

    plt.figure(figsize=(7, 5) if include_CV_MC else (5, 6), dpi=1200)
    ax = sns.boxplot(x="Method", y="Value", data=results, medianprops=dict(color="black", linewidth=1))
    for patch in ax.patches:
        patch.set_facecolor("lightsteelblue")
    plt.axhline(y=mean_A/mean_C, color='firebrick', linestyle='--', label='Reference value')

    ax.set_xticks(np.array(range(len(method_names)))+0.001,  minor=True)
    plt.xticks(ticks=np.array(range(len(method_names)))+0.001, labels=method_names, fontsize=13, minor=True)
    custom_labels = [f"RVR={rvr}" for rvr in formatted_rvr]
    ax.tick_params(axis='x', pad=30)
    ax.set_xticks(range(len(method_names))[1:])
    plt.xticks(ticks=range(len(method_names))[1:], labels=custom_labels, fontsize=10)

    plt.xlabel("")
    plt.ylabel("estimations")
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles, labels, loc='upper right')
    os.makedirs("results", exist_ok=True) # create folder results if necessary
    plt.savefig(os.path.join("results", f"{save_as}.png"), bbox_inches = 'tight') # save as png for quick preview
    plt.savefig(os.path.join("results", f"{save_as}.eps"), bbox_inches = 'tight') # save as eps for vector format
