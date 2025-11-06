import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti,
         est_cv_mc_classical=None, est_cv_mc_opti=None, include_CV_MC=False,
         save_as=None):
    """
    Plots results with boxplots and Relative Variance Reduction (RVR) values.

    Parameters
    ----------
    mean_A, mean_C : floats
        Expectations of variables A and C, to plot the reference value of the ratio.
    est_monte_carlo, est_classical, est_gordon, est_opti : numpy arrays
        Estimations with MC/MC and CV/CV method with different coefficients (classical, Gordon et al., optimal).
    est_cv_mc_classical, est_cv_mc_optimal : numpy arrays, optional
        Estimations with CV/MC method with different coefficients (classical, optimal).
    include_CV_MC : boolean, default=False
        Include CV/MC method results or not in the plot.
    save_as : string
        Path to save the plot.
    """
    if include_CV_MC:
        method_names =["MC/MC", "CV/MC\n(classical)", "CV/MC\n(optimal)", "CV/CV\n(classical)", "CV/CV\n(Gordon et al.)", "CV/CV\n(optimal)"]
        values = [est_monte_carlo, est_cv_mc_classical, est_cv_mc_opti, est_classical, est_gordon, est_opti]
    else:
        method_names =["MC/MC", "CV/CV\n(classical)", "CV/CV\n(Gordon et al.)", "CV/CV\n(optimal)"]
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
    formatted_rvr = [f"{float(value_rvr) * 100:.2f}%" for value_rvr in rvr]

    plt.figure(figsize=(9, 5) if include_CV_MC else (6, 5), dpi=1200)
    ax = sns.boxplot(x="Method", y="Value", data=results, medianprops=dict(color="black", linewidth=1))
    for patch in ax.patches:
        patch.set_facecolor("lightsteelblue")
    plt.axhline(y=mean_A/mean_C, color='firebrick', linestyle='--', label='Reference value')
    custom_labels = ["MC/MC"] + [f"{name}\n(RVR={rvr})" for name, rvr in zip(method_names[1:], formatted_rvr)]
    plt.xticks(ticks=range(len(custom_labels)), labels=custom_labels)
    plt.xlabel("")
    plt.ylabel("estimations")
    handles, labels = ax.get_legend_handles_labels()
    plt.legend(handles, labels, loc='lower left', bbox_to_anchor=(-0.1, -0.15), borderaxespad=0)
    plt.savefig(save_as, bbox_inches = 'tight')
    plt.show()