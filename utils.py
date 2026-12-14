import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

def plot_correlation_over_epochs(corr_list, n_epochs: int, abs: bool, cls1: int, cls2 : int):
    # corr_list contains correlation values for each epoch starting at 1
    epochs = range(len(corr_list))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, corr_list, color='blue', marker='o', linestyle='-')
    #plt.title(f"Correlation vs Epoch_{cls1}_{cls2}_{n_epochs}_{"abs" if abs else "no-abs"}.")
    plt.xlabel("Epoch")
    plt.ylabel("Ricci coefficient")
    plt.grid(True)
    plt.ylim([-1, 1])
    plt.tight_layout()

    main_plots = f"./main_plots_{cls1}_{cls2}_{n_epochs}/"

    if not os.path.exists(main_plots):
        os.mkdir(main_plots)
    
#    file_name = f"Correlation_vs_Epoch_{cls1}_{cls2}_{n_epochs}_{"abs" if abs else "no-abs"}.png"
    #plt.savefig(os.path.join(main_plots, file_name))

def plot_pvalues_over_epochs(pval_list, n_epochs, cls1 : int, cls2: int):
    # pval_list contains p-value values for each epoch starting at 1
    epochs = range(len(pval_list))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, pval_list, color='orange', marker='o', linestyle='-')
    plt.title(f"P-values vs Epoch_{cls1}_{cls2}_{n_epochs}")
    plt.xlabel("Epoch")
    plt.ylabel("P-value")
    plt.grid(True)
    plt.ylim([0, 1])
    plt.tight_layout()

    main_plots = f"./main_plots_{cls1}_{cls2}_{n_epochs}/"

    if not os.path.exists(main_plots):
        os.mkdir(main_plots)
    
    file_name = f"P-values vs Epochs_{cls1}_{cls2}_{n_epochs}.png"
    plt.savefig(os.path.join(main_plots, file_name))

def corr_analysis_one(scalar_curvs_1):
    # Assume scalar_curvs_1 is now a 2D numpy array of shape (layers, points),
    # for example: (13, 2000).
    # We want a DataFrame that the filter_ function can process, 
    # with columns: ['ssr', 'layer', 'mod'].
    # Since we now have only one model, 'mod' will be 1 for all rows.

    layers, points = scalar_curvs_1.shape

    # Flatten the scalar_curvs_1 array so we can assign each value an associated layer and model
    ssr_values = scalar_curvs_1.flatten()

    # Create a layer column that repeats each layer number for all points
    layer_values = np.repeat(np.arange(1, layers+1), points)

    # Since we have only one model, set mod = 1 for all rows
    mod_values = np.repeat(1, layers * points)

    # Construct the Dataframe
    df = pd.DataFrame({
        'ssr': ssr_values,
        'layer': layer_values,
        'mod': mod_values
    })

    return df

def filter_(fr_data, sc_data):
    # Deal with infinite geodesics by removing models with these
    d = sc_data.groupby(['layer', 'mod'])['ssr'].agg(['mean', 'std']).reset_index()
    # Replace Inf values with NaN for further processing
    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Remove rows with NaN in the mean column
    d.dropna(subset=['mean'], inplace=True)
    # Find models with Inf mean values
    rmod = d.loc[(d['mean'] == np.inf) | (d['mean'] == -np.inf), 'mod'].tolist()
    # Filter sc_data and fr_data based on rmod
    if rmod:
        m = sc_data['mod'].isin(rmod)
        rm2 = np.where(~m)[0]
        sc_data2 = sc_data.iloc[rm2].copy()
    else:
        sc_data2 = sc_data.copy()

    if rmod:
        m = fr_data['mod'].isin(rmod)
        rm2 = np.where(~m)[0]
        fr_data2 = fr_data.iloc[rm2].copy()
    else:
        fr_data2 = fr_data.copy()

    # Aggregate the data frames and sum over data points
    d = sc_data2.groupby(['layer', 'mod'])['ssr'].agg(['mean', 'std']).reset_index()
    d.columns = ['layer', 'mod', 'sd', 'mean']

    # Print maximum value excluding Inf
    max_val = d.loc[d['mean'].replace([np.inf, -np.inf], np.nan).idxmax(skipna=True)]
    #print(max_val)
    
    # Aggregate the data frames and sum over data points
    msc = sc_data2.groupby(['layer', 'mod'])['ssr'].sum().reset_index()
    mfr = fr_data2.groupby(['layer', 'mod'])['ssr'].sum().reset_index()
    
    return mfr, msc

def create_figure(msc, mfr, index: int, n_epochs: int, cls1: int, cls2: int):
    plt.figure(figsize=(8, 8))

    # Geodesics over layer
    plt.subplot(2, 2, 1)
    msc.boxplot(column='ssr', by='layer', grid=False)
    plt.xlabel('Layer')
    plt.ylabel('Total geodesic change from prior layer')

    # FR curvature over layer
    plt.subplot(2, 2, 2)
    mfr.boxplot(column='ssr', by='layer', grid=False)
    plt.xlabel('Layer')
    plt.ylabel('Total FR Curvature')

    # Skip layer FR curvature vs geodesic
    plt.subplot(2, 2, 3)
    plt.scatter(
        msc.loc[msc['layer'] != 1, 'ssr'],
        mfr.loc[mfr['layer'] != mfr['layer'].max(), 'ssr'],
        c=mfr.loc[mfr['layer'] != mfr['layer'].max(), 'layer'],
        marker='o',
        cmap='viridis'
    )
    plt.xlabel('Total geodesic change from prior layer from l-1->l')
    plt.ylabel('Total FR Curvature of l-1')
    plt.title('Layer Skip')

    # Fit and plot regression line
    x_values = msc.loc[msc['layer'] != 1, 'ssr']
    y_values = mfr.loc[mfr['layer'] != mfr['layer'].max(), 'ssr']
    coefficients = np.polyfit(x_values, y_values, 1)
    polynomial = np.poly1d(coefficients)
    x_seq = np.linspace(x_values.min(), x_values.max(), 100)
    plt.plot(x_seq, polynomial(x_seq), color='red')

    plt.tight_layout()

    directory = f"./plots/{cls1}_{cls2}_{n_epochs}/"

    if not os.path.exists(directory):
        os.mkdir(directory)

    filename = f"plot_epoch_{index}_{cls1}_{cls2}"
    plt.savefig(os.path.join(directory, filename))
    #plt.show()  # Add this line to display the plot
    # plt.close()  # Optional: Remove or comment out this line unless you need to close the figure

def plot_ricci_coeff_abs(FR_curv, geo_dist, n_epochs: int, cls1 : int, cls2 : int):

    FR_model = FR_curv[0]
    GD_model = geo_dist[0]

    corr_list = []
    pval_list = []

    for index in range(n_epochs):

        geodesic_epoch = GD_model[index]
        geodesic_epoch = geodesic_epoch.squeeze(axis=-1)
        fr_data = corr_analysis_one(FR_model[index])
        sc_data = corr_analysis_one(geodesic_epoch)

        mfr, msc = filter_(fr_data, sc_data)
        create_figure(mfr, msc, index, n_epochs, cls1, cls2)

        correlation, p_value = pearsonr(msc['ssr'], mfr['ssr'])
        corr_list.append(abs(correlation))
        pval_list.append(p_value)

        aa2 = pearsonr(msc.loc[msc['layer'] != 1, 'ssr'], mfr.loc[mfr['layer'] != mfr['layer'].max(), 'ssr'])

    plot_correlation_over_epochs(corr_list, n_epochs, True, cls1, cls2)
    plot_pvalues_over_epochs(pval_list, n_epochs, cls1, cls2)

def plot_ricci_coeff_no_abs(FR_curv, geo_dist, n_epochs: int, cls1 : int, cls2: int):

    FR_model = FR_curv[0]
    GD_model = geo_dist[0]

    corr_list = []
    pval_list = []

    for index in range(n_epochs):

        print("EPOCH ", index)

        geodesic_epoch = GD_model[index]
        geodesic_epoch = geodesic_epoch.squeeze(axis=-1)
        fr_data = corr_analysis_one(FR_model[index])
        sc_data = corr_analysis_one(geodesic_epoch)

        mfr, msc = filter_(fr_data, sc_data)
        create_figure(mfr, msc, index, 'B')

        correlation, p_value = pearsonr(msc['ssr'], mfr['ssr'])
        corr_list.append(correlation)
        pval_list.append(p_value)

        aa2 = pearsonr(msc.loc[msc['layer'] != 1, 'ssr'], mfr.loc[mfr['layer'] != mfr['layer'].max(), 'ssr'])

    plot_correlation_over_epochs(corr_list, n_epochs, False, cls1, cls2)
