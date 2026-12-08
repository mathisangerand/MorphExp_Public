"""Figures for the MorphExp analysis (matplotlib, seaborn and plotly)."""
import bisect
import copy
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import scipy.stats as stats
import seaborn as sns
from plotly.io import to_html
from plotly.subplots import make_subplots

from morphexp_utils import (
    compute_correl_pv,
    compute_population_vector,
    get_cell_index_in_place_cells_list,
    return_functional_proportions_all_recordings,
    return_place_cells_id_all_recordings,
    return_remapping_stats,
    return_shapes_pair_element_index,
    return_shapes_pair_index_list_NEW,
)


# Behavior

def plot_behavior_all_plotly_mean(all_data_list, order, original_shapes, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)

    if order is not None:
        # Initialize containers
        mobility_tot = []
        average_velocity_tot = []
        average_filtered_velocity_tot = []
        nb_bins_visited_once_tot = []
        nb_bins_visited_more2sec_tot = []

        # Set Titles
        subplot_titles=[
            'Mobility Rate',
            'Average Velocity',
            'Average Filtered Velocity',
            'Nb bins visited once',
            'Nb bins visited more than 2 sec'
        ]

        # Set Y-lim
        y_ranges = [
            [0, 1],  # Mobility 
            [0, 20], # Speed
            [0, 20], # Speed
            [0, 230], # Nb Bins
            [0, 230], # Nb Bins
        ]

        # Prepare Plotly figure with 5 subplots
        fig = make_subplots(
            rows=1, cols=5,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )
        

        # Plot each animal’s data
        for i, data in enumerate(all_data_list):
            mobility_sorted = [data['mobility'][k] for k in order]
            average_velocity_sorted = [data['average_velocity'][k] for k in order]
            average_filtered_velocity_sorted = [data['average_filtered_velocity'][k] for k in order]
            nb_bins_visited_once_sorted = [data['nb_bins_visited_once'][k] for k in order]
            nb_bins_visited_more2sec_sorted = [data['nb_bins_visited_more2sec'][k] for k in order]

            mobility_tot.append(mobility_sorted)
            average_velocity_tot.append(average_velocity_sorted)
            average_filtered_velocity_tot.append(average_filtered_velocity_sorted)
            nb_bins_visited_once_tot.append(nb_bins_visited_once_sorted)
            nb_bins_visited_more2sec_tot.append(nb_bins_visited_more2sec_sorted)

            # Add traces
            traces = [
                mobility_sorted,
                average_velocity_sorted,
                average_filtered_velocity_sorted,
                nb_bins_visited_once_sorted,
                nb_bins_visited_more2sec_sorted
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines',
                        line=dict(color='black'),
                        opacity=0.15,
                        showlegend=False
                    ),
                    row=1, col=col
                )


        # Convert to numpy for mean/std
        mobility_tot = np.array(mobility_tot)
        average_velocity_tot = np.array(average_velocity_tot)
        average_filtered_velocity_tot = np.array(average_filtered_velocity_tot)
        nb_bins_visited_once_tot = np.array(nb_bins_visited_once_tot)
        nb_bins_visited_more2sec_tot = np.array(nb_bins_visited_more2sec_tot)

        all_metrics = [
            (mobility_tot, 'blue', 'Mobility Rate', 0, 1),
            (average_velocity_tot, 'green', 'Average Velocity (cm/s)', 0, None),
            (average_filtered_velocity_tot, 'orange', 'Filtered Velocity (cm/s)', 0, None),
            (nb_bins_visited_once_tot, 'purple', '# Bins visited once', 0, None),
            (nb_bins_visited_more2sec_tot, 'red', '# Bins > 2 sec', 0, None),
        ]

        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines+markers',
                    name=subplot_titles[col-1],
                    line=dict(color=color)
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

        fig.update_layout(
            title='Behavioral Information - MEANS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2000,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_behavior.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_behavior_all_plotly_animals(all_data_list, order, original_shapes, **kwargs):
    
    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])  # fallback to generic names

    if order is not None:
        # Initialize containers
        mobility_tot = []
        average_velocity_tot = []
        average_filtered_velocity_tot = []
        nb_bins_visited_once_tot = []
        nb_bins_visited_more2sec_tot = []

        subplot_titles = [
            'Mobility Rate',
            'Average Velocity',
            'Average Filtered Velocity',
            'Nb bins visited once',
            'Nb bins visited more than 2 sec'
        ]

        y_ranges = [
            [0, 1],
            [0, 20],
            [0, 20],
            [0, 230],
            [0, 230],
        ]

        fig = make_subplots(
            rows=1, cols=5,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )

        
        color_palette = px.colors.qualitative.Plotly  # Automatically handles many colors

        # Plot each animal’s data
        for i, data in enumerate(all_data_list):
            animal_label = animal_names[i]
            animal_color = color_palette[i % len(color_palette)]  # Cycle through colors if needed

            mobility_sorted = [data['mobility'][k] for k in order]
            average_velocity_sorted = [data['average_velocity'][k] for k in order]
            average_filtered_velocity_sorted = [data['average_filtered_velocity'][k] for k in order]
            nb_bins_visited_once_sorted = [data['nb_bins_visited_once'][k] for k in order]
            nb_bins_visited_more2sec_sorted = [data['nb_bins_visited_more2sec'][k] for k in order]

            mobility_tot.append(mobility_sorted)
            average_velocity_tot.append(average_velocity_sorted)
            average_filtered_velocity_tot.append(average_filtered_velocity_sorted)
            nb_bins_visited_once_tot.append(nb_bins_visited_once_sorted)
            nb_bins_visited_more2sec_tot.append(nb_bins_visited_more2sec_sorted)

            traces = [
                mobility_sorted,
                average_velocity_sorted,
                average_filtered_velocity_sorted,
                nb_bins_visited_once_sorted,
                nb_bins_visited_more2sec_sorted
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines+markers',
                        line=dict(color=animal_color),
                        opacity=1,
                        name=f'{animal_label}',
                        legendgroup=animal_label,
                        showlegend=(col == 1),
                        hovertemplate=f"<b>{animal_label}</b><br>Shape: %{{x}}<br>Value: %{{y}}<extra></extra>"
                    ),
                    row=1, col=col
                )

                # Convert to numpy for mean/std
        mobility_tot = np.array(mobility_tot)
        average_velocity_tot = np.array(average_velocity_tot)
        average_filtered_velocity_tot = np.array(average_filtered_velocity_tot)
        nb_bins_visited_once_tot = np.array(nb_bins_visited_once_tot)
        nb_bins_visited_more2sec_tot = np.array(nb_bins_visited_more2sec_tot)

        all_metrics = [
            (mobility_tot, 'black', 'Mobility Rate', 0, 1),
            (average_velocity_tot, 'black', 'Average Velocity (cm/s)', 0, None),
            (average_filtered_velocity_tot, 'black', 'Filtered Velocity (cm/s)', 0, None),
            (nb_bins_visited_once_tot, 'black', '# Bins visited once', 0, None),
            (nb_bins_visited_more2sec_tot, 'black', '# Bins > 2 sec', 0, None),
        ]

        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines',
                    opacity=0.3,
                    name=subplot_titles[col-1],
                    line=dict(color=color, dash='dot')
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel,

        fig.update_layout(
            title='Behavioral Information - ANIMALS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2000,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_behavior.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_behavior_all_combined(all_data_list, order, original_shapes, **kwargs):

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get("animal_names", None)

    fig_1 = plot_behavior_all_plotly_mean(all_data_list, order, original_shapes)
    fig_2 = plot_behavior_all_plotly_animals(all_data_list, order, original_shapes, animal_names=animal_names)

    fig_1.show()
    fig_2.show()

    if save_dir != None:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_1.update_layout(showlegend=False)
        fig_2.update_layout(showlegend=False)
        fig_1_path = os.path.join(save_dir,'behavior_MEAN.pdf')
        pio.write_image(fig_1, fig_1_path, height=fig_1.layout.height, width=fig_1.layout.width)
        fig_2_path = os.path.join(save_dir,'behavior_ALLPOP.pdf')
        pio.write_image(fig_2, fig_2_path, height=fig_2.layout.height, width=fig_2.layout.width)

        fig_1.update_layout(showlegend=True)
        fig_2.update_layout(showlegend=True)

        # Convert each figure to HTML
        fig1_html = to_html(fig_1, full_html=False)
        fig2_html = to_html(fig_2, full_html=False)

        # Combine the HTML representations of both figures
        combined_html = fig1_html + "<br><hr><br>" + fig2_html

        html_path = os.path.join(save_dir, 'behavior.html')
        #combined_html.write_html(html_path)

        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")


###############
# Ativity Rates

def plot_activity_all_plotly_mean(all_data_list, order, original_shapes, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)

    if order is not None:
        # Initialize containers
        median_activity_rate_all_tot = []
        median_activity_rate_mobile_tot = []
        median_activity_rate_place_cells_tot = []
        median_activity_rate_non_place_cells_tot = []
        nb_tot_cells_tot = []

        # Set Titles
        subplot_titles=[
            'Number of cells',
            'Median Activity Rate - All',
            'Median Activity Rate - Mobile',
            'Median Activity Rate - Place Cells',
            'Median Activity Rate - Non Place Cells'
        ]

        # Set Y-lim
        y_ranges = [
            [0, 900],  # Nb of cells
            [0, 0.5], # Rate 
            [0, 0.5], # Rate
            [0, 0.5], # Rate
            [0, 0.5], # Rate
        ]

        # Prepare Plotly figure with 5 subplots
        fig = make_subplots(
            rows=1, cols=5,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )
        
        # Adjust positions of subplot titles (annotations)
        for i, annotation in enumerate(fig['layout']['annotations']):
            # Move title slightly to the left or right
            annotation['y'] += 0.02  # shift up; adjust as needed

        # Plot each animal’s data
        for i, data in enumerate(all_data_list):
            median_activity_rate_all_sorted = [data['median_activity_rate_all'][k] for k in order]
            median_activity_rate_mobile_sorted = [data['median_activity_rate_mobile'][k] for k in order]
            median_activity_rate_place_cells_sorted = [data['median_activity_rate_place_cells'][k] for k in order]
            median_activity_rate_non_place_cells_sorted = [data['median_activity_rate_non_place_cells'][k] for k in order]
            nb_tot_cells_sorted = [data['nb_cells_tot'][k] for k in order]

            median_activity_rate_all_tot.append(median_activity_rate_all_sorted)
            median_activity_rate_mobile_tot.append(median_activity_rate_mobile_sorted)
            median_activity_rate_place_cells_tot.append(median_activity_rate_place_cells_sorted)
            median_activity_rate_non_place_cells_tot.append(median_activity_rate_non_place_cells_sorted)
            nb_tot_cells_tot.append(nb_tot_cells_sorted)

            # Add traces
            traces = [
                nb_tot_cells_sorted,
                median_activity_rate_all_sorted,
                median_activity_rate_mobile_sorted,
                median_activity_rate_place_cells_sorted,
                median_activity_rate_non_place_cells_sorted
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines',
                        line=dict(color='black'),
                        opacity=0.15,
                        showlegend=False
                    ),
                    row=1, col=col
                )


        # Convert to numpy for mean/std
        nb_tot_cells_tot = np.array(nb_tot_cells_tot)
        median_activity_rate_all_tot = np.array(median_activity_rate_all_tot)
        median_activity_rate_mobile_tot = np.array(median_activity_rate_mobile_tot)
        median_activity_rate_place_cells_tot = np.array(median_activity_rate_place_cells_tot)
        median_activity_rate_non_place_cells_tot = np.array(median_activity_rate_non_place_cells_tot)

        all_metrics = [
            (nb_tot_cells_tot, 'red', '', 0, None),
            (median_activity_rate_all_tot, 'blue', '', 0, None),
            (median_activity_rate_mobile_tot, 'green', '', 0, None),
            (median_activity_rate_place_cells_tot, 'orange', '', 0, None),
            (median_activity_rate_non_place_cells_tot, 'purple', '', 0, None),
        ]

        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines+markers',
                    name=subplot_titles[col-1],
                    line=dict(color=color)
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

        fig.update_layout(
            title='Activity Information - MEANS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2000,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_activity.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_activity_all_plotly_animals(all_data_list, order, original_shapes, **kwargs):
    
    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])  # fallback to generic names

    if order is not None:
        # Initialize containers
        median_activity_rate_all_tot = []
        median_activity_rate_mobile_tot = []
        median_activity_rate_place_cells_tot = []
        median_activity_rate_non_place_cells_tot = []
        nb_tot_cells_tot = []

        subplot_titles=[
            'Number of cells',
            'Median Activity Rate - All',
            'Median Activity Rate - Mobile',
            'Median Activity Rate - Place Cells',
            'Median Activity Rate - Non Place Cells'
        ]

        y_ranges = [
            [0, 900], # Nb of cells
            [0, 0.5], # Rate 
            [0, 0.5], # Rate
            [0, 0.5], # Rate
            [0, 0.5], # Rate
        ]

        fig = make_subplots(
            rows=1, cols=5,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )

        # Adjust positions of subplot titles (annotations)
        for i, annotation in enumerate(fig['layout']['annotations']):
            # Move title slightly to the left or right
            annotation['y'] += 0.02  # shift up; adjust as needed

        
        color_palette = px.colors.qualitative.Plotly  # Automatically handles many colors

        # Plot each animal’s data
        for i, data in enumerate(all_data_list):
            animal_label = animal_names[i]
            animal_color = color_palette[i % len(color_palette)]  # Cycle through colors if needed

            median_activity_rate_all_sorted = [data['median_activity_rate_all'][k] for k in order]
            median_activity_rate_mobile_sorted = [data['median_activity_rate_mobile'][k] for k in order]
            median_activity_rate_place_cells_sorted = [data['median_activity_rate_place_cells'][k] for k in order]
            median_activity_rate_non_place_cells_sorted = [data['median_activity_rate_non_place_cells'][k] for k in order]
            nb_tot_cells_sorted = [data['nb_cells_tot'][k] for k in order]

            median_activity_rate_all_tot.append(median_activity_rate_all_sorted)
            median_activity_rate_mobile_tot.append(median_activity_rate_mobile_sorted)
            median_activity_rate_place_cells_tot.append(median_activity_rate_place_cells_sorted)
            median_activity_rate_non_place_cells_tot.append(median_activity_rate_non_place_cells_sorted)
            nb_tot_cells_tot.append(nb_tot_cells_sorted)

            # Add traces
            traces = [
                nb_tot_cells_sorted,
                median_activity_rate_all_sorted,
                median_activity_rate_mobile_sorted,
                median_activity_rate_place_cells_sorted,
                median_activity_rate_non_place_cells_sorted
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines+markers',
                        line=dict(color=animal_color),
                        opacity=1,
                        name=f'{animal_label}',
                        legendgroup=animal_label,
                        showlegend=(col == 1),
                        hovertemplate=f"<b>{animal_label}</b><br>Shape: %{{x}}<br>Value: %{{y}}<extra></extra>"
                    ),
                    row=1, col=col
                )

        # Convert to numpy for mean/std
        median_activity_rate_all_tot = np.array(median_activity_rate_all_tot)
        median_activity_rate_mobile_tot = np.array(median_activity_rate_mobile_tot)
        median_activity_rate_place_cells_tot = np.array(median_activity_rate_place_cells_tot)
        median_activity_rate_non_place_cells_tot = np.array(median_activity_rate_non_place_cells_tot)
        nb_tot_cells_tot = np.array(nb_tot_cells_tot)

        all_metrics = [
            (nb_tot_cells_tot, 'black', '', 0, None),
            (median_activity_rate_all_tot, 'black', '', 0, None),
            (median_activity_rate_mobile_tot, 'black', '', 0, None),
            (median_activity_rate_place_cells_tot, 'black', '', 0, None),
            (median_activity_rate_non_place_cells_tot, 'black', '', 0, None),
        ]


        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines',
                    opacity=0.3,
                    name=subplot_titles[col-1],
                    line=dict(color=color, dash='dot')
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings 
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

        fig.update_layout(
            title='Activity Information - ANIMALS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2000,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_activity.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_activity_all_combined(all_data_list, order, original_shapes, **kwargs):

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get("animal_names", None)

    fig_1 = plot_activity_all_plotly_mean(all_data_list, order, original_shapes)
    fig_2 = plot_activity_all_plotly_animals(all_data_list, order, original_shapes, animal_names=animal_names)

    fig_1.show()
    fig_2.show()

    if save_dir != None:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_1.update_layout(showlegend=False)
        fig_2.update_layout(showlegend=False)
        fig_1_path = os.path.join(save_dir,'activity_MEAN.pdf')
        pio.write_image(fig_1, fig_1_path, height=fig_1.layout.height, width=fig_1.layout.width)
        fig_2_path = os.path.join(save_dir,'activity_ALLPOP.pdf')
        pio.write_image(fig_2, fig_2_path, height=fig_2.layout.height, width=fig_2.layout.width)

        fig_1.update_layout(showlegend=True)
        fig_2.update_layout(showlegend=True)

        # Convert each figure to HTML
        fig1_html = to_html(fig_1, full_html=False)
        fig2_html = to_html(fig_2, full_html=False)

        # Combine the HTML representations of both figures
        combined_html = fig1_html + "<br><hr><br>" + fig2_html

        html_path = os.path.join(save_dir, 'activity.html')
        #combined_html.write_html(html_path)

        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
    
    
###########################
# Place Fields, Place cells        WITH SPATIAL INFO zSCORE PLACE CELLS

def plot_fields_all_plotly_mean(all_data_list, order, original_shapes, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)

    if order is not None:
        # Initialize containers
        oof_start_tot = []
        oof_full_tot = []
        place_cell_prop_tot = []
        place_fields_size_tot = []
        place_fields_per_pc_tot = []
        place_cells_zscores_tot = []

        # Set Titles
        subplot_titles=[
            'Out of field events (Start)',
            'Out of field events (Full)',
            'Proportion of Place Cells',
            'Place Fields Sizes',
            'Place Fields per Place Cells',
            'Place Cells Spatial Info Zscore',
        ]

        # Set Y-lim
        y_ranges = [
            [0, 1], # %
            [0, 1], # %
            [0, 0.5], # %
            [0, 100], # Bins
            [0.5, 1.5], # 
            [0, 5], # zscore
        ]

        # Prepare Plotly figure with 5 subplots
        fig = make_subplots(
            rows=1, cols=6,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )
        
        # Adjust positions of subplot titles (annotations)
        for i, annotation in enumerate(fig['layout']['annotations']):
            # Move title slightly to the left or right
            annotation['y'] += 0.02  # shift up; adjust as needed

        # Plot each animal’s data - PLACE PROPORTIONS
        for i, data in enumerate(all_data_list):
            
            place_cell_prop_sorted = [data['nb_place_cells'][i] / data['nb_cells_tot'][i] for i in order]
            place_fields_size_tot_sorted = [data['average_place_field_size'][i] for i in order]
            place_fields_per_pc_tot_sorted = [data['average_place_field_per_pc'][i] for i in order]
            place_cells_zscores_tot_sorted = [np.mean(data['place_cells_si_z'][i]) for i in order]
            oof_start_tot_sorted = [np.mean(data['out_of_field_START'][i])/100 for i in order]
            oof_full_tot_sorted = [np.mean(data['out_of_field_FULL'][i])/100 for i in order]

            place_cell_prop_tot.append(place_cell_prop_sorted)
            place_fields_size_tot.append(place_fields_size_tot_sorted)
            place_fields_per_pc_tot.append(place_fields_per_pc_tot_sorted)
            place_cells_zscores_tot.append(place_cells_zscores_tot_sorted)
            oof_start_tot.append(oof_start_tot_sorted)
            oof_full_tot.append(oof_full_tot_sorted)

            # Add traces
            traces = [
                oof_start_tot_sorted,
                oof_full_tot_sorted,
                place_cell_prop_sorted,
                place_fields_size_tot_sorted,
                place_fields_per_pc_tot_sorted,
                place_cells_zscores_tot_sorted,
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines',
                        line=dict(color='black'),
                        opacity=0.15,
                        showlegend=False,
                    ),
                    row=1, col=col
                )

        # Convert to numpy for mean/std
        place_cell_prop_tot = np.array(place_cell_prop_tot)
        place_fields_size_tot = np.array(place_fields_size_tot)
        place_fields_per_pc_tot = np.array(place_fields_per_pc_tot)
        place_cells_zscores_tot = np.array(place_cells_zscores_tot)
        oof_start_tot = np.array(oof_start_tot)
        oof_full_tot = np.array(oof_full_tot)

        all_metrics = [
            (oof_start_tot, 'cyan', '', 0, None),
            (oof_full_tot, 'olive', '', 0, None),
            (place_cell_prop_tot, 'blue', '', 0, None),
            (place_fields_size_tot, 'green', '', 0, None),
            (place_fields_per_pc_tot, 'orange', '', 0, None),
            (place_cells_zscores_tot, 'purple', '', 0, None),
        ]

        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines+markers',
                    name=subplot_titles[col-1],
                    line=dict(color=color)
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

        fig.update_layout(
            title='Place Cells Information - MEANS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2400,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_place_cells.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_fields_all_plotly_animals(all_data_list, order, original_shapes, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])  # fallback to generic names

    if order is not None:
        # Initialize containers
        place_cell_prop_tot = []
        place_fields_size_tot = []
        place_fields_per_pc_tot = []
        place_cells_zscores_tot = []
        oof_start_tot = []
        oof_full_tot = []

        # Set Titles
        subplot_titles=[
            'Out of field events (Start)',
            'Out of field events (Full)',
            'Proportion of Place Cells',
            'Place Fields Sizes',
            'Place Fields per Place Cells',
            'Place Cells Spatial Info Zscore',
        ]

        # Set Y-lim
        y_ranges = [
            [0, 1],
            [0, 1],
            [0, 0.5], # %
            [0, 100], # Bins
            [0.5, 1.5], # 
            [0, 5], # Zscore
        ]

        # Prepare Plotly figure with 5 subplots
        fig = make_subplots(
            rows=1, cols=6,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.05
        )
        
        # Adjust positions of subplot titles (annotations)
        for i, annotation in enumerate(fig['layout']['annotations']):
            # Move title slightly to the left or right
            annotation['y'] += 0.02  # shift up; adjust as needed

        color_palette = px.colors.qualitative.Plotly  # Automatically handles many colors

        # Plot each animal’s data - PLACE PROPORTIONS
        for i, data in enumerate(all_data_list):
            animal_label = animal_names[i]
            animal_color = color_palette[i % len(color_palette)]  # Cycle through colors if needed
            
            place_cell_prop_sorted = [data['nb_place_cells'][i] / data['nb_cells_tot'][i] for i in order]
            place_fields_size_tot_sorted = [data['average_place_field_size'][i] for i in order]
            place_fields_per_pc_tot_sorted = [data['average_place_field_per_pc'][i] for i in order]
            place_cells_zscores_tot_sorted = [np.mean(data['place_cells_si_z'][i]) for i in order]
            oof_start_tot_sorted = [np.mean(data['out_of_field_START'][i])/100 for i in order]
            oof_full_tot_sorted = [np.mean(data['out_of_field_FULL'][i])/100 for i in order]

            place_cell_prop_tot.append(place_cell_prop_sorted)
            place_fields_size_tot.append(place_fields_size_tot_sorted)
            place_fields_per_pc_tot.append(place_fields_per_pc_tot_sorted)
            place_cells_zscores_tot.append(place_cells_zscores_tot_sorted)
            oof_start_tot.append(oof_start_tot_sorted)
            oof_full_tot.append(oof_full_tot_sorted)

            # Add traces
            traces = [
                oof_start_tot_sorted,
                oof_full_tot_sorted,
                place_cell_prop_sorted,
                place_fields_size_tot_sorted,
                place_fields_per_pc_tot_sorted,
                place_cells_zscores_tot_sorted,
            ]

            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines',
                        line=dict(color='black'),
                        opacity=0.15,
                        showlegend=False,
                    ),
                    row=1, col=col
                )
            
            for col, values in enumerate(traces, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=shapes_reordered,
                        y=values,
                        mode='lines+markers',
                        line=dict(color=animal_color),
                        opacity=1,
                        name=f'{animal_label}',
                        legendgroup=animal_label,
                        showlegend=(col == 1),
                        hovertemplate=f"<b>{animal_label}</b><br>Shape: %{{x}}<br>Value: %{{y}}<extra></extra>"
                    ),
                    row=1, col=col
                )

        # Convert to numpy for mean/std
        place_cell_prop_tot = np.array(place_cell_prop_tot)
        place_fields_size_tot = np.array(place_fields_size_tot)
        place_fields_per_pc_tot = np.array(place_fields_per_pc_tot)
        place_cells_zscores_tot = np.array(place_cells_zscores_tot)
        oof_full_tot = np.array(oof_full_tot)
        oof_start_tot = np.array(oof_start_tot)
        
        all_metrics = [
            (oof_start_tot, 'black', '', 0, None),
            (oof_full_tot, 'black', '', 0, None),
            (place_cell_prop_tot, 'black', '', 0, None),
            (place_fields_size_tot, 'black', '', 0, None),
            (place_fields_per_pc_tot, 'black', '', 0, None),
            (place_cells_zscores_tot, 'black', '', 0, None),
        ]

        for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            upper = mean + std
            lower = mean - std

            # Mean line
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered,
                    y=mean,
                    mode='lines',
                    opacity=0.3,
                    name=subplot_titles[col-1],
                    line=dict(color=color, dash='dot')
                ),
                row=1, col=col
            )

            # Shaded area (std)
            fig.add_trace(
                go.Scatter(
                    x=shapes_reordered + shapes_reordered[::-1],
                    y=upper.tolist() + lower[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(0, 0, 255, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    name='STD | '+subplot_titles[col-1],
                    showlegend=True,
                ),
                row=1, col=col
            )

            # Axis settings
            fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

        fig.update_layout(
            title='Place Cells Information - ANIMALS',
            title_x=0.5,
            title_y=0.9,
            height=400,
            width=2400,
            showlegend=True,
            template='plotly_white'
        )

        if save_dir is not None:
            html_path = os.path.join(save_dir, 'usual_info_place_cells.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

        #fig.show()

    return fig

def plot_fields_all_combined(all_data_list, order, original_shapes, **kwargs):

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get("animal_names", None)

    fig_1 = plot_fields_all_plotly_mean(all_data_list, order, original_shapes)
    fig_2 = plot_fields_all_plotly_animals(all_data_list, order, original_shapes, animal_names=animal_names)

    fig_1.show()
    fig_2.show()

    if save_dir != None:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_1.update_layout(showlegend=False)
        fig_2.update_layout(showlegend=False)
        fig_1_path = os.path.join(save_dir,'fields_MEAN.pdf')
        pio.write_image(fig_1, fig_1_path, height=fig_1.layout.height, width=fig_1.layout.width)
        fig_2_path = os.path.join(save_dir,'fields_ALLPOP.pdf')
        pio.write_image(fig_2, fig_2_path, height=fig_2.layout.height, width=fig_2.layout.width)

        fig_1.update_layout(showlegend=True)
        fig_2.update_layout(showlegend=True)

        # Convert each figure to HTML
        fig1_html = to_html(fig_1, full_html=False)
        fig2_html = to_html(fig_2, full_html=False)

        # Combine the HTML representations of both figures
        combined_html = fig1_html + "<br><hr><br>" + fig2_html

        html_path = os.path.join(save_dir, 'fields.html')
        #combined_html.write_html(html_path)

        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")


###########################
# Compare distributions if needed


def is_normal(data, alpha=0.05):
    """
    Adaptive normality test:
    - Uses Shapiro-Wilk for small to medium samples (N < 5000)
    - Uses D’Agostino and Pearson’s test for large samples (N >= 5000)
    """
    n = len(data)
    if n < 5000:
        return stats.shapiro(data).pvalue > alpha
    else:
        return stats.normaltest(data).pvalue > alpha

def compare_distrib(data1, data2, alpha=0.05):
    # Convert and clean
    data1 = np.array(data1)
    data2 = np.array(data2)
    data1 = data1[~np.isnan(data1)]
    data2 = data2[~np.isnan(data2)]

    # Normality check for both datasets
    norm1 = is_normal(data1, alpha)
    norm2 = is_normal(data2, alpha)

    # Choose appropriate test
    if norm1 and norm2:
        # Check for equal variances using Levene's test
        equal_var = stats.levene(data1, data2).pvalue > alpha
        if equal_var:
            test_name = "Student's t-test"
            stat, p_value = stats.ttest_ind(data1, data2, equal_var=True)
        else:
            test_name = "Welch's t-test"
            stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
    else:
        test_name = "Mann-Whitney U"
        stat, p_value = stats.mannwhitneyu(data1, data2, alternative='two-sided')

    # Determine significance stars
    if p_value < 0.001:
        significance = '***'
    elif p_value < 0.01:
        significance = '**'
    elif p_value < 0.05:
        significance = '*'
    else:
        significance = 'ns'

    return {
        'statistic': stat,
        'p_value': p_value,
        'significance': significance,
        'test_used': test_name
    }


############################################################################################################################################
############################################################################################################################################
############################################################################################################################################

##################
# REMAPPING INFO # 
##################


def plot_remapping_all_plotly_mean(all_data_list, distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list, order, original_shapes, labels, reference_shape=1, nb_cells_ponderation=True, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Average # of Place Cells used for comparison',
        'Average Peak Remapping Distance',
        'Average Field Bins Remapping Overlap',
        'Average Peak Remapping Angle',
        'Average Fields Pearson Correlation',
    ]

    # Set Y-lim
    y_ranges = [
        [0,300],
        [0, 15],  # Distances
        [0, 150], # Bins
        [0, 360], # Angles
        [-1.2,1.2] # Correl Coef
    ]

    # Prepare Plotly figure with 4 subplots
    fig = make_subplots(
        rows=1, cols=5,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=len(recordings_list))
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    # Create a list with couples to iterate properly for each animal
    list_plot_data = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list)]

    # Initialize containers for final plot
    average_nb_place_cells_used_tot = []
    average_distances_all_tot = []
    average_overlap_all_tot  = []
    average_angles_all_tot  = []
    average_correl_all_tot  = []

    ##############################################

    # This loop iterates through animals
    for i, plot_data  in enumerate(list_plot_data):

        distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix = plot_data

        # Initialize containers for animal
        average_distances_all = []
        average_overlap_all = []
        average_angle_all = []
        average_correl_all = []
        #
        data_len = []
        check_pairs = []

        # Compute Values for 1 Animal
        for pair_index in pairs_index_list:

            shape_1, shape_2 = shape_pairs[pair_index]
            if shape_1 != reference_shape:
                other_shape = shape_1
            elif shape_2 != reference_shape:
                other_shape = shape_2

            check_pairs.append((shape_1,shape_2))
            average_distances, std_distances, average_overlap, std_overlap, average_angles, std_angles, average_correl, std_correl =  return_remapping_stats(shape_1, shape_2, shape_pairs, distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix, display=False)

            average_distances_cleaned = [v for v in average_distances if not np.isnan(v)]
            average_overlap_cleaned = [v for v in average_overlap if not np.isnan(v)]
            average_angles_cleaned = [v for v in average_angles if not np.isnan(v)]
            average_correl_cleaned = [v for v in average_correl if not np.isnan(v)]

            average_distances_all.append(average_distances_cleaned)
            average_overlap_all.append(average_overlap_cleaned)
            average_angle_all.append(average_angles_cleaned)
            average_correl_all.append(average_correl_cleaned)

            data_len.append(len(average_distances_cleaned))

        # Sort Values according to the Order
        data_len_sorted = [data_len[i] for i in order]
        average_nb_place_cells_used_sorted = np.array(data_len_sorted)
        average_distances_all_sorted = [np.mean(average_distances_all[i]) for i in order]
        average_overlap_all_sorted = [np.mean(average_overlap_all[i]) for i in order]
        average_angles_all_sorted = [np.mean(average_angle_all[i]) for i in order]
        average_correl_all_sorted = [np.mean(average_correl_all[i]) for i in order]

        # Store Values to compute Mean/Std
        average_distances_all_tot.append(average_distances_all_sorted)
        average_overlap_all_tot.append(average_overlap_all_sorted)
        average_angles_all_tot.append(average_angles_all_sorted)
        average_correl_all_tot.append(average_correl_all_sorted)
        average_nb_place_cells_used_tot.append(average_nb_place_cells_used_sorted)

        # Print # of place cells used
        print(f"Animal: {i} | Nb of place cells used: {data_len_sorted}\nMean: {np.mean(data_len_sorted[1:])}")

        ###############
        # PLOT TRACES #
        ###############

        # Add traces
        traces = [
            average_nb_place_cells_used_sorted,
            average_distances_all_sorted,
            average_overlap_all_sorted,
            average_angles_all_sorted,
            average_correl_all_sorted,
        ]

        for col, values in enumerate(traces, start=1):
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines',
                    line=dict(color='black'),
                    opacity=0.2,
                    showlegend=False
                ),
                row=1, col=col
            )

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean/std
    average_nb_place_cells_used_tot = np.array(average_nb_place_cells_used_tot)
    average_distances_all_tot = np.array(average_distances_all_tot)
    average_overlap_all_tot = np.array(average_overlap_all_tot)
    average_angles_all_tot = np.array(average_angles_all_tot)
    average_correl_all_tot = np.array(average_correl_all_tot)
    print(average_distances_all_tot.shape)
    print(average_correl_all_tot.shape)

    all_metrics = [
        (average_nb_place_cells_used_tot, 'cyan', '', 0, None),
        (average_distances_all_tot, 'blue', '', 0, None),
        (average_overlap_all_tot, 'green', '', 0, None),
        (average_angles_all_tot, 'orange', '', 0, None),
        (average_correl_all_tot, 'purple', '', 0, None)
    ]

    for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
        if nb_cells_ponderation:
            mean = np.average(data, axis=0, weights=nb_cells_tot_weights)
            std = weighted_std(data, nb_cells_tot_weights, 0)
        else:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
        upper = mean + std
        lower = mean - std

        # Mean line
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mean,
                mode='lines+markers',
                name=subplot_titles[col-1],
                line=dict(color=color)
            ),
            row=1, col=col
        )

        # Shaded area (std)
        fig.add_trace(
            go.Scatter(
                x=labels + labels[::-1],
                y=upper.tolist() + lower[::-1].tolist(),
                fill='toself',
                fillcolor='rgba(0, 0, 255, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo='skip',
                name='STD | '+subplot_titles[col-1],
                showlegend=True,
            ),
            row=1, col=col
        )

        # Axis settings
        fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

    fig.update_layout(
        title='Place Fields Remapping - MEANS - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=400,
        width=2400,
        showlegend=True,
        template='plotly_white'
    )

    if save_dir is not None:
        html_path = os.path.join(save_dir, 'info_fields_remapping.html')
        fig.write_html(html_path)
        print(f"Figure saved to {html_path}")

    #fig.show()

    return fig

def plot_remapping_all_plotly_animals(all_data_list, distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list, order, original_shapes, labels, reference_shape=1, nb_cells_ponderation=True, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]

    save_dir = kwargs.get('save_dir', None)
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])  # fallback to generic names

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Average # of Place Cells used for comparison',
        'Average Peak Remapping Distance',
        'Average Field Bins Remapping Overlap',
        'Average Peak Remapping Angle',
        'Average Fields Pearson Correlation',
    ]

    # Set Y-lim
    y_ranges = [
        [0, 300],
        [0, 15],  # Distances
        [0, 150], # Bins
        [0, 360], # Angles
        [-1.2, 1.2] # Correl Coef
    ]

    # Prepare Plotly figure 
    fig = make_subplots(
        rows=1, cols=5,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=len(recordings_list))
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)
    print(shape_pairs)
    print(shape_pairs_index)
    print(nb_pairs_tot)

    # Create a list with couples to iterate properly for each animal
    list_both_data = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list)]

    # Initialize containers for final plot
    average_nb_place_cells_used_tot = []
    average_distances_all_tot = []
    average_overlap_all_tot = []
    average_angles_all_tot = []
    average_correl_all_tot = []

    color_palette = px.colors.qualitative.Plotly  # Automatically handles many colors

    ##############################################

    # This loop iterates trhough animals
    for i, both_data  in enumerate(list_both_data):
        
        # Store Animal Name
        animal_label = animal_names[i]
        animal_color = color_palette[i % len(color_palette)]  # Cycle through colors if needed

        distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix = both_data

        # Initialize containers for animal
        average_distances_all = []
        average_overlap_all = []
        average_angles_all = []
        average_correl_all = []

        data_len = []
        check_pairs = []

        # Compute Values for 1 Animal
        for pair_index in pairs_index_list:

            shape_1, shape_2 = shape_pairs[pair_index]
            if shape_1 != reference_shape:
                other_shape = shape_1
            elif shape_2 != reference_shape:
                other_shape = shape_2

            check_pairs.append((shape_1,shape_2))
            average_distances, std_distances, average_overlap, std_overlap, average_angles, std_angles, average_correl, std_correl =  return_remapping_stats(shape_1, shape_2, shape_pairs, distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix, display=False)

            average_distances_cleaned = [v for v in average_distances if not np.isnan(v)]
            average_overlap_cleaned = [v for v in average_overlap if not np.isnan(v)]
            average_angles_cleaned = [v for v in average_angles if not np.isnan(v)]
            average_correl_cleaned = [v for v in average_correl if not np.isnan(v)]

            average_distances_all.append(average_distances_cleaned)
            average_overlap_all.append(average_overlap_cleaned)
            average_angles_all.append(average_angles_cleaned)
            average_correl_all.append(average_correl_cleaned)

            data_len.append(len(average_distances_cleaned))

        # Sort Values according to the Order
        data_len_sorted = [data_len[i] for i in order]
        average_nb_place_cells_used_sorted = np.array(data_len_sorted)
        average_distances_all_sorted = [np.mean(average_distances_all[i]) for i in order]
        average_overlap_all_sorted = [np.mean(average_overlap_all[i]) for i in order]
        average_angles_all_sorted = [np.mean(average_angles_all[i]) for i in order]
        average_correl_all_sorted = [np.mean(average_correl_all[i]) for i in order]

        # Store Values to compute Mean/Std
        average_distances_all_tot.append(average_distances_all_sorted)
        average_overlap_all_tot.append(average_overlap_all_sorted)
        average_angles_all_tot.append(average_angles_all_sorted)
        average_correl_all_tot.append(average_correl_all_sorted)
        average_nb_place_cells_used_tot.append(average_nb_place_cells_used_sorted)

        # Print # of place cells used
        print(f"Animal: {i} | Nb of place cells used: {data_len_sorted}")

        ###############
        # PLOT TRACES #
        ###############

        # Add traces
        traces = [
            average_nb_place_cells_used_sorted,
            average_distances_all_sorted,
            average_overlap_all_sorted,
            average_angles_all_sorted,
            average_correl_all_sorted,
        ]

        for col, values in enumerate(traces, start=1):
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines',
                    line=dict(color='black'),
                    opacity=0.3,
                    showlegend=False,
                ),
                row=1, col=col
            )
        
        for col, values in enumerate(traces, start=1):
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines+markers',
                    line=dict(color=animal_color),
                    opacity=1,
                    name=f'{animal_label}',
                    legendgroup=animal_label,
                    showlegend=(col == 1),
                    hovertemplate=f"<b>{animal_label}</b><br>Shape: %{{x}}<br>Value: %{{y}}<extra></extra>"
                ),
                row=1, col=col
            )
            
    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean/std
    average_nb_place_cells_used_tot = np.array(average_nb_place_cells_used_tot)
    average_distances_all_tot = np.array(average_distances_all_tot)
    average_overlap_all_tot = np.array(average_overlap_all_tot)
    average_angles_all_tot = np.array(average_angles_all_tot)
    average_correl_all_tot = np.array(average_correl_all_tot)

    all_metrics = [
        (average_nb_place_cells_used_tot, 'black', '', 0, None),
        (average_distances_all_tot, 'black', '', 0, None),
        (average_overlap_all_tot, 'black', '', 0, None),
        (average_angles_all_tot, 'black', '', 0, None),
        (average_correl_all_tot, 'black', '', 0, None),
    ]

    for col, (data, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
        if nb_cells_ponderation:
            mean = np.average(data, axis=0, weights=nb_cells_tot_weights)
            std = weighted_std(data, nb_cells_tot_weights, 0)
        else:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
        upper = mean + std
        lower = mean - std

        # Mean line
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mean,
                mode='lines',
                opacity=0.3,
                name=subplot_titles[col-1],
                line=dict(color=color, dash='dot')
            ),
            row=1, col=col
        )

        # Shaded area (std)
        fig.add_trace(
            go.Scatter(
                x=labels + labels[::-1],
                y=upper.tolist() + lower[::-1].tolist(),
                fill='toself',
                fillcolor='rgba(0, 0, 255, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo='skip',
                name='STD | '+subplot_titles[col-1],
                showlegend=True,
            ),
            row=1, col=col
        )

        # Axis settings
        fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

    fig.update_layout(
        title='Place Fields Remapping - ANIMALS - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=400,
        width=2400,
        showlegend=True,
        template='plotly_white'
    )

    if save_dir is not None:
        html_path = os.path.join(save_dir, 'info_fields_remapping.html')
        fig.write_html(html_path)
        print(f"Figure saved to {html_path}")

    #fig.show()

    return fig

def plot_remapping_all_combined(all_data_list, distance_matrices_list, overlap_bins_matrices_list, angle_matrices_list, correl_matrices_list, order, original_shapes, labels, reference_shape=1, nb_cells_ponderation=True, **kwargs):

    save_dir = kwargs.get("save_dir", None)
    animal_names = kwargs.get("animal_names", None)

    fig_1 = plot_remapping_all_plotly_mean(all_data_list, distance_matrices_list, overlap_bins_matrices_list, angle_matrices_list, correl_matrices_list, order, original_shapes, labels, reference_shape, nb_cells_ponderation=nb_cells_ponderation)
    fig_2 = plot_remapping_all_plotly_animals(all_data_list, distance_matrices_list, overlap_bins_matrices_list, angle_matrices_list, correl_matrices_list, order, original_shapes, labels, reference_shape, nb_cells_ponderation=nb_cells_ponderation, animal_names=animal_names)

    fig_1.show()
    fig_2.show()

    if save_dir != None:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_1.update_layout(showlegend=False)
        fig_2.update_layout(showlegend=False)
        fig_1_path = os.path.join(save_dir,'remapping_MEAN_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_1, fig_1_path, height=fig_1.layout.height, width=fig_1.layout.width)
        fig_2_path = os.path.join(save_dir,'remapping_ALLPOP_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_2, fig_2_path, height=fig_2.layout.height, width=fig_2.layout.width)

        fig_1.update_layout(showlegend=True)
        fig_2.update_layout(showlegend=True)

        # Convert each figure to HTML
        fig1_html = to_html(fig_1, full_html=False)
        fig2_html = to_html(fig_2, full_html=False)

        # Combine the HTML representations of both figures
        combined_html = fig1_html + "<br><hr><br>" + fig2_html

        html_path = os.path.join(save_dir, 'remapping_'+original_shapes[reference_shape-1]+'.html')
        #combined_html.write_html(html_path)

        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")

# WITH SHUFFLE
def plot_remapping_all_plotly_mean_with_shuffle(all_data_list, remapping_metrics_data: dict, remapping_metrics_shuffled: dict, order, original_shapes, labels, nb_shuffle, reference_shape=1, nb_cells_ponderation=True, display=False, **kwargs):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    save_dir = kwargs.get('save_dir', None)

    # Check Remapping Dict 
    required_keys = [
        'distance_matrices_list',
        'overlap_bins_matrices_list',
        'angles_matrices_list',
        'correl_matrices_list'
    ]
    for key in required_keys:
        if key not in remapping_metrics_data:
            raise KeyError(f"Missing key: '{key}' in remapping_metrics_data.")
        if not isinstance(remapping_metrics_data[key], list):
            raise TypeError(f"Value for key '{key}' must be a list.")
        if len(remapping_metrics_data[key]) != nb_animal:
            raise ValueError(f"List for key '{key}' has {len(remapping_metrics_data[key])} elements; expected {nb_animal}.")
    # Check Remapping Shuffled Dict
    required_keys = [
        'distance_matrices_list_SHUFFLE',
        'overlap_bins_matrices_list_SHUFFLE',
        'angles_matrices_list_SHUFFLE',
        'correl_matrices_list_SHUFFLE'
    ]
    for key in required_keys:
        if key not in remapping_metrics_shuffled:
            raise KeyError(f"Missing key: '{key}' in remapping_metrics_shuffled.")
        if not isinstance(remapping_metrics_shuffled[key], list):
            raise TypeError(f"Value for key '{key}' must be a list.")
        if len(remapping_metrics_shuffled[key]) != nb_animal:
            raise ValueError(f"List for key '{key}' has {len(remapping_metrics_shuffled[key])} elements; expected {nb_animal}.")

    ###########################
    # EXTRACT DATA FROM DICTS #
    ###########################

    distance_matrices_list =  remapping_metrics_data['distance_matrices_list']
    overlap_bins_matrices_list = remapping_metrics_data['overlap_bins_matrices_list']
    angles_matrices_list = remapping_metrics_data['angles_matrices_list']
    correl_matrices_list = remapping_metrics_data['correl_matrices_list']

    distance_matrices_list_SHUFFLE =  remapping_metrics_shuffled['distance_matrices_list_SHUFFLE']
    overlap_bins_matrices_list_SHUFFLE = remapping_metrics_shuffled['overlap_bins_matrices_list_SHUFFLE']
    angles_matrices_list_SHUFFLE = remapping_metrics_shuffled['angles_matrices_list_SHUFFLE']
    correl_matrices_list_SHUFFLE = remapping_metrics_shuffled['correl_matrices_list_SHUFFLE']

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Average # of Place Cells used for comparison',
        'Average Peak Remapping Distance',
        'Average Field Bins Remapping Overlap',
        'Average Peak Remapping Angle',
        'Average Fields Pearson Correlation',
    ]

    # Set Y-lim
    y_ranges = [
        [0,300],
        [0, 15],  # Distances
        [0, 150], # Bins
        [0, 360], # Angles
        [-1.2,2] # Correl Coef
    ]

    # Prepare Plotly figure with 4 subplots
    fig = make_subplots(
        rows=1, cols=5,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=len(recordings_list))
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    # Create a list with couples to iterate properly for each animal
    list_plot_data = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list)]
    list_plot_shuffled = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list_SHUFFLE, overlap_bins_matrices_list_SHUFFLE, angles_matrices_list_SHUFFLE, correl_matrices_list_SHUFFLE)]

    # Initialize containers for final plot
    average_nb_place_cells_used_tot = []
    average_distances_all_tot = []
    average_overlap_all_tot  = []
    average_angles_all_tot  = []
    average_correl_all_tot  = []
    average_distances_all_shuffled_tot = []
    average_overlap_all_shuffled_tot  = []
    average_angles_all_shuffled_tot  = []
    average_correl_all_shuffled_tot  = []
    # Initialize containers for all data to compute t-test
    full_distances_all_sorted = [[] for k in order] # each element = each pair contains all values (all animals)
    full_distances_all_sorted_shuffled = [[] for k in order]
    full_overlap_all_sorted = [[] for k in order]
    full_overlap_all_sorted_shuffled = [[] for k in order]
    full_angles_all_sorted = [[] for k in order]
    full_angles_all_sorted_shuffled = [[] for k in order]
    full_correl_all_sorted = [[] for k in order]
    full_correl_all_sorted_shuffled = [[] for k in order]

    ##############################################

    # This loop iterates through animals
    for i, plot_data  in enumerate(list_plot_data):

        distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix = plot_data
        distance_matrix_SHUFFLE, overlap_bins_matrix_SHUFFLE, angle_matrix_SHUFFLE, correl_matrix_SHUFFLE = list_plot_shuffled[i]

        # Initialize containers for animal
        average_distances_all = []
        average_overlap_all = []
        average_angle_all = []
        average_correl_all = []
        average_distances_all_shuffled = []
        average_overlap_all_shuffled = []
        average_angle_all_shuffled = []
        average_correl_all_shuffled = []

        #
        data_len = []
        check_pairs = []

        # Compute Values for 1 Animal
        for pair_index in pairs_index_list:

            shape_1, shape_2 = shape_pairs[pair_index]
            if shape_1 != reference_shape:
                other_shape = shape_1
            elif shape_2 != reference_shape:
                other_shape = shape_2

            check_pairs.append((shape_1,shape_2))
            average_distances, std_distances, average_overlap, std_overlap, average_angles, std_angles, average_correl, std_correl =  return_remapping_stats(
                                                                                                                                                            shape_1, 
                                                                                                                                                            shape_2, 
                                                                                                                                                            shape_pairs, 
                                                                                                                                                            distance_matrix, 
                                                                                                                                                            overlap_bins_matrix, 
                                                                                                                                                            angle_matrix, 
                                                                                                                                                            correl_matrix, 
                                                                                                                                                            display=False
                                                                                                                                                            )

            average_distances_shuffled, std_distances, average_overlap_shuffled, std_overlap, average_angles_shuffled, std_angles, average_correl_shuffled, std_correl =  return_remapping_stats(
                                                                                                                                                            shape_1, 
                                                                                                                                                            shape_2, 
                                                                                                                                                            shape_pairs, 
                                                                                                                                                            distance_matrix_SHUFFLE, 
                                                                                                                                                            overlap_bins_matrix_SHUFFLE, 
                                                                                                                                                            angle_matrix_SHUFFLE, 
                                                                                                                                                            correl_matrix_SHUFFLE, 
                                                                                                                                                            display=False
                                                                                                                                                            )

            average_distances_cleaned = [v for v in average_distances if not np.isnan(v)]
            average_overlap_cleaned = [v for v in average_overlap if not np.isnan(v)]
            average_angles_cleaned = [v for v in average_angles if not np.isnan(v)]
            average_correl_cleaned = [v for v in average_correl if not np.isnan(v)]
            average_distances_SHUFFLED_cleaned = [v for v in average_distances_shuffled if not np.isnan(v)]
            average_overlap_SHUFFLED_cleaned = [v for v in average_overlap_shuffled if not np.isnan(v)]
            average_angles_SHUFFLED_cleaned = [v for v in average_angles_shuffled if not np.isnan(v)]
            average_correl_SHUFFLED_cleaned = [v for v in average_correl_shuffled if not np.isnan(v)]

            #print("len for each pair")
            #print(len(average_distances_cleaned))
            #print(len(average_distances_SHUFFLED_cleaned))

            average_distances_all.append(average_distances_cleaned)
            average_overlap_all.append(average_overlap_cleaned)
            average_angle_all.append(average_angles_cleaned)
            average_correl_all.append(average_correl_cleaned)
            average_distances_all_shuffled.append(average_distances_SHUFFLED_cleaned)
            average_overlap_all_shuffled.append(average_overlap_SHUFFLED_cleaned)
            average_angle_all_shuffled.append(average_angles_SHUFFLED_cleaned)
            average_correl_all_shuffled.append(average_correl_SHUFFLED_cleaned)

            data_len.append(len(average_distances_cleaned))

        # Sort Mean Values according to the Order
        data_len_sorted = [data_len[i] for i in order]
        average_nb_place_cells_used_sorted = np.array(data_len_sorted)
        average_distances_all_sorted = [np.mean(average_distances_all[i]) for i in order]
        average_overlap_all_sorted = [np.mean(average_overlap_all[i]) for i in order]
        average_angles_all_sorted = [np.mean(average_angle_all[i]) for i in order]
        average_correl_all_sorted = [np.mean(average_correl_all[i]) for i in order]
        average_distances_all_sorted_shuffled = [np.mean(average_distances_all_shuffled[i]) for i in order]
        average_overlap_all_sorted_shuffled  = [np.mean(average_overlap_all_shuffled[i]) for i in order]
        average_angles_all_sorted_shuffled  = [np.mean(average_angle_all_shuffled[i]) for i in order]
        average_correl_all_sorted_shuffled  = [np.mean(average_correl_all_shuffled[i]) for i in order]

        # Sort ALL Mean Values accoridng to the Order
        animal_distances_all_sorted = [average_distances_all[i] for i in order] # all the distances for 1 animal for the shapes in order
        animal_distances_all_sorted_shuffled = [average_distances_all_shuffled[i] for i in order]
        animal_overlap_all_sorted = [average_overlap_all[i] for i in order]
        animal_overlap_all_sorted_shuffled = [average_overlap_all_shuffled[i] for i in order]
        animal_angles_all_sorted = [average_angle_all[i] for i in order]
        animal_angles_all_sorted_shuffled = [average_angle_all_shuffled[i] for i in order]
        animal_correl_all_sorted = [average_correl_all[i] for i in order]
        animal_correl_all_sorted_shuffled = [average_correl_all_shuffled[i] for i in order]

        # Store Values to compute t-test
        for u in range(len(order)):
            #
            full_distances_all_sorted[u] += animal_distances_all_sorted[u]
            full_distances_all_sorted_shuffled[u] += animal_distances_all_sorted_shuffled[u]
            #
            full_overlap_all_sorted[u] += animal_overlap_all_sorted[u]
            full_overlap_all_sorted_shuffled[u] += animal_overlap_all_sorted_shuffled[u]
            #
            full_angles_all_sorted[u] += animal_angles_all_sorted[u]
            full_angles_all_sorted_shuffled[u] += animal_angles_all_sorted_shuffled[u]
            #
            full_correl_all_sorted[u] += animal_correl_all_sorted[u]
            full_correl_all_sorted_shuffled[u] += animal_correl_all_sorted_shuffled[u]

        # Store Values to compute Mean/Std
        average_distances_all_tot.append(average_distances_all_sorted)
        average_overlap_all_tot.append(average_overlap_all_sorted)
        average_angles_all_tot.append(average_angles_all_sorted)
        average_correl_all_tot.append(average_correl_all_sorted)
        average_nb_place_cells_used_tot.append(average_nb_place_cells_used_sorted)
        average_distances_all_shuffled_tot.append(average_distances_all_sorted_shuffled)
        average_overlap_all_shuffled_tot.append(average_overlap_all_sorted_shuffled)
        average_angles_all_shuffled_tot.append(average_angles_all_sorted_shuffled)
        average_correl_all_shuffled_tot.append(average_correl_all_sorted_shuffled)

        # Print # of place cells used
        print(f"Animal: {i} | Nb of place cells used: {data_len_sorted}\nMean: {np.mean(data_len_sorted[1:])}")

        ###############
        # PLOT TRACES #
        ###############

        # Add traces
        traces = [
            average_nb_place_cells_used_sorted,
            average_distances_all_sorted,
            average_overlap_all_sorted,
            average_angles_all_sorted,
            average_correl_all_sorted,
        ]

        for col, values in enumerate(traces, start=1):
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines',
                    line=dict(color='black'),
                    opacity=0.2,
                    showlegend=False
                ),
                row=1, col=col
            )

    print("Nb Cells Used for Stats:")
    print([len(ld)for ld in full_distances_all_sorted])
    print("Nb Cells SHUFFLE Used for Stats:")
    print([len(ld)for ld in full_distances_all_sorted_shuffled])

    # Compute T-TEST for the population
    t_test_distances = []
    t_test_overlap = []
    t_test_angles= []
    t_test_correl = []
    for g in range(len(order)):
        # Distances
        data1 = full_distances_all_sorted[g]
        data2 = full_distances_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_distances.append([stat, p_value, significance, test_used])
        # Overlap
        data1 = full_overlap_all_sorted[g]
        data2 = full_overlap_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_overlap.append([stat, p_value, significance, test_used])
        # Angles
        data1 = full_angles_all_sorted[g]
        data2 = full_angles_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_angles.append([stat, p_value, significance, test_used])
        # Correl
        data1 = full_correl_all_sorted[g]
        data2 = full_correl_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_correl.append([stat, p_value, significance, test_used])
    t_test_all = [
        t_test_distances,
        t_test_overlap,
        t_test_angles,
        t_test_correl
    ]

    # Display T-TEST
    if display:
        print("==== T-TEST ====")
        t_test_labels = ['distances', 'overlap', 'angles', 'correl']
        for l, t_test_list in enumerate(t_test_all):
            print('=='+t_test_labels[l]+'==')
            print(np.array(t_test_list).T)
            print()

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean/std
    average_nb_place_cells_used_tot = np.array(average_nb_place_cells_used_tot)
    average_distances_all_tot = np.array(average_distances_all_tot)
    average_overlap_all_tot = np.array(average_overlap_all_tot)
    average_angles_all_tot = np.array(average_angles_all_tot)
    average_correl_all_tot = np.array(average_correl_all_tot)

    average_distances_all_shuffled_tot = np.array(average_distances_all_shuffled_tot)
    average_overlap_all_shuffled_tot = np.array(average_overlap_all_shuffled_tot)
    average_angles_all_shuffled_tot = np.array(average_angles_all_shuffled_tot)
    average_correl_all_shuffled_tot = np.array(average_correl_all_shuffled_tot)

    #print('SHAPES')
    #print(average_distances_all_shuffled_tot.shape)
    #print(average_distances_all_tot.shape)

    all_metrics = [
        (average_nb_place_cells_used_tot, None, 'cyan', '', 0, None),
        (average_distances_all_tot, average_distances_all_shuffled_tot, 'blue', '', 0, None),
        (average_overlap_all_tot, average_overlap_all_shuffled_tot, 'green', '', 0, None),
        (average_angles_all_tot, average_angles_all_shuffled_tot, 'orange', '', 0, None),
        (average_correl_all_tot, average_correl_all_shuffled_tot, 'purple', '', 0, None)
    ]

    for col, (data, data_shuffled, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
        if nb_cells_ponderation:
            mean = np.average(data, axis=0, weights=nb_cells_tot_weights)
            std = weighted_std(data, nb_cells_tot_weights, 0)
        else:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
        upper = mean + std
        lower = mean - std
        if isinstance(data_shuffled, np.ndarray):
            if nb_cells_ponderation:
                mean_shuffled = np.average(data_shuffled, axis=0, weights=nb_cells_tot_weights)
                std_shuffled = weighted_std(data_shuffled, nb_cells_tot_weights, 0)
            else:
                mean_shuffled = data_shuffled.mean(axis=0)
                std_shuffled = data_shuffled.std(axis=0)
            upper_shuffled = mean_shuffled + std_shuffled
            lower_shuffled = mean_shuffled - std_shuffled

        # Mean line Data
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mean,
                mode='lines+markers',
                name=subplot_titles[col-1],
                line=dict(color=color)
            ),
            row=1, col=col
        )
        # Std area Data 
        fig.add_trace(
            go.Scatter(
                x=labels + labels[::-1],
                y=upper.tolist() + lower[::-1].tolist(),
                fill='toself',
                fillcolor='rgba(0, 0, 255, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo='skip',
                name='STD | '+subplot_titles[col-1],
                showlegend=True,
            ),
            row=1, col=col
        )

        if isinstance(data_shuffled, np.ndarray):
            # Mean line Shuffled
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=mean_shuffled,
                    mode='lines+markers',
                    line=dict(color='rgba(201,0,0,1)', dash='dash'),
                    name='Shuffle '+str(nb_shuffle * nb_animal),
                    showlegend=True,
                ),
                row=1, col=col
            )
            # Std area Shuffled
            fig.add_trace(
                go.Scatter(
                    x=labels + labels[::-1],
                    y=upper_shuffled.tolist() + lower_shuffled[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(201, 0, 0, 0.1)',
                    line=dict(color='rgba(0,0,0,0)'),
                    hoverinfo='skip',
                    name='STD | Shuffle '+str(nb_shuffle * nb_animal),
                    showlegend=True,
                ),
                row=1, col=col
            )
            # Add T-TEST results
            for m in range(len(mean)):
                fig.add_trace(go.Scatter(
                    x=[labels[m]],
                    y=[max(np.max(mean),np.max(mean_shuffled))*1.2], 
                    text=[t_test_all[col-2][m][2]],
                    mode="text",
                    textposition="middle center", 
                    showlegend=False
                ),
                row=1, col=col
                )

        # Axis settings
        fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

    fig.update_layout(
        title='Place Fields Remapping - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=400,
        width=2400,
        showlegend=True,
        template='plotly_white'
    )

    if True:
        if save_dir is not None:
            html_path = os.path.join(save_dir, 'info_fields_remapping_'+str(original_shapes[reference_shape-1])+'.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

    #fig.show()

    return fig

# Spatial Correlation Comparison (Colgin et al = keep all rate map for place cells, Here = we put to zero every bin outside place field)
def plot_comparison_pearson_correlation(
                                        all_data_list, 
                                        correl_matrices_list, 
                                        correl_matrices_list_SHUFFLE, 
                                        correl_matrices_Colgin_list, 
                                        correl_matrices_Colgin_list_SHUFFLE, 
                                        order, 
                                        original_shapes, 
                                        labels, 
                                        nb_shuffle,
                                        reference_shape=1, 
                                        nb_cells_ponderation=True,
                                        display=False,
                                        **kwargs
                                        ):

    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    save_dir = kwargs.get('save_dir', None)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Average Fields Pearson Correlation (only fields)',
        'Average Spatial Correlation (Colgin)'
    ]

    # Set Y-lim
    y_ranges = [
        [-1.2,2], # Correl Coef
        [-1.2,2]  
    ]

    # Prepare Plotly figure with 2 subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=len(recordings_list))
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    # Create a list with couples to iterate properly for each animal
    list_plot_data = [(a, b) for a, b in zip(correl_matrices_list, correl_matrices_Colgin_list)]
    list_plot_shuffled = [(a, b) for a, b in zip(correl_matrices_list_SHUFFLE, correl_matrices_Colgin_list_SHUFFLE)]

    # Initialize containers for final plot
    average_correl_all_tot  = []
    average_correl_all_shuffled_tot  = []
    #
    average_correl_Colgin_all_tot  = []
    average_correl_Colgin_all_shuffled_tot  = []

    # Initialize containers for all data to compute t-test
    full_correl_all_sorted = [[] for k in order]
    full_correl_all_sorted_shuffled = [[] for k in order]
    #
    full_correl_Colgin_all_sorted = [[] for k in order]
    full_correl_Colgin_all_sorted_shuffled = [[] for k in order]

    ##############################################

    # This loop iterates through animals
    for i, plot_data  in enumerate(list_plot_data):

        correl_matrix, correl_Colgin_matrix = plot_data
        correl_matrix_SHUFFLE, correl_Colgin_matrix_SHUFFLE = list_plot_shuffled[i]

        if display:
            print("Raw Matrix Shapes")
            print(correl_matrix.shape, correl_Colgin_matrix.shape)
            print(correl_matrix_SHUFFLE.shape, correl_Colgin_matrix_SHUFFLE.shape)
            print()

        # Initialize containers for animal
        average_correl_all = []
        average_correl_all_shuffled = []
        #
        average_correl_Colgin_all = []
        average_correl_Colgin_all_shuffled = []

        #
        data_len = []
        check_pairs = []

        # Compute Values for 1 Animal
        for pair_index in pairs_index_list:

            shape_1, shape_2 = shape_pairs[pair_index]
            if shape_1 != reference_shape:
                other_shape = shape_1
            elif shape_2 != reference_shape:
                other_shape = shape_2

            check_pairs.append((shape_1,shape_2))
            ######################################################################################
            # RETURN REMAPPING STATS NEEDS TO BE CHANGED !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

            # Check pair index
            if return_shapes_pair_element_index(shape_1, shape_2, shape_pairs) != pair_index:
                raise ValueError(return_shapes_pair_element_index(shape_1, shape_2, shape_pairs), pair_index)

            # Compute averages
            pair_correl_matrix = correl_matrix[:,pair_index,:,:]
            _, N, M = pair_correl_matrix.shape
            tri_indices = np.triu_indices(N) # # Extract unique elements by taking only upper triangle elements
            pair_correl_matrix = np.array([matrix[tri_indices] for matrix in pair_correl_matrix])
            average_correl = np.nanmean(pair_correl_matrix, axis=1)
            #
            pair_correl_Colgin_matrix = correl_Colgin_matrix[:,pair_index]
            average_correl_colgin = pair_correl_Colgin_matrix.copy()
            # Check shapes
            if display:
                print(f"pair_correl_Colgin_matrix: {pair_correl_Colgin_matrix.shape}")
                print(f"pair_correl_matrix: {pair_correl_matrix.shape}")
                print(f"average_correl_colgin: {average_correl_colgin.shape}")
                print(f"average_correl: {average_correl.shape}\n")

            # Compute averages SHUFFLE
            pair_correl_matrix_SHUFFLE = correl_matrix_SHUFFLE[:,pair_index,:,:]
            _, N, M = pair_correl_matrix_SHUFFLE.shape
            tri_indices = np.triu_indices(N) # # Extract unique elements by taking only upper triangle elements
            pair_correl_matrix_SHUFFLE = np.array([matrix[tri_indices] for matrix in pair_correl_matrix_SHUFFLE])
            average_correl_SHUFFLE = np.nanmean(pair_correl_matrix_SHUFFLE, axis=1)
            #
            pair_correl_Colgin_matrix_SHUFFLE = correl_Colgin_matrix_SHUFFLE[:,pair_index]
            average_correl_colgin_SHUFFLE = pair_correl_Colgin_matrix_SHUFFLE.copy()
            # Check shapes
            if display:
                print("SHUFFLE:")
                print(f"pair_correl_Colgin_matrix: {pair_correl_Colgin_matrix_SHUFFLE.shape}")
                print(f"pair_correl_matrix: {pair_correl_matrix_SHUFFLE.shape}")
                print(f"average_correl_colgin: {average_correl_colgin_SHUFFLE.shape}")
                print(f"average_correl_SHUFFLE: {average_correl_SHUFFLE.shape}\n")

            average_correl_cleaned = [v for v in average_correl if not np.isnan(v)]
            average_correl_Colgin_cleaned = [v for v in average_correl_colgin if not np.isnan(v)]
            average_correl_SHUFFLED_cleaned = [v for v in average_correl_SHUFFLE if not np.isnan(v)]
            average_correl_Colgin_SHUFFLED_cleaned = [v for v in average_correl_colgin_SHUFFLE if not np.isnan(v)]

            average_correl_all.append(average_correl_cleaned)
            average_correl_Colgin_all.append(average_correl_Colgin_cleaned)
            average_correl_all_shuffled.append(average_correl_SHUFFLED_cleaned)
            average_correl_Colgin_all_shuffled.append(average_correl_Colgin_SHUFFLED_cleaned)

            data_len.append(len(average_correl_cleaned))

        # Sort Mean Values according to the Order
        data_len_sorted = [data_len[i] for i in order]
        average_nb_place_cells_used_sorted = np.array(data_len_sorted)
        average_correl_all_sorted = [np.mean(average_correl_all[i]) for i in order]
        average_correl_Colgin_all_sorted = [np.mean(average_correl_Colgin_all[i]) for i in order]
        average_correl_all_sorted_shuffled  = [np.mean(average_correl_all_shuffled[i]) for i in order]
        average_correl_Colgin_all_sorted_shuffled  = [np.mean(average_correl_Colgin_all_shuffled[i]) for i in order]

        # Sort ALL Mean Values accoridng to the Order
        animal_correl_all_sorted = [average_correl_all[i] for i in order]
        animal_correl_Colgin_all_sorted = [average_correl_Colgin_all[i] for i in order]
        animal_correl_all_sorted_shuffled = [average_correl_all_shuffled[i] for i in order]
        animal_correl_Colgin_all_sorted_shuffled = [average_correl_Colgin_all_shuffled[i] for i in order]

        # Store Values to compute t-test
        for u in range(len(order)):
            #
            full_correl_all_sorted[u] += animal_correl_all_sorted[u]
            full_correl_all_sorted_shuffled[u] += animal_correl_all_sorted_shuffled[u]
            #
            full_correl_Colgin_all_sorted[u] += animal_correl_Colgin_all_sorted[u]
            full_correl_Colgin_all_sorted_shuffled[u] += animal_correl_Colgin_all_sorted_shuffled[u]

        # Store Values to compute Mean/Std
        average_correl_all_tot.append(average_correl_all_sorted)
        average_correl_Colgin_all_tot.append(average_correl_Colgin_all_sorted)
        average_correl_all_shuffled_tot.append(average_correl_all_sorted_shuffled)
        average_correl_Colgin_all_shuffled_tot.append(average_correl_Colgin_all_sorted_shuffled)

        # Print # of place cells used
        print(f"Animal: {i} | Nb of place cells used: {data_len_sorted}\nMean: {np.mean(data_len_sorted[1:])}")

        ###############
        # PLOT TRACES #
        ###############

        # Add traces
        traces = [
            average_correl_all_sorted,
            average_correl_Colgin_all_sorted,
        ]

        for col, values in enumerate(traces, start=1):
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines',
                    line=dict(color='black'),
                    opacity=0.2,
                    showlegend=False
                ),
                row=1, col=col
            )

    #print("Nb Cells Used for Stats:")
    #print([len(ld)for ld in full_distances_all_sorted])
    #print("Nb Cells SHUFFLE Used for Stats:")
    #print([len(ld)for ld in full_distances_all_sorted_shuffled])

    # Compute T-TEST for the population
    t_test_correl = []
    t_test_correl_Colgin = []
    for g in range(len(order)):
        # Correl
        data1 = full_correl_all_sorted[g]
        data2 = full_correl_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_correl.append([stat, p_value, significance, test_used])
        # Correl Colgin
        data1 = full_correl_Colgin_all_sorted[g]
        data2 = full_correl_Colgin_all_sorted_shuffled[g]
        result = compare_distrib(data1, data2)
        stat, p_value, significance, test_used = (
                                                    result['statistic'],
                                                    result['p_value'],
                                                    result['significance'],
                                                    result['test_used']
                                                )
        t_test_correl_Colgin.append([stat, p_value, significance, test_used])
    t_test_all = [
        t_test_correl,
        t_test_correl_Colgin
    ]

    # Display T-TEST
    if display:
        print("==== T-TEST ====")
        t_test_labels = ['correl','correl_Colgin']
        for l, t_test_list in enumerate(t_test_all):
            print('=='+t_test_labels[l]+'==')
            print(np.array(t_test_list).T)
            print()

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean/std
    average_correl_all_tot = np.array(average_correl_all_tot)
    average_correl_all_shuffled_tot = np.array(average_correl_all_shuffled_tot)
    average_correl_Colgin_all_tot = np.array(average_correl_Colgin_all_tot)
    average_correl_Colgin_all_shuffled_tot = np.array(average_correl_Colgin_all_shuffled_tot)

    #print('SHAPES')
    #print(average_distances_all_shuffled_tot.shape)
    #print(average_distances_all_tot.shape)

    all_metrics = [
        (average_correl_all_tot, average_correl_all_shuffled_tot, 'purple', '', 0, None),
        (average_correl_Colgin_all_tot, average_correl_Colgin_all_shuffled_tot, 'orange', '', 0, None),
    ]

    for col, (data, data_shuffled, color, ylabel, y_min, y_max) in enumerate(all_metrics, start=1):
        if nb_cells_ponderation:
            mean = np.average(data, axis=0, weights=nb_cells_tot_weights)
            std = weighted_std(data, nb_cells_tot_weights, 0)
        else:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
        upper = mean + std
        lower = mean - std
        if isinstance(data_shuffled, np.ndarray):
            if nb_cells_ponderation:
                mean_shuffled = np.average(data_shuffled, axis=0, weights=nb_cells_tot_weights)
                std_shuffled = weighted_std(data_shuffled, nb_cells_tot_weights, 0)
            else:
                mean_shuffled = data_shuffled.mean(axis=0)
                std_shuffled = data_shuffled.std(axis=0)
            upper_shuffled = mean_shuffled + std_shuffled
            lower_shuffled = mean_shuffled - std_shuffled

        # Mean line Data
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mean,
                mode='lines+markers',
                name=subplot_titles[col-1],
                line=dict(color=color)
            ),
            row=1, col=col
        )
        # Std area Data 
        fig.add_trace(
            go.Scatter(
                x=labels + labels[::-1],
                y=upper.tolist() + lower[::-1].tolist(),
                fill='toself',
                fillcolor='rgba(0, 0, 255, 0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo='skip',
                name='STD | '+subplot_titles[col-1],
                showlegend=True,
            ),
            row=1, col=col
        )

        if isinstance(data_shuffled, np.ndarray):
            # Mean line Shuffled
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=mean_shuffled,
                    mode='lines+markers',
                    line=dict(color='rgba(201,0,0,1)', dash='dash'),
                    name='Shuffle '+str(nb_shuffle * nb_animal),
                    showlegend=True,
                ),
                row=1, col=col
            )
            # Std area Shuffled
            fig.add_trace(
                go.Scatter(
                    x=labels + labels[::-1],
                    y=upper_shuffled.tolist() + lower_shuffled[::-1].tolist(),
                    fill='toself',
                    fillcolor='rgba(201, 0, 0, 0.1)',
                    line=dict(color='rgba(0,0,0,0)'),
                    hoverinfo='skip',
                    name='STD | Shuffle '+str(nb_shuffle * nb_animal),
                    showlegend=True,
                ),
                row=1, col=col
            )
            # Add T-TEST results
            for m in range(len(mean)):
                fig.add_trace(go.Scatter(
                    x=[labels[m]],
                    y=[max(np.max(mean),np.max(mean_shuffled))*1.2], 
                    text=[t_test_all[col-2][m][2]],
                    mode="text",
                    textposition="middle center", 
                    showlegend=False
                ),
                row=1, col=col
                )

        # Axis settings
        fig.update_yaxes(range=y_ranges[col-1], row=1, col=col) #title_text=ylabel

    fig.update_layout(
        title='Place Fields Correl | Method Comparison - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=400,
        width=1200,
        showlegend=True,
        template='plotly_white'
    )

    if False:
        if save_dir is not None:
            html_path = os.path.join(save_dir, 'correl_methods_test_'+str(original_shapes[reference_shape-1])+'.html')
            fig.write_html(html_path)
            print(f"Figure saved to {html_path}")

    #fig.show()

    return fig


###################################
# REPRESENTATIONAL DRIFT INFO OLD #
###################################


######

def plot_drifting_all_plotly_all(all_data_list, representational_drift_matrices_list, order, labels, reference_shape=1, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    # Store nb_cells_tot for eahc animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells in '+str(original_shapes[reference_shape-1]),
        'Non-Place Cells in '+str(original_shapes[reference_shape-1]),
        'Inactive Cells in '+str(original_shapes[reference_shape-1])
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(0, 51, 102, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(255, 105, 180, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(    # mean fig over all animals
        rows=1, cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )
    list_figs = [] # list of figs for each animal

    ##############################################

    # Initialize containers for fig_tot
    place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    # This loop iterates through animals
    for i, drift_matrix  in enumerate(representational_drift_matrices_list):

        fig_animal = make_subplots(    
                                    rows=1, cols=3,
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.05
                    )
        
        # Initialize containers for fig_animal
        place_cells_drift_animal = [[], [], []]
        non_place_cells_drift_animal = [[], [], []]
        inactive_cells_drift_animal = [[], [], []]
        lists_drift_animal = [
                                place_cells_drift_animal,
                                non_place_cells_drift_animal,
                                inactive_cells_drift_animal
        ]

        for j in range(drift_matrix[0].shape[1]):      

            raw_order = []

            for pair_index in pairs_index_list:

                shape_1, shape_2 = shape_pairs[pair_index]
                if shape_1 != reference_shape:
                    raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                raw_order.append(shape_2)
                
                lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

            # Reorder the data
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
            lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
            lists_drift_animal[j][1] = [order_map[k] for k in order]
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
            lists_drift_animal[j][2] = [order_map[k] for k in order]

            # Store Values to compute Mean across animals
            lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
            lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
            lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

            if j==0: # Subplot 1 | place cells
                fig_animal.add_trace(
                    go.Bar(
                        name='Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][0],
                        opacity=0.9,
                        marker_color=color_sets[j][0],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Non-Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][1],
                        opacity=0.9,
                        marker_color=color_sets[j][1],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Inactive Cells',
                        x=labels,
                        y=lists_drift_animal[j][2],
                        opacity=0.9,
                        marker_color=color_sets[j][2],
                    ),
                    row=1, col=j+1,
                )

            elif j==1: # Subplot 2 | active cells
                fig_animal.add_trace(
                    go.Bar(
                        name='Non-Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][1],
                        opacity=0.9,
                        marker_color=color_sets[j][1],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][0],
                        opacity=0.9,
                        marker_color=color_sets[j][0],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Inactive Cells',
                        x=labels,
                        y=lists_drift_animal[j][2],
                        opacity=0.9,
                        marker_color=color_sets[j][2],
                    ),
                    row=1, col=j+1,
                )
            
            elif j==2: # Subplot 3 | inactive cells
                fig_animal.add_trace(
                    go.Bar(
                        name='Inactive Cells',
                        x=labels,
                        y=lists_drift_animal[j][2],
                        opacity=0.9,
                        marker_color=color_sets[j][2],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Non-Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][1],
                        opacity=0.9,
                        marker_color=color_sets[j][1],
                    ),
                    row=1, col=j+1,
                )
                fig_animal.add_trace(
                    go.Bar(
                        name='Place Cells',
                        x=labels,
                        y=lists_drift_animal[j][0],
                        opacity=0.9,
                        marker_color=color_sets[j][0],
                    ),
                    row=1, col=j+1,
                )

            #######################################################

            """
            # Plot the data 
            fig_animal.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=lists_drift_animal[j][0],
                    opacity=0.9,
                    marker_color=color_sets[j][0],
                ),
                row=1, col=j+1,
            )
            fig_animal.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=lists_drift_animal[j][1],
                    opacity=0.9,
                    marker_color=color_sets[j][1],
                ),
                row=1, col=j+1,
            )
            fig_animal.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=lists_drift_animal[j][2],
                    opacity=0.9,
                    marker_color=color_sets[j][2],
                ),
                row=1, col=j+1,
            )
            """

            # Legend spacer
            fig_animal.add_trace(
                go.Bar(
                    x=[None], y=[None],
                    name='----------',  # slightly bigger spacer
                    marker_color='rgba(0,0,0,0)',
                    showlegend=True,
                    hoverinfo='skip',
                    opacity=0
                )
            )

        fig_animal.update_layout(
            title=f'Functional Remapping - {animal_names[i]} - Reference: '+str(original_shapes[reference_shape-1]),
            title_x=0.5,
            title_y=0.9,
            height=500,
            width=1200,
            showlegend=True,
            barmode='stack',
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1
            )
        )

        # Save fig_animal in list
        list_figs.append(copy.deepcopy(fig_animal))

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean
    place_cells_drift_tot = np.array(place_cells_drift_tot)
    non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
    inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

    if nb_cells_ponderation:
        # Compute ponderated means
        print()
        place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
    else:
        # Compute mean
        place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
        non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
        inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    # Plot the data 
    for k, data_tot in enumerate(lists_drift_tot):

        # Order of plot is changed for each subplots:
        # For subplot 1 (place cells) -> place cells / active cells / inactive cells 
        # For subplot 2 (active cells) -> active cells / place cells / inactive cells 
        # For subplot 3 (inactive cells) ->  inactive cells / active cells / place cells

        if k==0: # Subplot 1 | place cells
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )

        elif k==1: # Subplot 2 | active cells
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )
        
        elif k==2: # Subplot 3 | inactive cells
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )

        # Legend spacer
        fig_tot.add_trace(go.Bar(
            x=[None], y=[None],
            name='----------',  # slightly bigger spacer
            marker_color='rgba(0,0,0,0)',
            showlegend=True,
            hoverinfo='skip',
            opacity=0
        ))

    fig_tot.update_layout(
        title='Functional Remapping - Population Average - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=500,
        width=1200,
        showlegend=True,
        barmode='stack',
        legend=dict(
            font=dict(size=9),
            bordercolor='LightGray',
            borderwidth=1
        ),
    )

    fig_tot.show()

    if not plot_only_average:
        for fig in list_figs:
            fig.show()
    

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_MEAN_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_ALLPOP_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_MEAN_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")


    return    

def plot_drifting_all_plotly_all_POLAR(all_data_list, representational_drift_matrices_list, order, labels, reference_shape=1, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]
    labels_theta = [360*k/len(labels) for k in range(len(labels))]
    labels_theta += [labels_theta[0]] # Close loop for line
    labels += [labels[0]]

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    # Store nb_cells_tot for eahc animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells in '+str(original_shapes[reference_shape-1]),
        'Non-Place Cells in '+str(original_shapes[reference_shape-1]),
        'Inactive Cells in '+str(original_shapes[reference_shape-1])
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(0, 51, 102, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(255, 105, 180, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(    # mean fig over all animals
        rows=1, cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )
    list_figs = [] # list of figs for each animal

    ##############################################

    # Initialize containers for fig_tot
    place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    # This loop iterates through animals
    for i, drift_matrix  in enumerate(representational_drift_matrices_list):

        fig_animal = make_subplots(
                                    rows=1, cols=3,
                                    specs=[[{'type': 'polar'}]*3],
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.2
                                )
        
        # Initialize containers for fig_animal
        place_cells_drift_animal = [[], [], []]
        non_place_cells_drift_animal = [[], [], []]
        inactive_cells_drift_animal = [[], [], []]
        lists_drift_animal = [
                                place_cells_drift_animal,
                                non_place_cells_drift_animal,
                                inactive_cells_drift_animal
        ]

        for j in range(drift_matrix[0].shape[1]):      

            raw_order = []

            for pair_index in pairs_index_list:

                shape_1, shape_2 = shape_pairs[pair_index]
                if shape_1 != reference_shape:
                    raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                raw_order.append(shape_2)
                
                lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

            # Reorder the data
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
            lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
            lists_drift_animal[j][1] = [order_map[k] for k in order]
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
            lists_drift_animal[j][2] = [order_map[k] for k in order]

            # Store Values to compute Mean across animals
            lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
            lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
            lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

            place_cells = np.array(lists_drift_animal[j][0])
            non_place_cells = np.array(lists_drift_animal[j][1])
            inactive_cells = np.array(lists_drift_animal[j][2])

            # Compute stacking 
            if j == 0: # Place Cells Subplot
                place_cells_stack = list(place_cells)
                non_place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
            if j == 1: # Active Cells Subplot
                non_place_cells_stack = list(non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
            if j == 2: # Inactive Cells Subplot
                inactive_cells_stack = list(inactive_cells)
                non_place_cells_stack = list(inactive_cells + non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

            place_cells_stack += [place_cells_stack[0]]
            non_place_cells_stack += [non_place_cells_stack[0]]
            inactive_cells_stack += [inactive_cells_stack[0]]

            if j == 0:
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

            if j == 1:
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

            if j == 2: 
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

        # Layout update
        fig_animal.update_layout(
            title=f'Functional Remapping - {animal_names[i]} - Reference: ' + str(original_shapes[reference_shape - 1]),
            title_x=0.5,
            height=500,
            width=1500,
            showlegend=True,
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1,
                x=1
            )
        )
        fig_animal.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            )
        )

        list_figs.append(copy.deepcopy(fig_animal))

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean
    place_cells_drift_tot = np.array(place_cells_drift_tot)
    non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
    inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

    if nb_cells_ponderation:
        # Compute ponderated means
        place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)

    else:
        # Compute mean
        place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
        non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
        inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    # Polar subplot layout
    fig_tot = make_subplots(
        rows=1, cols=3,
        specs=[[{'type': 'polar'}]*3],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    for k, data_tot in enumerate(lists_drift_tot):
        # Extract group data
        place_cells = data_tot[0, :]
        non_place_cells = data_tot[1, :]
        inactive_cells = data_tot[2, :]

        # Compute stacking 
        if k == 0: # Place Cells Subplot
            place_cells_stack = list(place_cells)
            non_place_cells_stack = list(place_cells + non_place_cells)
            inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
        if k == 1: # Active Cells Subplot
            non_place_cells_stack = list(non_place_cells)
            place_cells_stack = list(place_cells + non_place_cells)
            inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
        if k == 2: # Inactive Cells Subplot
            inactive_cells_stack = list(inactive_cells)
            non_place_cells_stack = list(inactive_cells + non_place_cells)
            place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

        place_cells_stack += [place_cells_stack[0]]
        non_place_cells_stack += [non_place_cells_stack[0]]
        inactive_cells_stack += [inactive_cells_stack[0]]

        if k == 0:
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)

        if k == 1:
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)

        if k == 2: 
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)


        

    # Layout update
    fig_tot.update_layout(
        title='Functional Remapping - Population Average - Reference: ' + str(original_shapes[reference_shape - 1]),
        title_x=0.5,
        height=500,
        width=1500,
        showlegend=True,
        legend=dict(
            font=dict(size=9),
            bordercolor='LightGray',
            borderwidth=1,
            x=1
        )
    )
    fig_tot.update_layout(
        polar=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        ),
        polar2=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        ),
        polar3=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        )
    )

    fig_tot.show()

    if not plot_only_average:
        for fig in list_figs:
            fig.show()

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_MEAN_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_ALLPOP_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_MEAN_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")


    return    

def plot_drifting_all_plotly_PC_POLAR(all_data_list, representational_drift_matrices_list, order, labels, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]
    labels_theta = [360*k/len(labels) for k in range(len(labels))]
    labels_theta += [labels_theta[0]] # Close loop for line
    labels += [labels[0]]

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    reference_shapes = order.copy()

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    vertices_list = [
        [], # Place Cells
        [], # Non-Place Cells
        []  # Inactive Cells
    ]

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells',
        'Non-Place Cells',
        'Inactive Cells'
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(23,112,198, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(249,91,230, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(
                                rows=1, cols=3,
                                specs=[[{'type': 'polar'}]*3],
                                subplot_titles=subplot_titles,
                                horizontal_spacing=0.05
                            )

    list_figs = [] # list of figs for each animal
    for i in range(nb_animal):
        fig_animal = make_subplots(
                                    rows=1, cols=3,
                                    specs=[[{'type': 'polar'}]*3],
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.05
                                )
        list_figs.append(copy.deepcopy(fig_animal))

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    
    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    for reference_shape in reference_shapes:
        
        pairs_index_list = shape_pairs_index[reference_shape-1]
        nb_pairs = len(pairs_index_list)

        ##############################################

        # Initialize containers for fig_tot
        place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        lists_drift_tot = [
                            place_cells_drift_tot,
                            non_place_cells_drift_tot,
                            inactive_cells_drift_tot
        ]

        # This loop iterates through animals
        for i, drift_matrix  in enumerate(representational_drift_matrices_list):
            
            # Initialize containers for fig_animal
            place_cells_drift_animal = [[], [], []]
            non_place_cells_drift_animal = [[], [], []]
            inactive_cells_drift_animal = [[], [], []]
            lists_drift_animal = [
                                    place_cells_drift_animal,
                                    non_place_cells_drift_animal,
                                    inactive_cells_drift_animal
            ]

            for j in range(drift_matrix[0].shape[1]):      

                raw_order = []

                for pair_index in pairs_index_list:

                    shape_1, shape_2 = shape_pairs[pair_index]
                    if shape_1 != reference_shape:
                        raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                    raw_order.append(shape_2)
                    
                    lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                    lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                    lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

                # Reorder the data
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
                lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
                lists_drift_animal[j][1] = [order_map[k] for k in order]
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
                lists_drift_animal[j][2] = [order_map[k] for k in order]

                # Store Values to compute Mean across animals
                lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
                lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
                lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

                place_cells = np.array(lists_drift_animal[j][0])
                non_place_cells = np.array(lists_drift_animal[j][1])
                inactive_cells = np.array(lists_drift_animal[j][2])

                # Compute stacking 
                if j == 0: # Place Cells Subplot
                    place_cells_stack = list(place_cells)
                    non_place_cells_stack = list(place_cells + non_place_cells)
                    inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                if j == 1: # Active Cells Subplot
                    non_place_cells_stack = list(non_place_cells)
                    place_cells_stack = list(place_cells + non_place_cells)
                    inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                if j == 2: # Inactive Cells Subplot
                    inactive_cells_stack = list(inactive_cells)
                    non_place_cells_stack = list(inactive_cells + non_place_cells)
                    place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

                place_cells_stack += [place_cells_stack[0]]
                non_place_cells_stack += [non_place_cells_stack[0]]
                inactive_cells_stack += [inactive_cells_stack[0]]

                if j == 0:
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=place_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Place Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][0]),
                        opacity=0.5,
                    ), row=1, col=j+1)

                if j == 1:
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=non_place_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Non-Place Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][1]),
                        opacity=0.5,
                    ), row=1, col=j+1)

                if j == 2: 
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=inactive_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Inactive Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][2]),
                        opacity=0.5,
                    ), row=1, col=j+1)

            # Layout update
            list_figs[i].update_layout(
                title=f'Functional Remapping - {animal_names[i]}',
                title_x=0.5,
                height=500,
                width=1500,
                showlegend=True,
                legend=dict(
                    font=dict(size=9),
                    bordercolor='LightGray',
                    borderwidth=1,
                    x=1
                )
            )
            list_figs[i].update_layout(
                polar=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                ),
                polar2=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                ),
                polar3=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                )
            )

        #################
        # PLOT MEAN/STD #
        #################

        # Convert to numpy for mean
        place_cells_drift_tot = np.array(place_cells_drift_tot)
        non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
        inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

        if nb_cells_ponderation:
            # Compute ponderated means
            place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
            non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
            inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)

        else:
            # Compute mean
            place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
            non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
            inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

        lists_drift_tot = [
                            place_cells_drift_tot,
                            non_place_cells_drift_tot,
                            inactive_cells_drift_tot
        ]

        for k, data_tot in enumerate(lists_drift_tot):
            # Extract group data
            place_cells = data_tot[0, :]
            non_place_cells = data_tot[1, :]
            inactive_cells = data_tot[2, :]

            # Compute stacking 
            if k == 0: # Place Cells Subplot
                place_cells_stack = list(place_cells)
                non_place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(place_cells_stack)
            if k == 1: # Active Cells Subplot
                non_place_cells_stack = list(non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(non_place_cells_stack)
            if k == 2: # Inactive Cells Subplot
                inactive_cells_stack = list(inactive_cells)
                non_place_cells_stack = list(inactive_cells + non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(inactive_cells_stack)

            place_cells_stack += [place_cells_stack[0]]
            non_place_cells_stack += [non_place_cells_stack[0]]
            inactive_cells_stack += [inactive_cells_stack[0]]

            if k == 0:
                fig_tot.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Place Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][0]),
                    opacity=0.5,
                ), row=1, col=k+1)

            if k == 1:
                fig_tot.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Non-Place Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][1]),
                    opacity=0.5,
                ), row=1, col=k+1)

            if k == 2: 
                fig_tot.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Inactive Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][2]),
                    opacity=0.5,
                ), row=1, col=k+1)

        # Layout update
        fig_tot.update_layout(
            title='Functional Remapping - Population Average',
            title_x=0.5,
            height=500,
            width=1500,
            showlegend=True,
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1,
                x=1
            )
        )
        fig_tot.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            )
        )

    fig_tot.show(config={"displayModeBar": True})

    ##########################
    # COMPUTE CENTER OF MASS #
    ##########################

    fig_center_mass = make_subplots(
        rows=1, cols=3,
        specs=[[{'type': 'polar'}]*3],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    for col, l in enumerate(vertices_list):  # 1st dim=polarplot, 2nd dim=ref shape, 3rd dim=vertices
        centers = []
        
        for l_l in l:
            theta = labels_theta[:-1]
            r = l_l[:-1]
            polar_points = [(r[k], theta[k]) for k in range(len(theta))]
            polar_points_rad = [(r, np.deg2rad(theta)) for r, theta in polar_points]
            cartesian_points = [(r * np.cos(theta), r * np.sin(theta)) for r, theta in polar_points_rad] # Convert to Cartesian coordinates
            cartesian_points = np.array(cartesian_points) 
            cx, cy = polygon_centroid(cartesian_points[:,0], cartesian_points[:,1]) # Compute centroid in Cartesian
            r_centroid = np.sqrt(cx**2 + cy**2)
            theta_centroid = np.rad2deg(np.arctan2(cy, cx)) % 360
            centers.append((theta_centroid,r_centroid))

        centers = np.array(centers)
        fig_center_mass.add_trace(go.Scatterpolar(
                    theta=centers[:,0],
                    r=centers[:,1],
                    mode='lines+markers',
                    fill='none',
                    name=subplot_titles[col],
                    marker=dict(color=color_sets[col][col],size=8)
                ),
                row=1, col=col+1
        )
        fig_center_mass.add_trace(go.Scatterpolar(
                    theta=centers[:,0],
                    r=centers[:,1],
                    text=labels[:-1],
                    textfont_size=15,
                    mode="text",
                    textposition="top center", 
                    showlegend=False
                ),
                row=1, col=col+1
                )

    fig_center_mass.update_layout(
        title='Center of Mass per Shape',
        title_x=0.5,
        height=500,
        width=1500,
        showlegend=False,
    )
    fig_center_mass.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            )
        )
    
    # Add toggle button for radial axis range
    fig_center_mass.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="down",
                x=1,
                y=1.15,
                showactive=True,
                font=dict(size=8),  
                pad=dict(r=1, t=1), 
                buttons=[
                    dict(
                        label="r[0, 1]",
                        method="relayout",
                        args=[
                            {
                                "polar.radialaxis.range": [0, 1],
                                "polar2.radialaxis.range": [0, 1],
                                "polar3.radialaxis.range": [0, 1],
                            }
                        ]
                    ),
                    dict(
                        label="r[0, 0.5]",
                        method="relayout",
                        args=[
                            {
                                "polar.radialaxis.range": [0, 0.35],
                                "polar2.radialaxis.range": [0, 0.35],
                                "polar3.radialaxis.range": [0, 0.35],
                            }
                        ]
                    )
                ]
            )
        ]
    )

    fig_center_mass.show()


    if not plot_only_average:
        for fig in list_figs:
            fig.show()

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_MEAN_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_ALLPOP_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_MEAN_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")


    return

# Functional Groups Controls
def plot_drifting_control_func_group(all_data_list, order, original_shapes, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    nb_animal = len(all_data_list)
    labels = [original_shapes[k] for k in order]
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    ###############
    # Plot Params #
    ###############

    # Set Titles
    subplot_titles=[
        'Place Cells',
        'Non-Place Cells',
        'Inactive Cells'
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(23,112,198, 0.99)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(249,91,230, 0.99)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.99)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.99)']     # Dark grey
    ]

    ########################################
    # Compute Functional Group Proportions #
    ########################################

    func_porportions_all_animals = np.full((len(all_data_list),8, 3), np.nan)
    func_nb_all_animals = np.full((len(all_data_list),8, 3), np.nan)

    for i,data in enumerate(all_data_list):
        func_porportions, func_nb = return_functional_proportions_all_recordings(data, activity_rate_threshold=0.01)
        func_porportions_all_animals[i,:,:] = func_porportions.copy()
        func_nb_all_animals[i,:,:] = func_nb.copy()

    ##################################
    # Store population averaged data #
    ##################################

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    # Ponderate based on tot # of cells for each animal
    if nb_cells_ponderation:
        pc_porportion_all = np.average(func_porportions_all_animals[:,:,0], axis=0, weights=nb_cells_tot_weights)
        non_pc_porportion_all = np.average(func_porportions_all_animals[:,:,1], axis=0, weights=nb_cells_tot_weights)
        inactive_c_proportion_all = np.average(func_porportions_all_animals[:,:,2], axis=0, weights=nb_cells_tot_weights)
    else:
        pc_porportion_all = np.average(func_porportions_all_animals[:,:,0], axis=0)
        non_pc_porportion_all = np.average(func_porportions_all_animals[:,:,1], axis=0)
        inactive_c_proportion_all = np.average(func_porportions_all_animals[:,:,2], axis=0)

    # Sort data
    pc_porportion_all_sorted = [pc_porportion_all[k] for k in order]
    non_pc_porportion_all_sorted = [non_pc_porportion_all[k] for k in order]
    inactive_c_proportion_all_sorted = [inactive_c_proportion_all[k] for k in order]

    labels_theta = [60*k for k in range(6)]

    # Add first point to close the oplygon when ploting
    pc_porportion_all_sorted += [pc_porportion_all_sorted[0]]
    non_pc_porportion_all_sorted += [non_pc_porportion_all_sorted[0]]
    inactive_c_proportion_all_sorted += [inactive_c_proportion_all_sorted[0]]
    labels_theta += [labels_theta[0]]

    # Compute center of mass
    centers = []
    for l_l in [copy.deepcopy(pc_porportion_all_sorted), copy.deepcopy(non_pc_porportion_all_sorted), copy.deepcopy(inactive_c_proportion_all_sorted)]:
        theta_bis = labels_theta[:-1]
        r = l_l[:-1]
        polar_points = [(r[k], theta_bis[k]) for k in range(len(theta_bis))]
        polar_points_rad = [(r, np.deg2rad(theta)) for r, theta in polar_points]
        cartesian_points = [(r * np.cos(theta), r * np.sin(theta)) for r, theta in polar_points_rad] # Convert to Cartesian coordinates
        cartesian_points = np.array(cartesian_points) 
        cx, cy = polygon_centroid(cartesian_points[:,0], cartesian_points[:,1]) # Compute centroid in Cartesian
        r_centroid = np.sqrt(cx**2 + cy**2)
        theta_centroid = np.rad2deg(np.arctan2(cy, cx)) % 360
        centers.append((theta_centroid,r_centroid))
    centers = np.array(centers)

    ###########################
    # PLOT POPULATION AVERAGE #
    ###########################

    # Prepare Plotly figures
    fig_tot = make_subplots(
                                rows=1, cols=3,
                                specs=[[{'type': 'polar'}]*3],
                                subplot_titles=subplot_titles,
                                horizontal_spacing=0.05
                            )
    

    # Add place cells proportions trace
    fig_tot.add_trace(go.Scatterpolar(
                        r=pc_porportion_all_sorted,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Place Cells',
                        line=dict(color=color_sets[0][0]),
                        opacity=0.4,
                    ), row=1, col=1)
    fig_tot.add_trace(go.Scatterpolar(
                        r=[centers[0,1]],
                        theta=[centers[0,0]],
                        mode='markers',
                        fill='none',
                        name=f'Center of Mass - Place Cells',
                        marker=dict(color=color_sets[0][0], size=10, symbol='circle'),
                        opacity=1,
                    ), row=1, col=1)

    # Add non-place cells proportions trace
    fig_tot.add_trace(go.Scatterpolar(
                        r=non_pc_porportion_all_sorted,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Non-Place Cells',
                        line=dict(color=color_sets[1][1]),
                        opacity=0.4,
                    ), row=1, col=2)
    fig_tot.add_trace(go.Scatterpolar(
                        r=[centers[1,1]],
                        theta=[centers[1,0]],
                        mode='markers',
                        fill='none',
                        name=f'Center of Mass - Non-Place Cells',
                        marker=dict(color=color_sets[1][1], size=10, symbol='circle'),
                        opacity=1,
                    ), row=1, col=2)

    # Add inactive cells proportions trace   
    fig_tot.add_trace(go.Scatterpolar(
                        r=inactive_c_proportion_all_sorted,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Inactive Cells',
                        line=dict(color=color_sets[2][2]),
                        opacity=0.4,
                    ), row=1, col=3)
    fig_tot.add_trace(go.Scatterpolar(
                        r=[centers[2,1]],
                        theta=[centers[2,0]],
                        mode='markers',
                        fill='none',
                        name=f'Center of Mass - Inactive Cells',
                        marker=dict(color=color_sets[2][2], size=10, symbol='circle'),
                        opacity=1,
                    ), row=1, col=3)

    # Layout update
    fig_tot.update_layout(
        title='Functional Group Proportions - Population Average',
        title_x=0.5,
        height=500,
        width=1500,
        showlegend=True,
        legend=dict(
            font=dict(size=9),
            bordercolor='LightGray',
            borderwidth=1,
            x=1
        )
    )
    fig_tot.update_layout(
        polar=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                tickfont=dict(size=15),
                direction='clockwise',
                rotation=60
            ),
            #radialaxis=dict(range=[0, 1])
        ),
        polar2=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                tickfont=dict(size=15),
                direction='clockwise',
                rotation=60
            ),
            #radialaxis=dict(range=[0, 1])
        ),
        polar3=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                tickfont=dict(size=15),
                direction='clockwise',
                rotation=60
            ),
            #radialaxis=dict(range=[0, 1])
        )
    )

    ####################
    # PLOT ALL ANIMALS #
    ####################

    list_figs = [] # list of figs for each animal
    for i in range(nb_animal):
        fig_animal = make_subplots(
                                    rows=1, cols=3,
                                    specs=[[{'type': 'polar'}]*3],
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.05
                                )
        list_figs.append(copy.deepcopy(fig_animal))
    
    # Iterate through each animal
    for i, fig_animal in enumerate(list_figs):

        # Get traces
        pc_porportion = func_porportions_all_animals[i,:,0].copy()
        pc_porportion_sorted = [pc_porportion[k] for k in order]
        #
        non_pc_porportion = func_porportions_all_animals[i,:,1].copy()
        non_pc_porportion_sorted = [non_pc_porportion[k] for k in order]
        #
        inactive_c_proportion = func_porportions_all_animals[i,:,2].copy()
        inactive_c_proportion_sorted = [inactive_c_proportion[k] for k in order]

        # Add first point to close the oplygon when ploting
        pc_porportion_sorted += [pc_porportion_sorted[0]]
        non_pc_porportion_sorted += [non_pc_porportion_sorted[0]]
        inactive_c_proportion_sorted += [inactive_c_proportion_sorted[0]]

        # Add place cells proportions trace
        fig_animal.add_trace(go.Scatterpolar(
                            r=pc_porportion_sorted,
                            theta=labels_theta,
                            mode='lines',
                            fill='toself',
                            name=f'',
                            line=dict(color=color_sets[0][0]),
                            opacity=0.5,
                        ), row=1, col=1)
        # Add non-place cells proportions trace
        fig_animal.add_trace(go.Scatterpolar(
                            r=non_pc_porportion_sorted,
                            theta=labels_theta,
                            mode='lines',
                            fill='toself',
                            name=f'',
                            line=dict(color=color_sets[1][1]),
                            opacity=0.5,
                        ), row=1, col=2)
        # Add inactive cells proportions trace
        fig_animal.add_trace(go.Scatterpolar(
                            r=inactive_c_proportion_sorted,
                            theta=labels_theta,
                            mode='lines',
                            fill='toself',
                            name=f'',
                            line=dict(color=color_sets[2][2]),
                            opacity=0.5,
                        ), row=1, col=3)
        
        # Layout update
        fig_animal.update_layout(
            title=f'Functional Group Proportions - {animal_names[i]}',
            title_x=0.5,
            height=500,
            width=1500,
            showlegend=True,
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1,
                x=1
            )
        )
        fig_animal.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            )
        )

    #############
    # PLOT SHOW #
    #############
    
    if not plot_only_average:
        for fig_animal in list_figs:
            fig_animal.show(config={"displayModeBar": True})

    fig_tot.show(config={"displayModeBar": True})

    return 

# SHUFFLE
def plot_drifting_all_plotly_all_SHUFFLE(all_data_list, representational_drift_matrices_list_SHUFFLE, order, labels, reference_shape=1, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]

    nb_shuffle = representational_drift_matrices_list_SHUFFLE[0].shape[0]

    # Store nb_cells_tot for eahc animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells in '+str(original_shapes[reference_shape-1]),
        'Non-Place Cells in '+str(original_shapes[reference_shape-1]),
        'Inactive Cells in '+str(original_shapes[reference_shape-1])
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(0, 51, 102, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(255, 105, 180, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(    # mean fig over all animals
        rows=1, cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )
    list_figs = [] # list of figs for each animal

    ##############################################

    # Initialize containers for fig_tot
    place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    # This loop iterates through animals
    for i, drift_matrix  in enumerate(representational_drift_matrices_list_SHUFFLE):

        fig_animal = make_subplots(    
                                    rows=1, cols=3,
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.05
                    )


        # Mean over Shuffles
        drift_matrix = drift_matrix.mean(axis=0)
        
        # Initialize containers for fig_animal
        place_cells_drift_animal = [[], [], []]
        non_place_cells_drift_animal = [[], [], []]
        inactive_cells_drift_animal = [[], [], []]
        lists_drift_animal = [
                                place_cells_drift_animal,
                                non_place_cells_drift_animal,
                                inactive_cells_drift_animal
        ]

        for j in range(drift_matrix[0].shape[1]):      

            raw_order = []

            for pair_index in pairs_index_list:

                shape_1, shape_2 = shape_pairs[pair_index]
                if shape_1 != reference_shape:
                    raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                raw_order.append(shape_2)
                
                lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

            # Reorder the data
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
            lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
            lists_drift_animal[j][1] = [order_map[k] for k in order]
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
            lists_drift_animal[j][2] = [order_map[k] for k in order]

            # Store Values to compute Mean across animals
            lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
            lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
            lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

            # Plot the data 
            fig_animal.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=lists_drift_animal[j][0],
                    opacity=0.9,
                    marker_color=color_sets[j][0],
                ),
                row=1, col=j+1,
            )
            fig_animal.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=lists_drift_animal[j][1],
                    opacity=0.9,
                    marker_color=color_sets[j][1],
                ),
                row=1, col=j+1,
            )
            fig_animal.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=lists_drift_animal[j][2],
                    opacity=0.9,
                    marker_color=color_sets[j][2],
                ),
                row=1, col=j+1,
            )

            # Legend spacer
            fig_animal.add_trace(
                go.Bar(
                    x=[None], y=[None],
                    name='----------',  # slightly bigger spacer
                    marker_color='rgba(0,0,0,0)',
                    showlegend=True,
                    hoverinfo='skip',
                    opacity=0
                )
            )

        fig_animal.update_layout(
            title=f'Functional Remapping - {animal_names[i]} Shuffle {nb_shuffle} - Reference: '+str(original_shapes[reference_shape-1]),
            title_x=0.5,
            title_y=0.9,
            height=500,
            width=1200,
            showlegend=True,
            barmode='stack',
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1
            )
        )

        # Save fig_animal in list
        list_figs.append(copy.deepcopy(fig_animal))

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean
    place_cells_drift_tot = np.array(place_cells_drift_tot)
    non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
    inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

    if nb_cells_ponderation:
        # Compute ponderated means
        place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)

    else:
        # Compute mean
        place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
        non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
        inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    # Plot the data 
    for k, data_tot in enumerate(lists_drift_tot):

        # Order of plot is changed for each subplots:
        # For subplot 1 (place cells) -> place cells / active cells / inactive cells 
        # For subplot 2 (active cells) -> active cells / place cells / inactive cells 
        # For subplot 3 (inactive cells) ->  inactive cells / active cells / place cells

        if k==0: # Subplot 1 | place cells
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )

        elif k==1: # Subplot 2 | active cells
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )
        
        elif k==2: # Subplot 3 | inactive cells
            fig_tot.add_trace(
                go.Bar(
                    name='Inactive Cells',
                    x=labels,
                    y=data_tot[2,:],
                    opacity=0.9,
                    marker_color=color_sets[k][2],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Non-Place Cells',
                    x=labels,
                    y=data_tot[1,:],
                    opacity=0.9,
                    marker_color=color_sets[k][1],
                ),
                row=1, col=k+1,
            )
            fig_tot.add_trace(
                go.Bar(
                    name='Place Cells',
                    x=labels,
                    y=data_tot[0,:],
                    opacity=0.9,
                    marker_color=color_sets[k][0],
                ),
                row=1, col=k+1,
            )

        # Legend spacer
        fig_tot.add_trace(go.Bar(
            x=[None], y=[None],
            name='----------',  # slightly bigger spacer
            marker_color='rgba(0,0,0,0)',
            showlegend=True,
            hoverinfo='skip',
            opacity=0
        ))

    fig_tot.update_layout(
        title=f'Functional Remapping - Population Average Shuffle {nb_shuffle} - Reference: '+str(original_shapes[reference_shape-1]),
        title_x=0.5,
        title_y=0.9,
        height=500,
        width=1200,
        showlegend=True,
        barmode='stack',
        legend=dict(
            font=dict(size=9),
            bordercolor='LightGray',
            borderwidth=1
        ),
    )

    fig_tot.show()

    if not plot_only_average:
        for fig in list_figs:
            fig.show()
    

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_ALLPOP_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")


    return    

def plot_drifting_all_plotly_all_POLAR_SHUFFLE(all_data_list, representational_drift_matrices_list_SHUFFLE, order, labels, reference_shape=1, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]
    labels_theta = [360*k/len(labels) for k in range(len(labels))]
    labels_theta += [labels_theta[0]] # Close loop for line
    labels += [labels[0]]

    nb_shuffle = representational_drift_matrices_list_SHUFFLE[0].shape[0]

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells in '+str(original_shapes[reference_shape-1]),
        'Non-Place Cells in '+str(original_shapes[reference_shape-1]),
        'Inactive Cells in '+str(original_shapes[reference_shape-1])
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(0, 51, 102, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(255, 105, 180, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(    # mean fig over all animals
        rows=1, cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )
    list_figs = [] # list of figs for each animal

    ##############################################

    # Initialize containers for fig_tot
    place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    pairs_index_list = shape_pairs_index[reference_shape-1]
    nb_pairs = len(pairs_index_list)

    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    # This loop iterates through animals
    for i, drift_matrix  in enumerate(representational_drift_matrices_list_SHUFFLE):

        fig_animal = make_subplots(
                                    rows=1, cols=3,
                                    specs=[[{'type': 'polar'}]*3],
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.2
                                )
        
        # Mean over Shuffles
        drift_matrix = drift_matrix.mean(axis=0)
        
        # Initialize containers for fig_animal
        place_cells_drift_animal = [[], [], []]
        non_place_cells_drift_animal = [[], [], []]
        inactive_cells_drift_animal = [[], [], []]
        lists_drift_animal = [
                                place_cells_drift_animal,
                                non_place_cells_drift_animal,
                                inactive_cells_drift_animal
        ]

        for j in range(drift_matrix[0].shape[1]):      

            raw_order = []

            for pair_index in pairs_index_list:

                shape_1, shape_2 = shape_pairs[pair_index]
                if shape_1 != reference_shape:
                    raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                raw_order.append(shape_2)
                
                lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

            # Reorder the data
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
            lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
            lists_drift_animal[j][1] = [order_map[k] for k in order]
            order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
            lists_drift_animal[j][2] = [order_map[k] for k in order]

            # Store Values to compute Mean across animals
            lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
            lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
            lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

            place_cells = np.array(lists_drift_animal[j][0])
            non_place_cells = np.array(lists_drift_animal[j][1])
            inactive_cells = np.array(lists_drift_animal[j][2])

            # Compute stacking 
            if j == 0: # Place Cells Subplot
                place_cells_stack = list(place_cells)
                non_place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
            if j == 1: # Active Cells Subplot
                non_place_cells_stack = list(non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
            if j == 2: # Inactive Cells Subplot
                inactive_cells_stack = list(inactive_cells)
                non_place_cells_stack = list(inactive_cells + non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

            place_cells_stack += [place_cells_stack[0]]
            non_place_cells_stack += [non_place_cells_stack[0]]
            inactive_cells_stack += [inactive_cells_stack[0]]

            if j == 0:
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

            if j == 1:
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

            if j == 2: 
                fig_animal.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name='Inactive Cells',
                    line=dict(color=color_sets[j][2]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Non-Place Cells',
                    line=dict(color=color_sets[j][1]),
                    opacity=0.9,
                ), row=1, col=j+1)
                fig_animal.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='tonext',
                    name='Place Cells',
                    line=dict(color=color_sets[j][0]),
                    opacity=0.9,
                ), row=1, col=j+1)
                # Spacer (invisible)
                fig_animal.add_trace(go.Scatterpolar(
                    r=[None],
                    theta=[None],
                    name='----------',
                    showlegend=True,
                    line_color='rgba(0,0,0,0)',
                    hoverinfo='skip',
                    opacity=0
                ), row=1, col=j+1)

        # Layout update
        fig_animal.update_layout(
            title=f'Functional Remapping - {animal_names[i]} Shuffle {nb_shuffle} - Reference: ' + str(original_shapes[reference_shape - 1]),
            title_x=0.5,
            height=500,
            width=1500,
            showlegend=True,
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1,
                x=1
            )
        )
        fig_animal.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    direction='clockwise',
                    rotation=60
                )
            )
        )

        list_figs.append(copy.deepcopy(fig_animal))

    #################
    # PLOT MEAN/STD #
    #################

    # Convert to numpy for mean
    place_cells_drift_tot = np.array(place_cells_drift_tot)
    non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
    inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

    if nb_cells_ponderation:
        # Compute ponderated means
        place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
    else:
        # Compute mean
        place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
        non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
        inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

    lists_drift_tot = [
                        place_cells_drift_tot,
                        non_place_cells_drift_tot,
                        inactive_cells_drift_tot
    ]

    # Polar subplot layout
    fig_tot = make_subplots(
        rows=1, cols=3,
        specs=[[{'type': 'polar'}]*3],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    for k, data_tot in enumerate(lists_drift_tot):
        # Extract group data
        place_cells = data_tot[0, :]
        non_place_cells = data_tot[1, :]
        inactive_cells = data_tot[2, :]

        # Compute stacking 
        if k == 0: # Place Cells Subplot
            place_cells_stack = list(place_cells)
            non_place_cells_stack = list(place_cells + non_place_cells)
            inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
        if k == 1: # Active Cells Subplot
            non_place_cells_stack = list(non_place_cells)
            place_cells_stack = list(place_cells + non_place_cells)
            inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
        if k == 2: # Inactive Cells Subplot
            inactive_cells_stack = list(inactive_cells)
            non_place_cells_stack = list(inactive_cells + non_place_cells)
            place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

        place_cells_stack += [place_cells_stack[0]]
        non_place_cells_stack += [non_place_cells_stack[0]]
        inactive_cells_stack += [inactive_cells_stack[0]]

        if k == 0:
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)

        if k == 1:
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)

        if k == 2: 
            fig_tot.add_trace(go.Scatterpolar(
                r=inactive_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='toself',
                name='Inactive Cells',
                line=dict(color=color_sets[k][2]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=non_place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Non-Place Cells',
                line=dict(color=color_sets[k][1]),
                opacity=0.9,
            ), row=1, col=k+1)
            fig_tot.add_trace(go.Scatterpolar(
                r=place_cells_stack,
                theta=labels_theta,
                mode='lines',
                fill='tonext',
                name='Place Cells',
                line=dict(color=color_sets[k][0]),
                opacity=0.9,
            ), row=1, col=k+1)
            # Spacer (invisible)
            fig_tot.add_trace(go.Scatterpolar(
                r=[None],
                theta=[None],
                name='----------',
                showlegend=True,
                line_color='rgba(0,0,0,0)',
                hoverinfo='skip',
                opacity=0
            ), row=1, col=k+1)


        

    # Layout update
    fig_tot.update_layout(
        title=f'Functional Remapping - Population Average Shuffle {nb_shuffle} - Reference: ' + str(original_shapes[reference_shape - 1]),
        title_x=0.5,
        height=500,
        width=1500,
        showlegend=True,
        legend=dict(
            font=dict(size=9),
            bordercolor='LightGray',
            borderwidth=1,
            x=1
        )
    )
    fig_tot.update_layout(
        polar=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        ),
        polar2=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        ),
        polar3=dict(
            angularaxis=dict(
                tickvals=labels_theta,
                ticktext=labels,
                direction='clockwise',
                rotation=60
            )
        )
    )

    fig_tot.show()

    if not plot_only_average:
        for fig in list_figs:
            fig.show()

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_polar_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_polar_ALLPOP_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_polar_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")


    return    

def plot_drifting_all_plotly_PC_POLAR_SHUFFLE(all_data_list, representational_drift_matrices_list_SHUFFLE, order, labels, plot_only_average=True, nb_cells_ponderation=True, **kwargs):

    original_shapes = all_data_list[0]['params']['original_shapes']
    nb_recordings = len(original_shapes)
    nb_animal = len(all_data_list)
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]
    order = [k+1 for k in order]
    labels_theta = [360*k/len(labels) for k in range(len(labels))]
    labels_theta += [labels_theta[0]] # Close loop for line
    labels += [labels[0]]
    nb_shuffle = representational_drift_matrices_list_SHUFFLE[0].shape[0]

    save_dir = kwargs.get("save_dir", 'default')
    animal_names = kwargs.get('animal_names', [f"Animal {i+1}" for i in range(nb_animal)])

    # Store nb_cells_tot for eahc animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    reference_shapes = order.copy()

    vertices_list = [
        [], # Place Cells
        [], # Non-Place Cells
        []  # Inactive Cells
    ]

    ######################
    # PLOT INITIALISATON #
    ######################

    # Set Titles
    subplot_titles=[
        'Place Cells',
        'Non-Place Cells',
        'Inactive Cells'
    ]

    # Set Y-lim
    y_ranges = [
        [0, 1],  
        [0, 1], 
        [0, 1],
    ]

    # Set colors
    color_sets = [
        # Set 1: Blue tones
        ['rgba(23,112,198, 0.8)',     # Dark blue
        'rgba(51, 153, 255, 0.8)',  # Light blue (transparent)
        'rgba(150, 150, 150, 0.8)'], # Light grey (very transparent)

        # Set 2: Pink tones
        ['rgba(249,91,230, 0.8)',  # Light pink (transparent)
        'rgba(204, 0, 102, 0.8)',    # Dark pink
        'rgba(150, 150, 150, 0.8)'], # Light grey (same grey)

        # Set 3: Muted blends
        ['rgba(70, 130, 180, 0.8)',  # Grey-blue
        'rgba(220, 110, 150, 0.8)',  # Grey-pink
        'rgba(80, 80, 80, 0.8)']     # Dark grey
    ]

    # Prepare Plotly figures
    fig_tot = make_subplots(
                                rows=1, cols=3,
                                specs=[[{'type': 'polar'}]*3],
                                subplot_titles=subplot_titles,
                                horizontal_spacing=0.05
                            )

    list_figs = [] # list of figs for each animal
    for i in range(nb_animal):
        fig_animal = make_subplots(
                                    rows=1, cols=3,
                                    specs=[[{'type': 'polar'}]*3],
                                    subplot_titles=subplot_titles,
                                    horizontal_spacing=0.05
                                )
        list_figs.append(copy.deepcopy(fig_animal))

    ##############################################

    # Get Pairs Info
    shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=nb_recordings, redundancy=True)
    
    #print("pairs_index_list: ",pairs_index_list)
    #print("shape_pairs: ",shape_pairs)
    #print("shape_pairs_index: ",shape_pairs_index)

    ##############################################

    for reference_shape in reference_shapes:
        
        pairs_index_list = shape_pairs_index[reference_shape-1]
        nb_pairs = len(pairs_index_list)

        ##############################################

        # Initialize containers for fig_tot
        place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        non_place_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        inactive_cells_drift_tot = [[[] for k in range(nb_animal)], [[] for k in range(nb_animal)], [[] for k in range(nb_animal)]]
        lists_drift_tot = [
                            place_cells_drift_tot,
                            non_place_cells_drift_tot,
                            inactive_cells_drift_tot
        ]

        # This loop iterates through animals
        for i, drift_matrix  in enumerate(representational_drift_matrices_list_SHUFFLE):

            drift_matrix = drift_matrix.mean(axis=0)
            
            # Initialize containers for fig_animal
            place_cells_drift_animal = [[], [], []]
            non_place_cells_drift_animal = [[], [], []]
            inactive_cells_drift_animal = [[], [], []]
            lists_drift_animal = [
                                    place_cells_drift_animal,
                                    non_place_cells_drift_animal,
                                    inactive_cells_drift_animal
            ]

            for j in range(drift_matrix[0].shape[1]):      

                raw_order = []

                for pair_index in pairs_index_list:

                    shape_1, shape_2 = shape_pairs[pair_index]
                    if shape_1 != reference_shape:
                        raise ValueError(f"Shape 1: {shape_1} != Shape Ref: {reference_shape} | pair: {shape_pairs[pair_index]}")
                    raw_order.append(shape_2)
                    
                    lists_drift_animal[j][0].append(drift_matrix[pair_index, j, 0])
                    lists_drift_animal[j][1].append(drift_matrix[pair_index, j, 1])
                    lists_drift_animal[j][2].append(drift_matrix[pair_index, j, 2])

                # Reorder the data
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][0])} # Create a mapping from raw_order to value
                lists_drift_animal[j][0] = [order_map[k] for k in order] # Reorder the values to match order
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][1])} 
                lists_drift_animal[j][1] = [order_map[k] for k in order]
                order_map = {k: v for k, v in zip(raw_order, lists_drift_animal[j][2])} 
                lists_drift_animal[j][2] = [order_map[k] for k in order]

                # Store Values to compute Mean across animals
                lists_drift_tot[j][0][i] = lists_drift_animal[j][0].copy()
                lists_drift_tot[j][1][i] = lists_drift_animal[j][1].copy()
                lists_drift_tot[j][2][i] = lists_drift_animal[j][2].copy()

                place_cells = np.array(lists_drift_animal[j][0])
                non_place_cells = np.array(lists_drift_animal[j][1])
                inactive_cells = np.array(lists_drift_animal[j][2])

                # Compute stacking 
                if j == 0: # Place Cells Subplot
                    place_cells_stack = list(place_cells)
                    non_place_cells_stack = list(place_cells + non_place_cells)
                    inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                if j == 1: # Active Cells Subplot
                    non_place_cells_stack = list(non_place_cells)
                    place_cells_stack = list(place_cells + non_place_cells)
                    inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                if j == 2: # Inactive Cells Subplot
                    inactive_cells_stack = list(inactive_cells)
                    non_place_cells_stack = list(inactive_cells + non_place_cells)
                    place_cells_stack = list(place_cells + non_place_cells + inactive_cells)

                place_cells_stack += [place_cells_stack[0]]
                non_place_cells_stack += [non_place_cells_stack[0]]
                inactive_cells_stack += [inactive_cells_stack[0]]

                if j == 0:
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=place_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Place Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][0]),
                        opacity=0.5,
                    ), row=1, col=j+1)

                if j == 1:
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=non_place_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Non-Place Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][1]),
                        opacity=0.5,
                    ), row=1, col=j+1)

                if j == 2: 
                    list_figs[i].add_trace(go.Scatterpolar(
                        r=inactive_cells_stack,
                        theta=labels_theta,
                        mode='lines',
                        fill='toself',
                        name=f'Inactive Cells - {original_shapes[reference_shape - 1]}',
                        line=dict(color=color_sets[j][2]),
                        opacity=0.5,
                    ), row=1, col=j+1)

            # Layout update
            list_figs[i].update_layout(
                title=f'Functional Remapping - {animal_names[i]} Shuffle {nb_shuffle}',
                title_x=0.5,
                height=500,
                width=1500,
                showlegend=True,
                legend=dict(
                    font=dict(size=9),
                    bordercolor='LightGray',
                    borderwidth=1,
                    x=1
                )
            )
            list_figs[i].update_layout(
                polar=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                ),
                polar2=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                ),
                polar3=dict(
                    angularaxis=dict(
                        tickvals=labels_theta,
                        ticktext=labels,
                        direction='clockwise',
                        rotation=60
                    )
                )
            )

        #################
        # PLOT MEAN/STD #
        #################

        # Convert to numpy for mean
        place_cells_drift_tot = np.array(place_cells_drift_tot)
        non_place_cells_drift_tot = np.array(non_place_cells_drift_tot)
        inactive_cells_drift_tot = np.array(inactive_cells_drift_tot)

        if nb_cells_ponderation:
            # Compute ponderated means
            place_cells_drift_tot = np.average(place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
            non_place_cells_drift_tot = np.average(non_place_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
            inactive_cells_drift_tot = np.average(inactive_cells_drift_tot, axis=1, weights=nb_cells_tot_weights)
        else:
            # Compute mean
            place_cells_drift_tot = place_cells_drift_tot.mean(axis=1)
            non_place_cells_drift_tot = non_place_cells_drift_tot.mean(axis=1)
            inactive_cells_drift_tot = inactive_cells_drift_tot.mean(axis=1)

        lists_drift_tot = [
                            place_cells_drift_tot,
                            non_place_cells_drift_tot,
                            inactive_cells_drift_tot
        ]

        for k, data_tot in enumerate(lists_drift_tot):
            # Extract group data
            place_cells = data_tot[0, :]
            non_place_cells = data_tot[1, :]
            inactive_cells = data_tot[2, :]

            # Compute stacking 
            if k == 0: # Place Cells Subplot
                place_cells_stack = list(place_cells)
                non_place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(place_cells_stack)
            if k == 1: # Active Cells Subplot
                non_place_cells_stack = list(non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells)
                inactive_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(non_place_cells_stack)
            if k == 2: # Inactive Cells Subplot
                inactive_cells_stack = list(inactive_cells)
                non_place_cells_stack = list(inactive_cells + non_place_cells)
                place_cells_stack = list(place_cells + non_place_cells + inactive_cells)
                vertices_list[k].append(inactive_cells_stack)

            place_cells_stack += [place_cells_stack[0]]
            non_place_cells_stack += [non_place_cells_stack[0]]
            inactive_cells_stack += [inactive_cells_stack[0]]

            if k == 0:
                fig_tot.add_trace(go.Scatterpolar(
                    r=place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Place Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][0]),
                    opacity=0.5,
                ), row=1, col=k+1)

            if k == 1:
                fig_tot.add_trace(go.Scatterpolar(
                    r=non_place_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Non-Place Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][1]),
                    opacity=0.5,
                ), row=1, col=k+1)

            if k == 2: 
                fig_tot.add_trace(go.Scatterpolar(
                    r=inactive_cells_stack,
                    theta=labels_theta,
                    mode='lines',
                    fill='toself',
                    name=f'Inactive Cells - {original_shapes[reference_shape - 1]}',
                    line=dict(color=color_sets[k][2]),
                    opacity=0.5,
                ), row=1, col=k+1)

        # Layout update
        fig_tot.update_layout(
            title=f'Functional Remapping - Population Average Shuffle {nb_shuffle}',
            title_x=0.5,
            height=500,
            width=1500,
            showlegend=True,
            legend=dict(
                font=dict(size=9),
                bordercolor='LightGray',
                borderwidth=1,
                x=1
            )
        )
        fig_tot.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                )
            )
        )

    fig_tot.show(config={"displayModeBar": True})

    ##########################
    # COMPUTE CENTER OF MASS #
    ##########################
    
    fig_center_mass = make_subplots(
        rows=1, cols=3,
        specs=[[{'type': 'polar'}]*3],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05
    )

    for col, l in enumerate(vertices_list):  # 1st dim=polarplot, 2nd dim=ref shape, 3rd dim=vertices
        centers = []
        
        for l_l in l:
            theta = labels_theta[:-1]
            r = l_l[:-1]
            polar_points = [(r[k], theta[k]) for k in range(len(theta))]
            polar_points_rad = [(r, np.deg2rad(theta)) for r, theta in polar_points]
            cartesian_points = [(r * np.cos(theta), r * np.sin(theta)) for r, theta in polar_points_rad] # Convert to Cartesian coordinates
            cartesian_points = np.array(cartesian_points) 
            cx, cy = polygon_centroid(cartesian_points[:,0], cartesian_points[:,1]) # Compute centroid in Cartesian
            r_centroid = np.sqrt(cx**2 + cy**2)
            theta_centroid = np.rad2deg(np.arctan2(cy, cx)) % 360
            centers.append((theta_centroid,r_centroid))

        centers = np.array(centers)
        fig_center_mass.add_trace(go.Scatterpolar(
                    theta=centers[:,0],
                    r=centers[:,1],
                    mode='lines+markers',
                    fill='none',
                    name=subplot_titles[col],
                    marker=dict(color=color_sets[col][col],size=8)
                ),
                row=1, col=col+1
        )
        fig_center_mass.add_trace(go.Scatterpolar(
                    theta=centers[:,0],
                    r=centers[:,1],
                    text=labels[:-1],
                    mode="text",
                    textfont_size=15,
                    textposition="top center", 
                    showlegend=False
                ),
                row=1, col=col+1
                )

    fig_center_mass.update_layout(
        title=f'Center of Mass per Shape Shuffle {nb_shuffle}',
        title_x=0.5,
        height=500,
        width=1500,
        showlegend=False,
    )
    fig_center_mass.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            ),
            polar2=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            ),
            polar3=dict(
                angularaxis=dict(
                    tickvals=labels_theta,
                    ticktext=labels,
                    tickfont=dict(size=15),
                    direction='clockwise',
                    rotation=60
                ),
                radialaxis=dict(range=[0, 1])
            )
        )
    
    # Add toggle button for radial axis range
    fig_center_mass.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="down",
                x=1,
                y=1.15,
                showactive=True,
                font=dict(size=8),  
                pad=dict(r=1, t=1), 
                buttons=[
                    dict(
                        label="r[0, 1]",
                        method="relayout",
                        args=[
                            {
                                "polar.radialaxis.range": [0, 1],
                                "polar2.radialaxis.range": [0, 1],
                                "polar3.radialaxis.range": [0, 1],
                            }
                        ]
                    ),
                    dict(
                        label="r[0, 0.5]",
                        method="relayout",
                        args=[
                            {
                                "polar.radialaxis.range": [0, 0.35],
                                "polar2.radialaxis.range": [0, 0.35],
                                "polar3.radialaxis.range": [0, 0.35],
                            }
                        ]
                    )
                ]
            )
        ]
    )

    fig_center_mass.show()

    if not plot_only_average:
        for fig in list_figs:
            fig.show()

    if save_dir != None and save_dir != False:

        if save_dir.casefold() == 'default':
            # Retrieve root_dir from meta-data
            root_dir = get_root_dir(all_data_list)
            save_dir = create_figs_dir(root_dir)

        # Save figs separatly as svg
        fig_tot_path = os.path.join(save_dir,'functions_polar_PC_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.pdf')
        pio.write_image(fig_tot, fig_tot_path, height=fig_tot.layout.height, width=fig_tot.layout.width)

        # Convert figure to HTML
        fig_tot_html = to_html(fig_tot, full_html=False)
        list_figs = [to_html(fig, full_html=False) for fig in list_figs]

        # Combine them with spacing between
        combined_html = "<br><hr><br>".join(list_figs)
        html_path = os.path.join(save_dir, 'functions_polar_PC_ALLPOP_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(combined_html)
        print(f"Figure saved to {html_path}")
        html_path = os.path.join(save_dir, 'functions_polar_PC_MEAN_Shuffle_'+str(nb_shuffle)+'_'+original_shapes[reference_shape-1]+'.html')
        with open(html_path, "w") as f:
            f.write(fig_tot_html)
        print(f"Figure saved to {html_path}")

    return

###########################
# POPULATION VECTORS INFO #
###########################


def plot_PV_correl_all(all_info_session_list, all_pv_session_list, shape_ref_list, labels_list, order_list, original_shapes, **kwargs):

    # Reshape pv correl info
    nb_animals = len(all_pv_session_list)
    nb_shape_ref_pv = all_pv_session_list[0]['params']['nb_ref']
    all_cross_correl_list = [[] for k in range(nb_shape_ref_pv)]
    for i in range(nb_shape_ref_pv):
        for j in range(nb_animals):
            all_cross_correl_list[i].append(all_pv_session_list[j]['pv_all_cross_correls'][i])

    save_dir = kwargs.get("save_dir", None)
    animal_names = kwargs.get("animal_names", [str(i)+'/'+str(len(all_cross_correl_list[0])) for i in range(len(all_cross_correl_list[0]))])

    if len(all_cross_correl_list) != len(shape_ref_list):
        raise ValueError("Nb of cross correl list =/= nb of reference shape !!!")
    if len(all_cross_correl_list[0]) != len(all_cross_correl_list[1]) or len(all_cross_correl_list) != len(labels_list) or len(all_cross_correl_list) != len(labels_list):
        raise ValueError("Nb of recordings must be constant !!!")

    #####################
    ## PV CROSS-CORREL ##
    #####################

    for i, all_cross_correl in enumerate(all_cross_correl_list):

        num_animals = len(animal_names)
        num_cols = len(all_cross_correl[0]) # = nb of recordings/shapes

        fig1 = make_subplots(
            rows=num_animals,
            cols=num_cols,
            subplot_titles=[
                f"{animal_names[j]} | {original_shapes[shape_ref_list[i]-1]}-{label}"
                for j in range(num_animals)
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        all_cross_correl_temp = []
        for j, animal_name in enumerate(animal_names):
            cross_correl_map_list = all_cross_correl[j]
            cross_correl_map_list_sorted = [np.nan_to_num(cross_correl_map_list[k], nan=0) for k in order_list[i]]
            all_cross_correl_temp.append(cross_correl_map_list_sorted)

            for k in range(num_cols):
                fig1.add_trace(
                    go.Heatmap(
                        z=cross_correl_map_list_sorted[k],
                        zmin=0, zmax=1,
                        colorscale='Viridis',
                        showscale=(j == 0 and k == num_cols - 1),
                        colorbar=dict(title="Value", len=0.75, x=1.02) if (j == 0 and k == num_cols - 1) else None
                    ),
                    row=j + 1,
                    col=k + 1
                )

        all_cross_correl_temp = np.array(all_cross_correl_temp)
        fig1.update_layout(
            height=300 * num_animals,
            width=300 * num_cols,
            title_text=f"PV Cross-Correlation | Ref: {original_shapes[shape_ref_list[i]-1]}",
            title_x=0.5,
            showlegend=False,
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0-1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(all_cross_correl_temp[:,1:,:,:])]}]),
                    ],
                    showactive=False,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        fig1.show()

    #################################################################################

    ######################
    ## REGULAR PV STATS ##
    ######################

    # Load all PV Correl Maps
    all_correl_map_list = []
    for i, shape_ref in enumerate(shape_ref_list):

        correl_map_animals = []
        for j, animal_name in enumerate(animal_names):

            pv_map = compute_population_vector(all_info_session_list[j])

            correl_maps = []
            for k in range(8):
                correl_map, *_ = compute_correl_pv(shape_ref, k+1, pv_map)
                correl_maps.append(correl_map)
            
            correl_map_animals.append(correl_maps)
            
        all_correl_map_list.append(correl_map_animals)

    ######################
    ## REGULAR PV STATS ##
    ######################

    # PV Correlation Map

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = len(all_correl_map_list[0][0]) # = nb of recordings/shapes

        fig2 = make_subplots(
            rows=num_animals,
            cols=num_cols,
            subplot_titles=[
                f"{animal_names[j]} | {original_shapes[shape_ref_list[i]-1]}-{label}"
                for j in range(num_animals)
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        all_correl_map_array_temp = []
        for j, animal_name in enumerate(animal_names):
            correl_maps = all_correl_map_list[i][j]
            correl_maps_sorted = [np.nan_to_num(correl_maps[k], nan=0) for k in order_list[i]]
            all_correl_map_array_temp.append(correl_maps_sorted)

            for k, correl_map in enumerate(correl_maps_sorted):
                fig2.add_trace(
                    go.Heatmap(
                        z=correl_map,
                        zmin=0, zmax=1,
                        colorscale='Viridis',
                        showscale=(j == 0 and k == num_cols - 1),
                        colorbar=dict(title="Value", len=0.75, x=1.02) if (j == 0 and k == num_cols - 1) else None
                    ),
                    row=j + 1,
                    col=k + 1
                )

        all_correl_map_array_temp = np.array(all_correl_map_array_temp)
        fig2.update_layout(
            title=f"PV Correlation Map | Ref: {original_shapes[shape_ref-1]}",
            title_x=0.5,
            title_y=0.999,
            showlegend=False,
            width=300 * num_cols,
            height=300 * num_animals,
            coloraxis=dict(colorscale="Viridis", colorbar=dict(title="Value", len=0.75, x=1.02)),
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0-1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(all_correl_map_array_temp[:,1:,:,:])]}]),
                    ],
                    showactive=True,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        fig2.show()

    # PV Correlation Hist

    bin_start = 0
    bin_end = 1
    bin_size = (bin_end - bin_start) / 30

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = len(all_correl_map_list[0][0]) # = nb of recordings/shapes

        fig3 = make_subplots(
            rows=num_animals,
            cols=num_cols,
            subplot_titles=[
                f"{animal_names[j]} | {original_shapes[shape_ref_list[i]-1]}-{label}"
                for j in range(num_animals)
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.03
        )

        for j, animal_name in enumerate(animal_names):

            correl_maps = all_correl_map_list[i][j]
            correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

            for k, correl_map in enumerate(correl_maps_sorted):
                fig3.add_trace(
                    go.Histogram(
                        x=correl_map.flatten(),
                        xbins=dict(
                            start=bin_start,
                            end=bin_end,
                            size=bin_size
                        ),
                        marker_color='steelblue',
                        showlegend=False
                    ),
                    row=j + 1,
                    col=k + 1
                )
                    
                fig3.update_xaxes(range=[0, 1], row=j + 1, col=k + 1)
                fig3.update_yaxes(range=[0, 70], row=j + 1, col=k + 1)

        fig3.update_layout(
            title=f"PV Correlation Histograms | Ref: {original_shapes[shape_ref-1]}",
            title_x=0.5,
            title_y=0.999,
            width=300 * num_cols,
            height=300 * num_animals,
            margin=dict(t=40, b=30)
        )

        fig3.show()


    # PV Correlation Boxes

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = len(all_correl_map_list[0][0]) # = nb of recordings/shapes

        fig4 = make_subplots(
            rows=num_animals,
            cols=1,
            subplot_titles=[
                f"{animal_names[j]}"
                for j in range(num_animals)
            ],
            vertical_spacing=0.04,
            horizontal_spacing=0.02
        )

        for j, animal_name in enumerate(animal_names):

            correl_maps = all_correl_map_list[i][j]
            correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

            for k, correl_map in enumerate(correl_maps_sorted):

                fig4.add_trace(
                    go.Box(
                        y=correl_map.flatten(),
                        x=[labels_list[i][k]] * len(correl_map.flatten()),
                        boxpoints=False,
                        marker=dict(
                            color=f"rgba(50, 50, 150, 0.4)",
                            size=4,
                            line=dict(width=0)
                        ),
                        fillcolor=f"rgba(100, 200, 250, 0.5)",
                        line=dict(color="darkblue", width=1.2),
                        whiskerwidth=0.6,
                        legendgroup='Boxes '+animal_name,
                        showlegend=False,
                    ),
                    row=j + 1,
                    col=1
                )

                fig4.add_trace(
                    go.Box(
                        y=correl_map.flatten(),
                        x=[labels_list[i][k]] * len(correl_map.flatten()),
                        name=f'{animal_name} Points',
                        boxpoints="all",
                        pointpos=-1.5,
                        jitter=0.3,
                        marker=dict(
                            color=f"rgba(50, 50, 150, 0.4)",
                            size=4,
                            line=dict(width=0)
                        ),
                        fillcolor=f"rgba(255, 255, 255, 0)",
                        line_color=f"rgba(255, 255, 255, 0)", 
                        legendgroup='Points '+animal_name,
                        showlegend=(k==0),
                    ),
                    row=j + 1,
                    col=1,
                )

            fig4.update_xaxes(type="category", row=j + 1, col=1)

            fig4.update_layout(
                legend=dict(
                    font=dict(
                        size=20,
                        color="black"
                    ),
                )
            )

        fig4.update_layout(
            title=dict(
                text=f"PV Correlation Boxes | Ref: {original_shapes[shape_ref-1]}",
                x=0.45,  
                y=0.999,
                font=dict(size=24)
            ),
            yaxis=dict(range=[-0.1, 1.1], title=""),
            xaxis=dict(title=""),
            width=200 * 8,
            height=600 * num_animals,
            margin=dict(t=40, b=60)
        )

        fig4.update_layout(
            xaxis=dict(
                tickfont=dict(
                    size=20,   
                )
            ),
            yaxis=dict(
                tickfont=dict(
                    size=15,
                )
            )
        )

        fig4.show()

    return 


def plot_PV_correl_population(all_info_session_list, all_pv_session_list, shape_ref_list, labels_list, order_list, original_shapes, **kwargs):

    # Reshape pv correl info
    nb_animals = len(all_pv_session_list)
    nb_shape_ref_pv = all_pv_session_list[0]['params']['nb_ref']
    print("nb_shape_ref_pv: ", nb_shape_ref_pv)
    all_cross_correl_list = [[] for k in range(nb_shape_ref_pv)]
    for i in range(nb_shape_ref_pv):
        for j in range(nb_animals):
            all_cross_correl_list[i].append(all_pv_session_list[j]['pv_all_cross_correls'][i])

    save_dir = kwargs.get("save_dir", None)
    animal_names = kwargs.get("animal_names", [str(i)+'/'+str(len(all_cross_correl_list[0])) for i in range(len(all_cross_correl_list[0]))])
    list_figs_for_html = []
    list_figs_output = [[] for k in range(6)]

    selected_animals = kwargs.get('selected_animals', None)
    fig_selected = [[], []]

    if len(all_cross_correl_list) != len(shape_ref_list):
        raise ValueError("Nb of cross correl list =/= nb of reference shape !!!")
    if len(all_cross_correl_list[0]) != len(all_cross_correl_list[1]) or len(all_cross_correl_list) != len(labels_list) or len(all_cross_correl_list) != len(labels_list):
        raise ValueError("Nb of recordings must be constant !!!")

    #####################
    ## PV CROSS-CORREL ##
    #####################

    for i, all_cross_correl in enumerate(all_cross_correl_list):

        num_animals = len(animal_names)
        num_cols = len(all_cross_correl[0]) # = nb of recordings/shapes
        nb_shapes = len(original_shapes)

        fig1 = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=[
                f"{original_shapes[shape_ref_list[i]-1]}-{label}"
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        # MEAN DATA
        all_cross_correl = np.array(all_cross_correl) # (nb_animals, nb_shapes, 33, 33)
        mean_cross_correl_map = np.nanmean(all_cross_correl, axis=0) # average over all mice
        mean_cross_correl_map_sorted = [np.nan_to_num(mean_cross_correl_map[k,:,:], nan=0) for k in order_list[i]] #sort according to order

        # SELECTED ANIMALS
        #mean_cross_correl_map_selected = [all_cross_correl[u] for u in selected_animals]
        #fig_test = = make_subplots(
        #    rows=1,
        #    cols=len(selected_animals),
        #    subplot_titles=[
        #        f"{original_shapes[shape_ref_list[i]-1]}-{label}"
        #        for label in labels_list[i]
        #    ],
        #    vertical_spacing=0.05,
        #    horizontal_spacing=0.02
        #)
        #for u, matrix in enumerate(mean_cross_correl_map_selected):
        #    matrix = [np.nan_to_num(matrix[k,:,:], nan=0) for k in order_list[u]] 
        #    fig_selected[0].append()
        

        for k in range(num_cols):

            fig1.add_trace(
                go.Heatmap(
                    z=mean_cross_correl_map_sorted[k],
                    zmin=0, zmax=1,
                    colorscale='Viridis',
                    showscale=(k == 0 or k == num_cols - 1),
                    colorbar = dict(title="Value", len=0.75, x=1.02)
                ),
                row=1,
                col=k + 1
            )

        fig1.update_layout(
            height=300,
            width=300 * num_cols,
            title_text=f"Mean PV Cross-Correlation | Ref: {original_shapes[shape_ref_list[i]-1]}",
            title_x=0.5,
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0-1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(mean_cross_correl_map_sorted[1:])]}]),
                    ],
                    showactive=False,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        #fig1.show()

        list_figs_for_html.append(fig1)
        list_figs_output[0].append(fig1)
        
    #################################################################################

    ######################
    ## REGULAR PV STATS ##
    ######################

    # Load all PV Correl Maps
    all_correl_map_list = []
    for i, shape_ref in enumerate(shape_ref_list):

        nb_tot_cells = 0
        all_pv_maps = []

        # Compute PV for all animals + Count tot nb of cells
        for j, animal_name in enumerate(animal_names):

            pv_map = compute_population_vector(all_info_session_list[j])
            all_pv_maps.append(pv_map)
            nb_tot_cells += pv_map.shape[3]

        # Concatenate into 1 PV Map
        pv_map_all_population = np.zeros((nb_shapes, pv_map.shape[1], pv_map.shape[2], nb_tot_cells))
        prev_lim = 0
        for j, animal_name in enumerate(animal_names):

            pv_map_all_population[:,:,:,prev_lim:prev_lim+all_pv_maps[j].shape[3]] = all_pv_maps[j].copy()
            prev_lim = all_pv_maps[j].shape[3]

        # Compute spatial correls
        correl_maps = []
        for k in range(nb_shapes):
            correl_map, *_ = compute_correl_pv(shape_ref, k+1, pv_map_all_population)
            correl_maps.append(correl_map)

        all_correl_map_list.append(correl_maps)

    ######################
    ## REGULAR PV STATS ##
    ######################

    # PV Correlation Map

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = nb_shapes

        fig2 = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=[
                f"{original_shapes[shape_ref_list[i]-1]}-{label}"
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        correl_maps = all_correl_map_list[i]
        correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

        for k, correl_map in enumerate(correl_maps_sorted):
            fig2.add_trace(
                go.Heatmap(
                    z=correl_map,
                    zmin=0, zmax=1,
                    colorscale='Viridis',
                    showscale=(k == 0 or k == num_cols - 1),
                    colorbar = dict(title="Value", len=0.75, x=1.02)
                ),
                row=1,
                col=k + 1
            )

        fig2.update_layout(
            height=300,
            width=300 * num_cols,
            title_text=f"Full Population PV Correlation Map | Ref: {original_shapes[shape_ref-1]}",
            title_x=0.5,
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0–1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(correl_maps_sorted[1:])]}]),
                    ],
                    showactive=False,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        #fig2.show()

        list_figs_for_html.append(fig2)
        list_figs_output[1].append(fig2)


    # PV Correlation Hist

    bin_start = 0
    bin_end = 1
    bin_size = (bin_end - bin_start) / 30

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = nb_shapes

        fig3 = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=[
                f"{original_shapes[shape_ref_list[i]-1]}-{label}"
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.03
        )

        correl_maps = all_correl_map_list[i]
        correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

        for k, correl_map in enumerate(correl_maps_sorted):
            fig3.add_trace(
                go.Histogram(
                    x=correl_map.flatten(),
                    xbins=dict(
                        start=bin_start,
                        end=bin_end,
                        size=bin_size
                    ),
                    marker_color='steelblue',
                    showlegend=False
                ),
                row=1,
                col=k + 1
            )
                
            fig3.update_xaxes(range=[0, 1], row=1, col=k + 1)
            fig3.update_yaxes(range=[0, 70], row=1, col=k + 1)

        fig3.update_layout(
            title=f"Full Population PV Correlation Histograms | Ref: {original_shapes[shape_ref-1]}",
            title_x=0.5,
            title_y=0.999,
            width=300 * num_cols,
            height=300,
            margin=dict(t=40, b=30)
        )

        #fig3.show()     

        list_figs_for_html.append(fig3)
        list_figs_output[2].append(fig3)


    # PV Correlation Boxes

    colors_bin_1 = [
        (6, 5, 80, 0.7),   # Red
        (6, 37, 100, 0.6),
        (220, 220, 253,1),   # Gray midpoint
        (240, 228, 225,1),
        (206, 15, 15, 0.6),
        (150, 7, 7, 0.6),    # Blue
        (0, 0, 0, 0.5),
        (0, 0, 0, 0.5),
    ]
    colors_bin_2 = [
        (150, 7, 7, 0.6),    # Blue
        (206, 15, 15, 0.6),
        (240, 228, 225,1),
        (220, 220, 253,1),   # Gray midpoint
        (6, 37, 100, 0.6),
        (6, 5, 80, 0.7),   # Red
        (0, 0, 0, 0.5),
        (0, 0, 0, 0.5),
    ]

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)

        fig4 = make_subplots(
            rows=1,
            cols=1,
            vertical_spacing=0.04,
            horizontal_spacing=0.02
        )

        correl_maps = all_correl_map_list[i]
        correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

        if i==0:
            colors_bin = colors_bin_1.copy()
        else:
            colors_bin = colors_bin_2.copy()

        for k, correl_map in enumerate(correl_maps_sorted):
            
            #print(f"rgba"+str(colors_bin[k]))
            fig4.add_trace(
                go.Box(
                    y=correl_map.flatten(),
                    x=[labels_list[i][k]] * len(correl_map.flatten()),
                    boxpoints=False,
                    marker=dict(
                        color=f"rgba(50, 50, 150, 0.2)",
                        size=4,
                        line=dict(width=0)
                    ),
                    fillcolor=f"rgba"+str(colors_bin[k]),
                    line=dict(color='black', width=1),
                    whiskerwidth=0.6,
                    legendgroup='Boxes ',
                    showlegend=False,
                ),
                row=1,
                col=1
            )

            fig4.add_trace(
                go.Box(
                    y=correl_map.flatten(),
                    x=[labels_list[i][k]] * len(correl_map.flatten()),
                    name=f'Points',
                    boxpoints="all",
                    pointpos=0,
                    jitter=0.3,
                    marker=dict(
                        color=f"rgba(0, 0, 0, 0.15)",
                        size=4,
                        line=dict(width=0)
                    ),
                    fillcolor=f"rgba(255, 255, 255, 0)",
                    line_color=f"rgba(255, 255, 255, 0)", 
                    legendgroup='Points ',
                    showlegend=(k==0),
                ),
                row=1,
                col=1,
            )

        fig4.update_xaxes(type="category", row=1, col=1)

        fig4.update_layout(
            legend=dict(
                font=dict(
                    size=20,
                    color="black"
                ),
            )
        )

        fig4.update_layout(
            title=dict(
                text=f"Full Population PV Correlation Boxes | Ref: {original_shapes[shape_ref-1]}",
                x=0.45,  
                y=0.999,
                font=dict(size=20)
            ),
            yaxis=dict(range=[-0.1, 1.1], title=""),
            xaxis=dict(title=""),
            width=100 * nb_shapes,
            height=400,
            margin=dict(t=40, b=60)
        )

        fig4.update_layout(
            xaxis=dict(
                tickfont=dict(size=20,)
            ),
            yaxis=dict(
                tickfont=dict(size=15,)
            )
        )

        #fig4.show()

        list_figs_for_html.append(fig4)
        list_figs_output[3].append(fig4)


    # PV CROSS-Correlation Boxes

    #print(len(all_cross_correl_list))
    #for l in all_cross_correl_list:
    #    print("list in all_cross_correl_list: ", len(l))
    #    for le in l:
    #        print(len(le))

    for i, all_cross_correl in enumerate(all_cross_correl_list):

        num_animals = len(animal_names)
        num_cols = len(all_cross_correl[0]) # = nb of recordings/shapes
        nb_shapes = len(original_shapes)

        # MEAN DATA
        all_cross_correl = np.array(all_cross_correl)
        print(all_cross_correl.shape)
        mean_cross_correl_map = np.nanmean(all_cross_correl, axis=0)
        mean_cross_correl_map_sorted = [np.nan_to_num(mean_cross_correl_map[k,:,:], nan=0) for k in order_list[i]] 
        correl_maps_sorted = [m.flatten() for m in mean_cross_correl_map_sorted]

        fig5 = make_subplots(
            rows=1,
            cols=1,
            vertical_spacing=0.04,
            horizontal_spacing=0.02
        )
        

        if i==0:
            colors_bin = colors_bin_1.copy()
        else:
            colors_bin = colors_bin_2.copy()

        for k, correl_map in enumerate(correl_maps_sorted):
            
            #print(f"rgba"+str(colors_bin[k]))
            fig5.add_trace(
                go.Box(
                    y=correl_map.flatten(),
                    x=[labels_list[i][k]] * len(correl_map.flatten()),
                    boxpoints=False,
                    marker=dict(
                        color=f"rgba(50, 50, 150, 0)",
                        size=4,
                        line=dict(width=0)
                    ),
                    fillcolor=f"rgba"+str(colors_bin[k]),
                    line=dict(color='black', width=1),
                    whiskerwidth=0.6,
                    legendgroup='Boxes ',
                    showlegend=False,
                ),
                row=1,
                col=1
            )

            fig5.add_trace(
                go.Box(
                    y=correl_map.flatten(),
                    x=[labels_list[i][k]] * len(correl_map.flatten()),
                    name=f'Points',
                    boxpoints="all",
                    pointpos=0,
                    jitter=0.3,
                    marker=dict(
                        color=f"rgba(0, 0, 0, 0.04)",
                        size=4,
                        line=dict(width=0)
                    ),
                    fillcolor=f"rgba(255, 255, 255, 0)",
                    line_color=f"rgba(255, 255, 255, 0)", 
                    legendgroup='Points ',
                    showlegend=(k==0),
                ),
                row=1,
                col=1,
            )

        fig5.update_xaxes(type="category", row=1, col=1)

        fig5.update_layout(
            legend=dict(
                font=dict(
                    size=20,
                    color="black"
                ),
            )
        )

        fig5.update_layout(
            title=dict(
                text=f"Full Population PV Cross Correlation Boxes | Ref: {original_shapes[shape_ref_list[i]-1]}",
                x=0.45,  
                y=0.999,
                font=dict(size=20)
            ),
            yaxis=dict(range=[-0.1, 1.1], title=""),
            xaxis=dict(title=""),
            width=100 * nb_shapes,
            height=400,
            margin=dict(t=40, b=60)
        )

        fig5.update_layout(
            xaxis=dict(
                tickfont=dict(size=20,)
            ),
            yaxis=dict(
                tickfont=dict(size=15,)
            )
        )

        #fig5.show()

        list_figs_for_html.append(fig5)
        list_figs_output[4].append(fig5)

    # PV CROSS-Correlation Violins

    for i, all_cross_correl in enumerate(all_cross_correl_list):

        num_animals = len(animal_names)
        num_cols = len(all_cross_correl[0])  # = nb of recordings/shapes
        nb_shapes = len(original_shapes)

        # MEAN DATA
        all_cross_correl = np.array(all_cross_correl)
        print(all_cross_correl.shape)
        mean_cross_correl_map = np.nanmean(all_cross_correl, axis=0)
        mean_cross_correl_map_sorted = [np.nan_to_num(mean_cross_correl_map[k, :, :], nan=0) for k in order_list[i]] 
        correl_maps_sorted = [m.flatten() for m in mean_cross_correl_map_sorted]

        fig6 = make_subplots(
            rows=1,
            cols=1,
            vertical_spacing=0.04,
            horizontal_spacing=0.02
        )

        if i == 0:
            colors_bin = colors_bin_1.copy()
        else:
            colors_bin = colors_bin_2.copy()

        for k, correl_map in enumerate(correl_maps_sorted):

            fig6.add_trace(
                go.Violin(
                    y=correl_map.flatten(),
                    x=[labels_list[i][k]] * len(correl_map.flatten()),
                    name=f"Violin",
                    points="all",
                    pointpos=0,
                    jitter=0.3,
                    marker=dict(
                        color="rgba(0, 0, 0, 0)", # rgba(0, 0, 0, 0.04)
                        size=4,
                        line=dict(width=0)
                    ),
                    fillcolor=f"rgba{colors_bin[k]}",
                    line=dict(color="black", width=1),
                    showlegend=(k == 0),
                    legendgroup="Violin",
                    meanline_visible=True
                ),
                row=1,
                col=1
            )

        fig6.update_xaxes(type="category", row=1, col=1)

        fig6.update_layout(
            title=dict(
                text=f"Full Population PV Cross Correlation Violins | Ref: {original_shapes[shape_ref_list[i]-1]}",
                x=0.45,
                y=0.999,
                font=dict(size=20)
            ),
            yaxis=dict(range=[-0.1, 1.1], title=""),
            xaxis=dict(title=""),
            width=100 * nb_shapes,
            height=400,
            margin=dict(t=40, b=60),
            legend=dict(
                font=dict(size=20, color="black")
            ),
            xaxis_tickfont=dict(size=20),
            yaxis_tickfont=dict(size=15)
        )

        #fig6.show()

        list_figs_for_html.append(fig6)
        list_figs_output[5].append(fig6)

    root_dir = get_root_dir(all_info_session_list)
    save_dir = create_figs_dir(root_dir)

    #fig_5_S1 = list_figs[-2]
    #fig_5_C1 = list_figs[-1]
    #pio.write_image(fig=fig_5_S1, file=os.path.join(save_dir, "fig_PV_CROSS_pearson_S1.svg"), format="svg")
    #pio.write_image(fig=fig_5_C1, file=os.path.join(save_dir, "fig_PV_CROSS_pearson_C1.svg"), format="svg")

    # Convert figure to HTML
    #list_figs = [to_html(fig, full_html=False) for fig in list_figs]

    #combined_html = "<br><hr><br>".join(list_figs)
    #html_path = os.path.join(save_dir, 'PV.html')
    #with open(html_path, "w") as f:
    #    f.write(combined_html)
    #print(f"Figure saved to {html_path}")

    figs_output = {
        "fig1": list_figs_output[0],
        "fig2": list_figs_output[1],
        "fig3": list_figs_output[2],
        "fig4": list_figs_output[3],
        "fig5": list_figs_output[4],
        "fig6": list_figs_output[5],
    }
    
    return figs_output

def plot_PV_correl_population_CLUSTERMAPS(all_info_session_list, all_pv_session_list, shape_ref_list, labels_list, order_list, original_shapes, **kwargs):

    # Reshape pv correl info
    nb_animals = len(all_pv_session_list)
    nb_shape_ref_pv = all_pv_session_list[0]['params']['nb_ref']
    print("nb_shape_ref_pv: ", nb_shape_ref_pv)
    all_cross_correl_list = [[] for k in range(nb_shape_ref_pv)]
    for i in range(nb_shape_ref_pv):
        for j in range(nb_animals):
            all_cross_correl_list[i].append(all_pv_session_list[j]['pv_all_cross_correls'][i])

    save_dir = kwargs.get("save_dir", None)
    animal_names = kwargs.get("animal_names", [str(i)+'/'+str(len(all_cross_correl_list[0])) for i in range(len(all_cross_correl_list[0]))])
    list_figs_for_html = []
    list_figs_output = [[] for k in range(6)]

    if len(all_cross_correl_list) != len(shape_ref_list):
        raise ValueError("Nb of cross correl list =/= nb of reference shape !!!")
    if len(all_cross_correl_list[0]) != len(all_cross_correl_list[1]) or len(all_cross_correl_list) != len(labels_list) or len(all_cross_correl_list) != len(labels_list):
        raise ValueError("Nb of recordings must be constant !!!")

    #####################
    ## PV CROSS-CORREL ##
    #####################

    PV_Cross_Correl_matrix_average = np.full((nb_shape_ref_pv,nb_shape_ref_pv),np.nan)

    for i, all_cross_correl in enumerate(all_cross_correl_list):

        num_animals = len(animal_names)
        num_cols = len(all_cross_correl[0]) # = nb of recordings/shapes
        nb_shapes = len(original_shapes)

        fig1 = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=[
                f"{original_shapes[shape_ref_list[i]-1]}-{label}"
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        # MEAN DATA
        all_cross_correl = np.array(all_cross_correl) # (nb_animals, nb_shapes, 33, 33)
        mean_cross_correl_map = np.nanmean(all_cross_correl, axis=0) # average over all mice
        mean_cross_correl_map_sorted = [np.nan_to_num(mean_cross_correl_map[k,:,:], nan=0) for k in order_list[i]] #sort according to order


        for k in range(num_cols):

            fig1.add_trace(
                go.Heatmap(
                    z=mean_cross_correl_map_sorted[k],
                    zmin=0, zmax=1,
                    colorscale='Viridis',
                    showscale=(k == 0 or k == num_cols - 1),
                    colorbar = dict(title="Value", len=0.75, x=1.02)
                ),
                row=1,
                col=k + 1
            )

            # Store Average for clustering
            PV_Cross_Correl_matrix_average[i,k] = np.mean(mean_cross_correl_map_sorted[k])

        fig1.update_layout(
            height=300,
            width=300 * num_cols,
            title_text=f"Mean PV Cross-Correlation | Ref: {original_shapes[shape_ref_list[i]-1]}",
            title_x=0.5,
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0-1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(mean_cross_correl_map_sorted[1:])]}]),
                    ],
                    showactive=False,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        #fig1.show()

        list_figs_for_html.append(fig1)
        list_figs_output[0].append(fig1)
        
    #################################################################################

    ######################
    ## REGULAR PV STATS ##
    ######################

    # Load all PV Correl Maps
    all_correl_map_list = []
    for i, shape_ref in enumerate(shape_ref_list):

        nb_tot_cells = 0
        all_pv_maps = []

        # Compute PV for all animals + Count tot nb of cells
        for j, animal_name in enumerate(animal_names):

            pv_map = compute_population_vector(all_info_session_list[j])
            all_pv_maps.append(pv_map)
            nb_tot_cells += pv_map.shape[3]

        # Concatenate into 1 PV Map
        pv_map_all_population = np.zeros((nb_shapes, pv_map.shape[1], pv_map.shape[2], nb_tot_cells))
        prev_lim = 0
        for j, animal_name in enumerate(animal_names):

            pv_map_all_population[:,:,:,prev_lim:prev_lim+all_pv_maps[j].shape[3]] = all_pv_maps[j].copy()
            prev_lim = all_pv_maps[j].shape[3]

        # Compute spatial correls
        correl_maps = []
        for k in range(nb_shapes):
            correl_map, *_ = compute_correl_pv(shape_ref, k+1, pv_map_all_population)
            correl_maps.append(correl_map)

        all_correl_map_list.append(correl_maps)

    ######################
    ## REGULAR PV STATS ##
    ######################

    # PV Correlation Map

    PV_Correl_matrix_average = np.full((nb_shape_ref_pv,nb_shape_ref_pv),np.nan)

    for i, shape_ref in enumerate(shape_ref_list):

        num_animals = len(animal_names)
        num_cols = nb_shapes

        fig2 = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=[
                f"{original_shapes[shape_ref_list[i]-1]}-{label}"
                for label in labels_list[i]
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.02
        )

        correl_maps = all_correl_map_list[i]
        correl_maps_sorted = [correl_maps[k] for k in order_list[i]]

        for k, correl_map in enumerate(correl_maps_sorted):
            fig2.add_trace(
                go.Heatmap(
                    z=correl_map,
                    zmin=0, zmax=1,
                    colorscale='Viridis',
                    showscale=(k == 0 or k == num_cols - 1),
                    colorbar = dict(title="Value", len=0.75, x=1.02)
                ),
                row=1,
                col=k + 1
            )

            # Store Average for clustering
            PV_Correl_matrix_average[i,k] = np.mean(correl_map)

        fig2.update_layout(
            height=300,
            width=300 * num_cols,
            title_text=f"Full Population PV Correlation Map | Ref: {original_shapes[shape_ref-1]}",
            title_x=0.5,
            margin=dict(t=40, b=20),
            updatemenus=[
                dict(
                    type="buttons",
                    direction="down",
                    buttons=[
                        dict(label="Full range (0–1)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [1]}]),
                        dict(label=f"Max contrast (0-zmax)",
                            method="restyle",
                            args=[{"zmin": [0], "zmax": [np.max(correl_maps_sorted[1:])]}]),
                    ],
                    showactive=False,
                    x=1.15,
                    y=0.5
                )
            ]
        )

        #fig2.show()

        list_figs_for_html.append(fig2)
        list_figs_output[1].append(fig2)


    #######################
    # SEABORN CLUSTERMAPS #
    #######################

    df = pd.DataFrame(PV_Correl_matrix_average, index= labels_list[0], columns= original_shapes)
    #plt.figure(figsize=(5,5))
    sns.clustermap(
        df,
        method='average',
        metric='euclidean',
        cmap='viridis',
        annot=True,
        figsize=(8, 8),                # Bigger figure
        dendrogram_ratio=(0.2, 0.2),  # Control size of dendrograms (top, side)
        cbar_pos=(0.02, 0.8, 0.05, 0.18),  # Colorbar position: (x, y, width, height)
        linewidths=0.5
    )
    plt.title("Average PV Correlations")
    plt.show()

    df = pd.DataFrame(PV_Cross_Correl_matrix_average, index= labels_list[0], columns= original_shapes) 
    #plt.figure(figsize=(5,5))
    sns.clustermap(
        df,
        method='average',
        metric='euclidean',
        cmap='viridis',
        annot=True,
        figsize=(8, 8),                # Bigger figure
        dendrogram_ratio=(0.2, 0.2),  # Control size of dendrograms (top, side)
        cbar_pos=(0.02, 0.8, 0.05, 0.18),  # Colorbar position: (x, y, width, height)
        linewidths=0.5
    )
    plt.title("Average PV Cross-Correlations")
    plt.show()

    #######################

    colors_bin = [
        (6, 5, 80, 0.8),   # Red
        (6, 37, 100, 0.6),
        (220, 220, 253,1),   # Gray midpoint
        (240, 228, 225,1),
        (206, 15, 15, 0.6),
        (150, 7, 7, 0.8)    # Blue
    ]
    colors = []
    for (a,b,c,d) in colors_bin:
        a/=255
        b/=255
        c/=255
        colors.append((a,b,c,d))

    ##############

    spatial_info_stability = np.mean(PV_Correl_matrix_average, axis=0)
    values = spatial_info_stability[:-2]
    labels = labels_list[0][:-2]

    plt.figure(figsize=(5,5))
    plt.bar([k for k in range(nb_shape_ref_pv-2)], values[::-1], color=colors[::-1])
    #plt.axhline(y=pc_stability_baseline, color='black', linestyle='--', linewidth=2, label='Shuffle')
    plt.xticks([k for k in range(nb_shape_ref_pv-2)], labels[::-1], rotation=45)
    plt.title("Spatial Info Stability")
    plt.ylim(0, 0.75)
    #plt.legend()
    plt.tight_layout()
    plt.show()

    ##############

    spatial_info_cross_stability = np.mean(PV_Cross_Correl_matrix_average, axis=0)
    values = spatial_info_cross_stability[:-2]
    labels = labels_list[0][:-2]

    plt.figure(figsize=(5,5))
    plt.bar([k for k in range(nb_shape_ref_pv-2)], values[::-1], color=colors[::-1])
    #plt.axhline(y=pc_stability_baseline, color='black', linestyle='--', linewidth=2, label='Shuffle')
    plt.xticks([k for k in range(nb_shape_ref_pv-2)], labels[::-1], rotation=45)
    plt.title("Spatial Info Cross-Stability")
    plt.ylim(0, 0.2)
    #plt.legend()
    plt.tight_layout()
    plt.show()


    #######################

    root_dir = get_root_dir(all_info_session_list)
    save_dir = create_figs_dir(root_dir)

    figs_output = {
        "fig1": list_figs_output[0],
        "fig2": list_figs_output[1],
    }
    
    return figs_output

###############################
# POPULATION VECTORS CONTRIBS #
###############################


def compute_PV_contrib_maps(all_info_session_list, all_pv_session_list, correl_matrices_list, nb_remapping_categories=2, **kwargs):

    # Define remapping categories
    # For each pair of shapes categorize place cells (use cell_id) into a remapping category
    #   -> output should be list for each category  

    # Compute Contribs
    #    Structure:
    #    loop over mice
    #       loop over pairs of shape
    #           loop over all place cells 
    #               -> take all common place cells, based on remapping metrics, 
    #                  add heatmap_metrics (place field bins, place field peak) to the corresponding contrib_map
    #                   

    ############################

    # Check Params
    heatmap_metrics = kwargs.get('heatmap_metrics', 'bins')
    if not isinstance(heatmap_metrics, str):
        raise ValueError("heatmap_metrics should be a str: 'bins' (= place fields bins counts) or 'peaks' (= place fields peak counts).")  
    elif heatmap_metrics.casefold() not in ['bins', 'peaks']:
        raise ValueError("heatmap_metrics should be a str: 'bins' or 'peaks'.")
    
    # Store Params
    nb_animals = len(all_pv_session_list)
    nb_shapes, nb_bins, _, _ = all_pv_session_list[0]['pv_maps'].shape # get pv_maps sizes

    # Get Pairs Info For Remapping Metrics
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW([k+1 for k in range(nb_shapes)], nb_tot_shapes=nb_shapes)
    if nb_pairs != correl_matrices_list[0].shape[1]: # Check nb of pairs
        raise ValueError("nb of pairs are not equal with remapping_correl data: 'correl_matrices_list[0].shape[1]'. ")
    # Get Pairs Info For Contrib (with redundancy as we want every shape as ref, bc heatmap depends on wich ref we use)
    shape_pairs_contribs, shape_pairs_index_contribs, nb_pairs_contribs = return_shapes_pair_index_list_NEW([k+1 for k in range(nb_shapes)], nb_tot_shapes=nb_shapes, redundancy=True)
    print(len(shape_pairs_contribs), shape_pairs_contribs)
    
    # Define threshold values based on # of categories
    categories_values, categories_step = np.linspace(0,1,num=nb_remapping_categories+1, retstep=True)
    remapping_thresholds = np.round(categories_values[1:-1],5)

    ############################
    
    # Output array
    contrib_maps_shape = (nb_animals, nb_remapping_categories, nb_pairs_contribs, nb_bins, nb_bins) 
    contrib_maps = np.full(contrib_maps_shape, 0)

    # Loop over animals
    for i, correl_matrix_animal in enumerate(correl_matrices_list):

        # Get place cells id for the animal
        place_cell_id_all_recordings = return_place_cells_id_all_recordings(all_info_session_list[i])
        unique_cell_id = list(np.unique(place_cell_id_all_recordings))

        for j, pair in enumerate(shape_pairs_contribs):

            shape_1, shape_2 = pair

            # Get corresponding pair index in Remapping Metrics
            pair_in_remapping_metrics = return_shapes_pair_element_index(min(shape_1,shape_2), max(shape_1,shape_2), shape_pairs)

            # Get common place cells id
            common_place_cells_id = list((Counter(place_cell_id_all_recordings[shape_1-1]) & Counter(place_cell_id_all_recordings[shape_2-1])).elements())

            for cell_id in common_place_cells_id:

                cell_index_in_remapping_metrics = unique_cell_id.index(cell_id)
                correl_for_cell = correl_matrix_animal[cell_index_in_remapping_metrics, pair_in_remapping_metrics, :, :] 
                # correl_for_cell: Correl values for a given cell and a given pair is an array f size (max_nb_fields, max_nb_fields) usually (2,2)

                N, M = correl_for_cell.shape
                if N != M:
                    raise ValueError("correl_matrix doesn't have symetric arrays (last 2 dims not equal)")
                tri_indices = np.triu_indices(N) # np.triu_indices(N)

                # Main Value
                average_correl_for_cell = np.nanmean(correl_for_cell[tri_indices])

                # Compare value to remapping thresholds:
                cell_category = bisect.bisect_right(remapping_thresholds, average_correl_for_cell)

                # Get cell id in all_info_session
                cell_index = get_cell_index_in_place_cells_list(cell_id, shape_1, place_cell_id_all_recordings)[0]

                # Add heatmap_metric +1 to the corresponding contrib_map and spatial bins
                if heatmap_metrics == 'bins':
                    
                    # Get place field bins in ref shape (shape_1)
                    place_field_bins = all_info_session_list[i]['place_fields_bins'][shape_1-1][cell_index[0]]
                    
                    # Add to heatmap
                    for bins in place_field_bins:
                        x,y = np.unravel_index(bins, (nb_bins,nb_bins)) # Convert flat index to 2d index
                        contrib_maps[i, cell_category, j, x, y] += 1

                elif heatmap_metrics == 'peaks':

                    # Get place field bins in ref shape (shape_1)
                    place_field_peak_coords = all_info_session_list[i]['place_field_peaks_coords'][shape_1-1][cell_index[0]]
                    
                    # Add to heatmap
                    x,y = place_field_peak_coords[0]
                    contrib_maps[i, cell_category, j, x, y] += 1

    return contrib_maps, remapping_thresholds

##################
# GRAPH ANALYSIS #
##################

def contruct_remapping_stats_all_pairs_OLD(all_data_list, remapping_metrics_data: dict, remapping_metrics_shuffled: dict, order, original_shapes, labels, nb_cells_ponderation=True, display=False, plot_all_animals=False, **kwargs):

    nb_recordings_picked = len(order)
    nb_recordings = len(all_data_list[0]['mobility'])
    nb_animal = len(all_data_list)
    recordings_list = ['R' + str(i + 1) for i in range(nb_recordings)]
    shape_list_num = [k for k in range(1,nb_recordings+1)]
    shapes_reordered = [original_shapes[i] for i in order]

    # Store nb_cells_tot for each animal
    nb_cells_tot_list = []
    for data in all_data_list:
        nb_cells_tot_list.append(data['nb_cells_tot'][0])
    nb_cells_tot_weights = np.array(nb_cells_tot_list)/np.sum(nb_cells_tot_list)

    save_dir = kwargs.get('save_dir', None)
    animal_names = kwargs.get("animal_names", None)

    # Check Remapping Dict 
    required_keys = [
        'distance_matrices_list',
        'overlap_bins_matrices_list',
        'angles_matrices_list',
        'correl_matrices_list'
    ]
    for key in required_keys:
        if key not in remapping_metrics_data:
            raise KeyError(f"Missing key: '{key}' in remapping_metrics_data.")
        if not isinstance(remapping_metrics_data[key], list):
            raise TypeError(f"Value for key '{key}' must be a list.")
        if len(remapping_metrics_data[key]) != nb_animal:
            raise ValueError(f"List for key '{key}' has {len(remapping_metrics_data[key])} elements; expected {nb_animal}.")
    # Check Remapping Shuffled Dict
    required_keys = [
        'distance_matrices_list_SHUFFLE',
        'overlap_bins_matrices_list_SHUFFLE',
        'angles_matrices_list_SHUFFLE',
        'correl_matrices_list_SHUFFLE'
    ]
    for key in required_keys:
        if key not in remapping_metrics_shuffled:
            raise KeyError(f"Missing key: '{key}' in remapping_metrics_shuffled.")
        if not isinstance(remapping_metrics_shuffled[key], list):
            raise TypeError(f"Value for key '{key}' must be a list.")
        if len(remapping_metrics_shuffled[key]) != nb_animal:
            raise ValueError(f"List for key '{key}' has {len(remapping_metrics_shuffled[key])} elements; expected {nb_animal}.")

    ###########################
    # EXTRACT DATA FROM DICTS #
    ###########################

    distance_matrices_list =  remapping_metrics_data['distance_matrices_list']
    overlap_bins_matrices_list = remapping_metrics_data['overlap_bins_matrices_list']
    angles_matrices_list = remapping_metrics_data['angles_matrices_list']
    correl_matrices_list = remapping_metrics_data['correl_matrices_list']

    distance_matrices_list_SHUFFLE =  remapping_metrics_shuffled['distance_matrices_list_SHUFFLE']
    overlap_bins_matrices_list_SHUFFLE = remapping_metrics_shuffled['overlap_bins_matrices_list_SHUFFLE']
    angles_matrices_list_SHUFFLE = remapping_metrics_shuffled['angles_matrices_list_SHUFFLE']
    correl_matrices_list_SHUFFLE = remapping_metrics_shuffled['correl_matrices_list_SHUFFLE']

    #################
    # OUTPUT WEIGTH #
    #################

    nb_metrics = 4
    weight_matrix_average = np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan)
    weight_matrix_average_SHUFFLE = np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan)
    all_animal_weights_list = [
        np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan),
        np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan),
        np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan),
        np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan),
        np.full((nb_metrics, nb_recordings_picked, nb_recordings_picked), np.nan)
    ]
    all_animal_weights_list_SHUFFLE = []

    # Loop over all shapes as references
    for ref_ind, reference_shape in enumerate(shape_list_num):

        reference_shape_order = order[ref_ind]
        print(reference_shape, reference_shape_order)

        # Get Pairs Info
        shape_pairs, shape_pairs_index, nb_pairs_tot = return_shapes_pair_index_list_NEW(shape_list_num, nb_tot_shapes=len(recordings_list))
        pairs_index_list = shape_pairs_index[reference_shape-1]
        nb_pairs = len(pairs_index_list)

        # Create a list with couples to iterate properly for each animal
        list_plot_data = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list)]
        list_plot_shuffled = [(a, b, c, d) for a, b, c, d in zip(distance_matrices_list_SHUFFLE, overlap_bins_matrices_list_SHUFFLE, angles_matrices_list_SHUFFLE, correl_matrices_list_SHUFFLE)]

        # Initialize containers for final plot
        average_nb_place_cells_used_tot = []
        average_distances_all_tot = []
        average_overlap_all_tot  = []
        average_angles_all_tot  = []
        average_correl_all_tot  = []
        average_distances_all_shuffled_tot = []
        average_overlap_all_shuffled_tot  = []
        average_angles_all_shuffled_tot  = []
        average_correl_all_shuffled_tot  = []

        # This loop iterates through animals
        for i, plot_data  in enumerate(list_plot_data):

            distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix = plot_data
            distance_matrix_SHUFFLE, overlap_bins_matrix_SHUFFLE, angle_matrix_SHUFFLE, correl_matrix_SHUFFLE = list_plot_shuffled[i]

            weight_matrix_animal = np.full((nb_metrics, nb_recordings, nb_recordings), np.nan)

            # Initialize containers for animal
            average_distances_all = []
            average_overlap_all = []
            average_angle_all = []
            average_correl_all = []
            average_distances_all_shuffled = []
            average_overlap_all_shuffled = []
            average_angle_all_shuffled = []
            average_correl_all_shuffled = []

            #
            data_len = []
            check_pairs = []

            # Compute Values for 1 Animal
            for pair_index in pairs_index_list:

                shape_1, shape_2 = shape_pairs[pair_index]
                if shape_1 != reference_shape:
                    other_shape = shape_1
                elif shape_2 != reference_shape:
                    other_shape = shape_2

                check_pairs.append((shape_1,shape_2))
                average_distances, std_distances, average_overlap, std_overlap, average_angles, std_angles, average_correl, std_correl =  return_remapping_stats(
                                                                                                                                                                shape_1, 
                                                                                                                                                                shape_2, 
                                                                                                                                                                shape_pairs, 
                                                                                                                                                                distance_matrix, 
                                                                                                                                                                overlap_bins_matrix, 
                                                                                                                                                                angle_matrix, 
                                                                                                                                                                correl_matrix, 
                                                                                                                                                                display=False
                                                                                                                                                                )

                average_distances_shuffled, std_distances, average_overlap_shuffled, std_overlap, average_angles_shuffled, std_angles, average_correl_shuffled, std_correl =  return_remapping_stats(
                                                                                                                                                                shape_1, 
                                                                                                                                                                shape_2, 
                                                                                                                                                                shape_pairs, 
                                                                                                                                                                distance_matrix_SHUFFLE, 
                                                                                                                                                                overlap_bins_matrix_SHUFFLE, 
                                                                                                                                                                angle_matrix_SHUFFLE, 
                                                                                                                                                                correl_matrix_SHUFFLE, 
                                                                                                                                                                display=False
                                                                                                                                                                )

                average_distances_cleaned = [v for v in average_distances if not np.isnan(v)]
                average_overlap_cleaned = [v for v in average_overlap if not np.isnan(v)]
                average_angles_cleaned = [v for v in average_angles if not np.isnan(v)]
                average_correl_cleaned = [v for v in average_correl if not np.isnan(v)]
                average_distances_SHUFFLED_cleaned = [v for v in average_distances_shuffled if not np.isnan(v)]
                average_overlap_SHUFFLED_cleaned = [v for v in average_overlap_shuffled if not np.isnan(v)]
                average_angles_SHUFFLED_cleaned = [v for v in average_angles_shuffled if not np.isnan(v)]
                average_correl_SHUFFLED_cleaned = [v for v in average_correl_shuffled if not np.isnan(v)]

                #print("len for each pair")
                #print(len(average_distances_cleaned))
                #print(len(average_distances_SHUFFLED_cleaned))

                average_distances_all.append(average_distances_cleaned)
                average_overlap_all.append(average_overlap_cleaned)
                average_angle_all.append(average_angles_cleaned)
                average_correl_all.append(average_correl_cleaned)
                average_distances_all_shuffled.append(average_distances_SHUFFLED_cleaned)
                average_overlap_all_shuffled.append(average_overlap_SHUFFLED_cleaned)
                average_angle_all_shuffled.append(average_angles_SHUFFLED_cleaned)
                average_correl_all_shuffled.append(average_correl_SHUFFLED_cleaned)

                data_len.append(len(average_distances_cleaned))

            # Sort Mean Values according to the Order
            data_len_sorted = [data_len[i] for i in order]
            average_nb_place_cells_used_sorted = np.array(data_len_sorted)
            average_distances_all_sorted = [np.mean(average_distances_all[i]) for i in order]
            average_overlap_all_sorted = [np.mean(average_overlap_all[i]) for i in order]
            average_angles_all_sorted = [np.mean(average_angle_all[i]) for i in order]
            average_correl_all_sorted = [np.mean(average_correl_all[i]) for i in order]
            average_distances_all_sorted_shuffled = [np.mean(average_distances_all_shuffled[i]) for i in order]
            average_overlap_all_sorted_shuffled  = [np.mean(average_overlap_all_shuffled[i]) for i in order]
            average_angles_all_sorted_shuffled  = [np.mean(average_angle_all_shuffled[i]) for i in order]
            average_correl_all_sorted_shuffled  = [np.mean(average_correl_all_shuffled[i]) for i in order]

            # Sort ALL Mean Values according to the Order
            animal_distances_all_sorted = [average_distances_all[i] for i in order] # all the distances for 1 animal for the shapes in order
            animal_distances_all_sorted_shuffled = [average_distances_all_shuffled[i] for i in order]
            animal_overlap_all_sorted = [average_overlap_all[i] for i in order]
            animal_overlap_all_sorted_shuffled = [average_overlap_all_shuffled[i] for i in order]
            animal_angles_all_sorted = [average_angle_all[i] for i in order]
            animal_angles_all_sorted_shuffled = [average_angle_all_shuffled[i] for i in order]
            animal_correl_all_sorted = [average_correl_all[i] for i in order]
            animal_correl_all_sorted_shuffled = [average_correl_all_shuffled[i] for i in order]

            # Store Weights for this animal
            all_animal_weights_list[i][0,reference_shape_order,:] = np.array([np.mean(values) for values in animal_distances_all_sorted]).copy()
            all_animal_weights_list[i][1,reference_shape_order,:] = np.array([np.mean(values) for values in animal_overlap_all_sorted]).copy()
            all_animal_weights_list[i][2,reference_shape_order,:] = np.array([np.mean(values) for values in animal_angles_all_sorted]).copy()
            all_animal_weights_list[i][3,reference_shape_order,:] = np.array([np.mean(values) for values in animal_correl_all_sorted]).copy()

            #print('weight_matrix_animal[0,:,:]: ',all_animal_weights_list[i][0,:,:])
            #plt.figure(figsize=(12,3))
            #plt.subplot(1,4,1)
            #plt.plot(np.array([np.mean(values) for values in animal_distances_all_sorted]),'o-')
            #plt.subplot(1,4,2)
            #plt.plot(np.array([np.mean(values) for values in animal_overlap_all_sorted]),'o-')
            #plt.subplot(1,4,3)
            #plt.plot(np.array([np.mean(values) for values in animal_angles_all_sorted]),'o-')
            #plt.subplot(1,4,4)
            #plt.plot(np.array([np.mean(values) for values in animal_correl_all_sorted]),'o-')
            #plt.suptitle(animal_names[i])
            #plt.show()


            # Store Values to compute Mean/Std
            average_distances_all_tot.append(average_distances_all_sorted)
            average_overlap_all_tot.append(average_overlap_all_sorted)
            average_angles_all_tot.append(average_angles_all_sorted)
            average_correl_all_tot.append(average_correl_all_sorted)
            average_nb_place_cells_used_tot.append(average_nb_place_cells_used_sorted)
            average_distances_all_shuffled_tot.append(average_distances_all_sorted_shuffled)
            average_overlap_all_shuffled_tot.append(average_overlap_all_sorted_shuffled)
            average_angles_all_shuffled_tot.append(average_angles_all_sorted_shuffled)
            average_correl_all_shuffled_tot.append(average_correl_all_sorted_shuffled)

        # Convert to numpy for mean/std
        average_nb_place_cells_used_tot = np.array(average_nb_place_cells_used_tot)
        average_distances_all_tot = np.array(average_distances_all_tot)
        average_overlap_all_tot = np.array(average_overlap_all_tot)
        average_angles_all_tot = np.array(average_angles_all_tot)
        average_correl_all_tot = np.array(average_correl_all_tot)
        #
        average_distances_all_shuffled_tot = np.array(average_distances_all_shuffled_tot)
        average_overlap_all_shuffled_tot = np.array(average_overlap_all_shuffled_tot)
        average_angles_all_shuffled_tot = np.array(average_angles_all_shuffled_tot)
        average_correl_all_shuffled_tot = np.array(average_correl_all_shuffled_tot)

        #########################
        if nb_cells_ponderation:
            weight_matrix_average[0,reference_shape_order,:] = np.average(average_distances_all_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average[1,reference_shape_order,:] = np.average(average_overlap_all_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average[2,reference_shape_order,:] = np.average(average_angles_all_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average[3,reference_shape_order,:] = np.average(average_correl_all_tot, axis=0, weights=nb_cells_tot_weights)
            #
            weight_matrix_average_SHUFFLE[0,reference_shape_order,:] = np.average(average_distances_all_shuffled_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average_SHUFFLE[1,reference_shape_order,:] = np.average(average_overlap_all_shuffled_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average_SHUFFLE[2,reference_shape_order,:] = np.average(average_angles_all_shuffled_tot, axis=0, weights=nb_cells_tot_weights)
            weight_matrix_average_SHUFFLE[3,reference_shape_order,:] = np.average(average_correl_all_shuffled_tot, axis=0, weights=nb_cells_tot_weights)
        else:
            weight_matrix_average[0,reference_shape_order,:] = np.array(average_distances_all_tot.mean(axis=0)).copy()
            weight_matrix_average[1,reference_shape_order,:] = np.array(average_overlap_all_tot.mean(axis=0)).copy()
            weight_matrix_average[2,reference_shape_order,:] = np.array(average_angles_all_tot.mean(axis=0)).copy()
            weight_matrix_average[3,reference_shape_order,:] = np.array(average_correl_all_tot.mean(axis=0)).copy()
            #
            weight_matrix_average_SHUFFLE[0,reference_shape_order,:] = np.array(average_distances_all_tot.mean(axis=0)).copy()
            weight_matrix_average_SHUFFLE[1,reference_shape_order,:] = np.array(average_overlap_all_shuffled_tot.mean(axis=0)).copy()
            weight_matrix_average_SHUFFLE[2,reference_shape_order,:] = np.array(average_angles_all_shuffled_tot.mean(axis=0)).copy()
            weight_matrix_average_SHUFFLE[3,reference_shape_order,:] = np.array(average_correl_all_shuffled_tot.mean(axis=0)).copy()

        #print('weight_matrix_average[0,:,:]: ',weight_matrix_average[0,:,:])

    subplot_titles=[
        'Average Peak Remapping Distance',
        'Average Field Bins Remapping Overlap',
        'Average Peak Remapping Angle',
        'Average Fields Pearson Correlation',
    ]

    if plot_all_animals:
        for i, weights_all in enumerate(all_animal_weights_list):
            fig, ax = plt.subplots(1, 4, figsize=(16, 4))  # optional: specify figure size

            for k in range(4):
                weights = weights_all[k, :, :]

                # Plot matrix
                im = ax[k].imshow(weights, cmap='viridis')

                # Set string labels
                ax[k].set_xticks(np.arange(len(labels)))
                ax[k].set_yticks(np.arange(len(labels)))
                ax[k].set_xticklabels(labels)
                ax[k].set_yticklabels(labels)
                ax[k].set_title(subplot_titles[k])

                # Rotate the tick labels and set alignment
                plt.setp(ax[k].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

                # Add colorbar
                fig.colorbar(im, ax=ax[k])

            fig.suptitle(animal_names[i])  # Use suptitle for the whole figure
            plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave space for suptitle
            plt.show()

    #########################
    # Plot Population Average
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))  # optional: specify figure size
    for k in range(4):
        weights = weight_matrix_average[k, :, :]

        # Plot matrix
        im = ax[k].imshow(weights, cmap='viridis')

        # Set string labels
        ax[k].set_xticks(np.arange(len(labels)))
        ax[k].set_yticks(np.arange(len(labels)))
        ax[k].set_xticklabels(labels)
        ax[k].set_yticklabels(labels)
        ax[k].set_title(subplot_titles[k])

        # Rotate the tick labels and set alignment
        plt.setp(ax[k].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add colorbar
        fig.colorbar(im, ax=ax[k])

    fig.suptitle('Population Average')  # Use suptitle for the whole figure
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave space for suptitle
    plt.show()


    return all_animal_weights_list, weight_matrix_average, weight_matrix_average_SHUFFLE

###


############################################################################################################################################
############################################################################################################################################
############################################################################################################################################

#########
# UTILS #
#########

def weighted_std(values_original, weights_original, axis):
    values = values_original.copy()
    weights = weights_original.copy()
    average = np.average(values, axis=axis)
    #test = values-average
    #print("SHAPES")
    #print(values.shape, average.shape, test.shape)
    #test = test**2
    #print(test.shape)
    #print()
    variance = np.average((values-average)**2, axis=axis, weights=weights)
    #print('FUNC : average, variance')
    #print(average, values.mean(axis=axis))
    #print(np.sqrt(variance), values.std(axis=axis))
    #print()

    return np.sqrt(variance)

def polygon_centroid(x, y):

    A = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    Cx = (1/(6*A)) * np.sum((x[:-1] + x[1:]) * (x[:-1]*y[1:] - x[1:]*y[:-1]))
    Cy = (1/(6*A)) * np.sum((y[:-1] + y[1:]) * (x[:-1]*y[1:] - x[1:]*y[:-1]))
    return Cx, Cy

def get_root_dir(DATA_session_list):

    root_dir_list = []

    for i, DATA_session in enumerate(DATA_session_list):

        for k in DATA_session:
            if k.lower() in ['param', 'params']:
                param_key = k
                break

        root_dir = DATA_session[param_key]['root_dir']
        root_dir_list.append(root_dir)

    root_dir_unique = np.unique(root_dir_list)

    if len(root_dir_unique) != 1:

        raise ValueError(f"root_dir are not matching, all root_dir should be the same within a dataset: {root_dir_list}")
    
    else:

        return root_dir_unique[0]

def create_figs_dir(root_dir):

    save_dir = os.path.join(root_dir, 'figures')
    try:
        os.mkdir(save_dir)
    except:
        pass

    return save_dir
