import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.metrics.pairwise import euclidean_distances
from constrained_clustering import kmeans_constrained_single
from collections import OrderedDict



colors = [
    "red", "blue", "green", "orange", "purple", "pink", "brown", "yellow",
    "black", "gray", "cyan", "magenta", "lime", "teal", "navy",
    "maroon", "olive", "coral", "gold", "salmon", "violet", "indigo", "turquoise",
    "chocolate", "crimson", "khaki", "orchid", "plum", "tan", "beige", "azure",
    "ivory", "lavender", "mintcream", "oldlace", "seashell", "sienna", "slateblue", "tomato"
]


def matrix_representation(k, n, m):
    digits = []
    while k > 0:
        digits.append(k % m)
        k //= m
    l = digits + [0]*(n-len(digits))
    c = np.zeros((n, m))
    for i in range(len(l)):
        c[i][l[i]] = 1
    return c


def clustering_strategy(N):
    k = int(N/3) + (N % 3 >= 1)
    constraints = []
    if k > 0:
        constraints = [min(N, 2 + (N % 3 == 0))]
    if k > 1:
        constraints.append(3 - (N % 3) * (2 - N % 3))
        constraints += [3] * (k - 2)
    return k, constraints


def uniform_AP_placement(N, window):
    xmin, xmax, ymin, ymax = window

    return np.random.uniform(
        low=(xmin, ymin),
        high=(xmax, ymax),
        size=(N, 2)
    ) 

def periods_generator(horizon, time_step=1e-2, lambda_on=1e-5, lambda_off=5e-5):
    """
    To generate the activation and deactivation periods of APs for a given time horizon
    """
    initial_state = np.random.rand() > .5
    on_periods = []
    off_periods = []
    on = initial_state
    t = 0
    while t < horizon:
        period = time_step*np.random.geometric(on*lambda_on + (1-on)*lambda_off)
        period -= max((0, t + period - horizon))
        t += period
        if on:
            on_periods.append(period)
        else:
            off_periods.append(period)
        on = not on
    return on_periods, off_periods, initial_state


def activation_intervals_generator(horizon, time_step=1e-2, lambda_on=1e-5, lambda_off=5e-5):
    """To generate the activation intervals of any devices (STA or AP) following the Markov chain on/off model"""
    on_periods, off_periods, initial_state = periods_generator(horizon, 
                                                time_step=time_step, 
                                                lambda_on=lambda_on, 
                                                lambda_off=lambda_off)
    activation_intervals = []
    t = 0
    if off_periods:
        t = off_periods[0]*initial_state

    for p in range(len(on_periods)):
        activation_intervals.append([t, t + on_periods[p]])
        if len(off_periods):
            t += on_periods[p] + off_periods[min(p, len(off_periods)-1)]
        else:
            t += on_periods[p]

    return activation_intervals


def place_rectangle(side1, side2, a, b):
    """
    To place the operation regions of the STAs
    """
    side1 = min(side1, a)
    side2 = min(side2, b)
    x = np.random.uniform(0, a - side1)
    y = np.random.uniform(0, b - side2)
    return (x, y, side1, side2)


def update_closest_APs(stas, aps, t):
    """
    As the network is dynamic, the function updates the closest APs of the STAs
    It takes a list of objects from the STA class, and a list of AP objects from the AP class
    """
    closest_APs = np.zeros(len(stas))
    distances = euclidean_distances([sta.get_position(t) for sta in stas],
                                    [ap.position for ap in aps])
    closest_APs = np.argmin(distances, axis = 1)
    for i in range(len(stas)):
        stas[i].update_closest_AP(aps[closest_APs[i]])


def partitioning_APs(active_APs):
    """
    To partition given lists of (active) AP objects based on the clustering strategy
    """
    APs_coordinates = np.array([ap.position for ap in active_APs])
    number_of_clusters = clustering_strategy(len(active_APs))[0]
    constraints = clustering_strategy(len(active_APs))[1]
    clustering = kmeans_constrained_single(APs_coordinates,
                                     number_of_clusters,
                                     constraints)[0]
    APs_subsets = [[active_APs[i] for i in range(len(active_APs)) 
                    if clustering[i] == j] for j in range(number_of_clusters)]
    return APs_subsets


def partitioning_stas(stas, aps_subsets):
    """
    To apply the clustering rule relative to the STAs:
    A STA belongs to the cluster that contains the closest AP to it
    """
    STAs_subsets = [[] for _ in range(len(aps_subsets))]
    for sta in stas:
        for j in range(len(aps_subsets)):
            if sta.closest_AP in aps_subsets[j]:
                STAs_subsets[j].append(sta)
                break
    return STAs_subsets


def plot_network(stas, aps, t, xlim=200, ylim=200, figsize=(6.5, 6)):
    """
    Visualize the state of a WLAN at time t.
    """

    fig, ax = plt.subplots(figsize=figsize)

    X = np.array([ap.position for ap in aps if ap.is_active(t)])

    min_size, max_size = clustering_strategy(X.shape[0])
    clusters = kmeans_constrained_single(X, min_size, max_size)[0]

    vor = Voronoi(X)

    voronoi_plot_2d(
        vor,
        ax=ax,
        show_points=False,
        show_vertices=False,
        line_width=0.8
    )

    for i in range(len(clusters)):
        ax.scatter(
            X[clusters == i, 0],
            X[clusters == i, 1],
            color=colors[i % len(colors)],
            marker="X",
            s=40
        )
    
    active_stas = [sta for sta in stas if sta.is_active(t)]

    plotted_rect = False

    for sta in active_stas:

        plotted_rect = True
        pos = sta.get_position(t)
        ax.scatter(
            pos[0],
            pos[1],
            c='blue',
            s=5,
            label=f'STA {sta.sta_id}' if t == 0 else ""
        )
        

        if sta.get_current_ap(t):
            plt.plot([pos[0], sta.get_current_ap(t).position[0]], 
                     [pos[1], sta.get_current_ap(t).position[1]], 
                     color = 'black', alpha = .9)

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.set_title(f"Network at time {t:.2f}s")

    return len(active_stas), 


def plot_network(stas, aps, t, xlim=50, ylim=50, figsize=(6.5, 6)):
    """
    Visualize the state of a WLAN at time t.
    """

    fig, ax = plt.subplots(figsize=figsize)

    active_aps = [ap for ap in aps if ap.is_active(t)]

    X = np.array([ap.position for ap in active_aps])
    
    clusters = np.zeros(len(active_aps))
    for i in range(len(active_aps)):
        k = 0
        k = len([j for j in active_aps[i].cluster_membership_history if j <= int(t/.01)]) - 1
        clusters[i] = active_aps[i].cluster_membership_history[k]

    vor = Voronoi(X)

    voronoi_plot_2d(
        vor,
        ax=ax,
        show_points=False,
        show_vertices=False,
        line_width=0.8
    )

    for i in range(len(clusters)):
        ax.scatter(
            X[clusters == i, 0],
            X[clusters == i, 1],
            color=colors[i % len(colors)],
            marker="X",
            s=40,
            zorder = 2
        )
    
    active_stas = [sta for sta in stas if sta.is_active(t)]

    plotted_rect = False

    for sta in active_stas:

        plotted_rect = True
        pos = sta.get_position(t)
        ax.scatter(
            pos[0],
            pos[1],
            c='blue',
            s=5,
            label=f'STA {sta.sta_id}' if t == 0 else ""
        )
        
        if sta.get_current_ap(t):
            plt.plot([pos[0], sta.get_current_ap(t).position[0]], 
                     [pos[1], sta.get_current_ap(t).position[1]], 
                     color = 'black', alpha = .9)

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.set_title(f"Network at time {t:.2f}s")


def basic_association_decision(stas, aps, t):
    closest_APs = np.zeros(len(stas))
    distances = euclidean_distances([sta.get_position(t) for sta in stas],
                                    [ap.position for ap in aps])
    closest_APs = np.argmin(distances, axis = 1)
    for i in range(len(stas)):
        stas[i].assign_to_ap(aps[closest_APs[i]], t)


def average_parameters(parameter_sets, weights=None):
    """
    Compute the weighted average of multiple network parameter sets.

    Parameters
    ----------
    parameter_sets : sequence of mappings
        PyTorch state dictionaries, typically returned by
        ``network.get_parameters()`` or ``network.state_dict()``.

    weights : sequence of float, optional
        Weight assigned to each parameter set. The weights are normalized
        automatically. Uniform weights are used when omitted.

    Returns
    -------
    OrderedDict
        The weighted-average parameters.
    """
    parameter_sets = list(parameter_sets)

    if not parameter_sets:
        raise ValueError("At least one parameter set must be provided.")

    if weights is None:
        weights = torch.ones(len(parameter_sets), dtype=torch.float64)
    else:
        weights = torch.as_tensor(weights, dtype=torch.float64)

    if len(weights) != len(parameter_sets):
        raise ValueError(
            "The number of weights must match the number of parameter sets."
        )

    if not torch.isfinite(weights).all():
        raise ValueError("All weights must be finite.")

    if torch.any(weights < 0):
        raise ValueError("Weights must be non-negative.")

    if weights.sum() == 0:
        raise ValueError("The sum of the weights must be positive.")

    weights /= weights.sum()

    reference_keys = list(parameter_sets[0].keys())

    for parameters in parameter_sets[1:]:
        if list(parameters.keys()) != reference_keys:
            raise ValueError(
                "All parameter sets must have the same keys and architecture."
            )

    averaged_parameters = OrderedDict()

    for name in reference_keys:
        reference = parameter_sets[0][name]

        if reference.is_floating_point() or reference.is_complex():
            averaged_parameters[name] = sum(
                weight.to(device=parameters[name].device)
                * parameters[name].detach()
                for weight, parameters in zip(weights, parameter_sets)
            )
        else:
            # Preserve non-floating entries, such as integer counters.
            averaged_parameters[name] = reference.detach().clone()

    return averaged_parameters