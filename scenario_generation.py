from pathlib import Path
import time
import pickle
import numpy as np
from tqdm import trange
from sklearn.metrics.pairwise import euclidean_distances

from utils import uniform_AP_placement, activation_intervals_generator, update_closest_APs, partitioning_APs, partitioning_stas
from nodes import STA, AP

from DQLMultiMDP import DQL_MultiMDP_Agent


def scenario_initialization(simulation_params, 
                            AP_placement_function=uniform_AP_placement, 
                            mobility_func_params=(np.inf, -np.inf)):
    """
    This functions defines the STA and AP objects of the simulated WLAM given the corresponding parameters
    """
    N_STAs = simulation_params["N_STAs"]
    N_APs = simulation_params["N_APs"]
    AP_lambda_on = simulation_params["AP_lambda_on"]
    AP_lambda_off = simulation_params["AP_lambda_off"]
    STA_lambda_on = simulation_params["STA_lambda_on"]
    STA_lambda_off = simulation_params["STA_lambda_off"]
    mobility_lambda = simulation_params["mobility_lambda"]
    delta = simulation_params["delta"]
    simulation_time_horizon = simulation_params["simulation_time_horizon"]
    area_sides = simulation_params["area_sides"]

    time_step = simulation_params["time_step"]

    ap_base_params = simulation_params["ap_base_params"]
    sta_base_params = simulation_params["sta_base_params"]

    channel_freqs = simulation_params["channel_freqs"]

    initial_number_of_STAs = N_STAs
    
    APs = []
    STAs = []

    AP_positions = AP_placement_function(N_APs, (0, area_sides[0], 0, area_sides[1]))

    print("Generating APs")
    for i in trange(N_APs):
        activation_durations = activation_intervals_generator(
            simulation_time_horizon,
            time_step,
            AP_lambda_on, 
            AP_lambda_off, 
            )
    
        APs.append(
            AP(i,
            AP_positions[i],
            activation_durations,
            channel_freqs[np.random.choice(list(channel_freqs.keys()))],
            ap_base_params['bandwidth'],
            ap_base_params['tx_power'],
            ap_base_params['psd_noise'],
            ap_base_params['shadowing_loss'],
            ap_base_params['breakpoint_dist']
            )
        )

    ########################
    print("Generating STAs")
    STAs_activation_intervals = [
        activation_intervals_generator(simulation_time_horizon,
                                       time_step=time_step,
                                       lambda_on=STA_lambda_on,
                                       lambda_off=STA_lambda_off) for i in range(N_STAs)]

    sta_id = 0
    for k in trange(len(STAs_activation_intervals)):
        activation_intervals = STAs_activation_intervals[k]
        for interval in activation_intervals:
            STAs.append(
                STA(
                    sta_id = sta_id,
                    arrival_time = interval[0],
                    sojourn_period = interval[1] - interval[0],
                    area = (0, simulation_params['area_sides'][0], 0, simulation_params['area_sides'][1]),
                    data_rates = sta_base_params['data_rates'],
                    time_step = time_step,
                    mobility_lambda = mobility_lambda,
                    delta = .01,
                    mobility_func_params=mobility_func_params
                )
            )
            sta_id += 1

    return STAs, APs


def scenario_generation(STAs, APs, simulation_params):
    """
    To identify the decision times of sub-controllers
    The function also traces the trajectory of the STAs
    """
    
    time_step = simulation_params["time_step"]
    simulation_time_horizon = simulation_params["simulation_time_horizon"]
    controller_capacity = simulation_params["controller_capacity"]

    D = {} # characterization of the subcontrollers
    Clusters = {} # a binding between the decision makers and the STAs and APs they manage
    Free_STAs = {}  # to track the STAs that are not under the control of a sub-controller
                    # the dictionary shows the binding between the STAs and their closest APs

    print("Scenario generation")
    # Indentify the instants of the changes in the set of APs
    Y = np.unique(np.concatenate([np.ravel(ap.activation_durations) for ap in APs]))
    Y = list(set(Y))
    Y.sort()

    h = -1
    for p in trange(int(simulation_time_horizon/time_step)):
        t = p*time_step
        if p == int(Y[h+1]/time_step):
            h += 1
            D[h] = {}
            Clusters[h] = {}

            active_APs = [ap for ap in APs if ap.is_active(Y[h])]
            APs_subsets = partitioning_APs(active_APs)
            number_of_clusters = len(APs_subsets)
            
            last_transition_instant_index = [-1]*number_of_clusters

            for i in range(number_of_clusters):
                D[h][i] = {}
                Clusters[h][i] = {}
                for ap in APs_subsets[i]: 
                    ap.cluster_membership_history[p] = i
            
        active_STAs = [sta for sta in STAs if sta.is_active(t)]
        update_closest_APs(active_STAs, active_APs, t)
        STAs_subsets = partitioning_stas(active_STAs, APs_subsets) 

        Free_STAs[t] = []

        # identify next response times
        for i in range(number_of_clusters):
            
            n = len(STAs_subsets[i])
            m = len(APs_subsets[i])
            
            if last_transition_instant_index[i] == -1:
                last_transition_instant_index[i] = 0
                STAs_subset_ids = [sta.sta_id for sta in STAs_subsets[i]]
                APs_subset_ids = [ap.ap_id for ap in APs_subsets[i]]
                Clusters[h][i][0] = [STAs_subset_ids, APs_subset_ids]
                if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                    D[h][i][last_transition_instant_index[i]] = [(n, m), t]
                else:
                    Free_STAs[t] = [(sta.sta_id, sta.closest_AP.ap_id) for sta in STAs_subsets[i]]
                    
            # detect MDP class transitions
            if n != len(Clusters[h][i][last_transition_instant_index[i]][0]):
                last_transition_instant_index[i] += 1 
                STAs_subset_ids = [sta.sta_id for sta in STAs_subsets[i]]
                APs_subset_ids = [ap.ap_id for ap in APs_subsets[i]]
                Clusters[h][i][last_transition_instant_index[i]] = [STAs_subset_ids, APs_subset_ids]
                if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                    D[h][i][last_transition_instant_index[i]] = [(n, m), t]
                else:
                    Free_STAs[t] = [(sta.sta_id, sta.closest_AP.ap_id) for sta in STAs_subsets[i]]

            # RL interaction instant        
            if 2 <= n <= controller_capacity[0] and 2 <= m <= controller_capacity[1]:
                D[h][i][last_transition_instant_index[i]].append(t)
        
        # move the active STAs
        # for sta in active_STAs:
        #     sta.move(t)
            
    return D, Clusters, Free_STAs, Y


def decision_times(STAs, APs, simulation_params):
    D, Clusters, Free_STAs, Y = scenario_generation(STAs, APs, simulation_params)
        
    subcontrollers_decision_times = []
    subcontrollers_agents = {}

    print("Sub-controllers decision times")
    for h in trange(len(D)):
        for i in D[h].keys():
            for j in D[h][i].keys():
                if len(D[h][i][j]) > 2:
                    subcontrollers_decision_times += [[t, (h, i, j)] for t in D[h][i][j][2:]]
                    subcontrollers_agents[(h, i, j)] = DQL_MultiMDP_Agent(
                        identifier = (h, i, j),
                        first_decision_time = D[h][i][j][2],
                        upload_instant = D[h][i][j][-1],
                        controlled_stas = Clusters[h][i][j][0],
                        controlled_aps = Clusters[h][i][j][1],
                        n_interactions = len(D[h][i][j][2:]),
                        episode_length = 100
                        )
            
    decision_times_dict = dict()
    for t, (h, i, j) in subcontrollers_decision_times:
        if t not in decision_times_dict:
            decision_times_dict[t] = []
        decision_times_dict[t].append((h, i, j))

    return decision_times_dict, Clusters, subcontrollers_agents, Free_STAs, simulation_params


def generate_and_save_scenario(simulation_params, 
                               AP_placement_function=uniform_AP_placement,
                               mobility_func_params=(np.inf, -np.inf)):
    """
    Runs decision_times(STAs, APs) and stores its outputs
    in the 'scenarios' folder.
    """
    STAs, APs = scenario_initialization(simulation_params, 
                                        AP_placement_function=AP_placement_function,
                                        mobility_func_params=mobility_func_params)

    (
        decision_times_dict,
        Clusters,
        subcontrollers_agents,
        Free_STAs,
        simulation_params
    ) = decision_times(STAs, APs, simulation_params)

    scenario = {
        "STAs": STAs,
        "APs": APs,
        "decision_times_dict": decision_times_dict,
        "Clusters": Clusters,
        "subcontrollers_agents": subcontrollers_agents,
        "Free_STAs": Free_STAs,
        "simulation_params": simulation_params
    }

    scenarios_folder = Path.cwd() / "scenarios"
    scenarios_folder.mkdir(parents=True, exist_ok=True)

    filename = time.strftime("scenario_%Y-%m-%d_%H-%M.pkl")
    filepath = scenarios_folder / filename

    with filepath.open("wb") as f:
        pickle.dump(scenario, f)

    return scenario


def load_scenario(filename="scenario.pkl"):
    """
    Loads the stored scenario and returns the same elements as decision_times(...).
    """
    with open(filename, "rb") as f:
        scenario = pickle.load(f)

    return scenario


def basic_association_decision(stas, aps, t):
    closest_APs = np.zeros(len(stas))
    distances = euclidean_distances([sta.get_position(t) for sta in stas],
                                    [ap.position for ap in aps])
    closest_APs = np.argmin(distances, axis = 1)
    for i in range(len(stas)):
        stas[i].assign_to_ap(aps[closest_APs[i]], t)