import copy
from utils import average_parameters
from DQLMultiMDP import DQN
import numpy as np
from utils import basic_association_decision
import random
from tqdm import trange

class QDBMS:
    def __init__(self, N, M):
        self.N = N #maximum number of STAs
        self.M = M #maximum number of APs
        self.QDB = {}
        for n in range(2, N+1):
            for m in range(2, M+1):
                # in the beginning, the QDB is initialized with random parameters
                epsilon_start = 1
                parameters = DQN(state_dim = n*m + n + m, action_dim = m*n).get_parameters(), epsilon_start
                associated_value_1 = 0
                associated_value_2 = 0
                mean_cumul_reward = 0
                max_cumul_reward = 0
                initial_rewards = 900
                min_cumul_reward = 0
                stats = [mean_cumul_reward,
                         max_cumul_reward,
                         initial_rewards,
                         min_cumul_reward]
                
                self.QDB[(n, m)] = [parameters, 
                                    associated_value_1, 
                                    associated_value_2,
                                    stats] 

    def request_model(self, MDP_pair):
        return copy.deepcopy(self.QDB[MDP_pair])
    
    def request_value_strategy1(self, MDP_pair):
        return self.QDB[MDP_pair][1]
    
    def request_value_strategy2(self, MDP_pair):
        return self.QDB[MDP_pair][2]
    
    def upload_strategy_1(self, MDP_pair, local_update):
        global_associated_value = self.QDB[MDP_pair][1]
        local_associated_value = local_update[1]
        if local_associated_value - global_associated_value >= 0:
            self.QDB[MDP_pair] = copy.deepcopy(local_update)
    
    def upload_strategy_2(self, MDP_pair, local_update):
        global_associated_value = self.QDB[MDP_pair][2]
        local_associated_value = local_update[2]
        if local_associated_value - global_associated_value >= 0:
            self.QDB[MDP_pair] = copy.deepcopy(local_update)
    
    # Baselines
    def upload_selection_without_checking(self, MDP_pair, local_update):
        """
        Direct replacement of the global parameters by the uploaded ones
        """
        self.QDB[MDP_pair] = copy.deepcopy(local_update)

    def upload_strategy_1_avg(self, MDP_pair, local_update):
        """
        Average the local updates with the global ones under strategy 1
        """
        global_associated_value = self.QDB[MDP_pair][1]
        local_associated_value = local_update[1]
        if local_associated_value - global_associated_value >= 0:
            avg_parameters = average_parameters([local_update[0][0], self.QDB[MDP_pair][0][0]]), np.mean([local_update[0][1], self.QDB[MDP_pair][0][1]])
            avg_associated_value_1 = np.mean([local_update[1], self.QDB[MDP_pair][1]])
            avg_associated_value_2 = np.mean([local_update[2], self.QDB[MDP_pair][2]])
            avg_stats = np.mean([local_update[3], self.QDB[MDP_pair][3]], axis = 0)
            self.QDB[MDP_pair] = copy.deepcopy([avg_parameters, 
                                                avg_associated_value_1, 
                                                avg_associated_value_2, 
                                                avg_stats])

    def upload_strategy_2_avg(self, MDP_pair, local_update):
        """
        Average the local updates with the global ones under strategy 2
        """
        global_associated_value = self.QDB[MDP_pair][2]
        local_associated_value = local_update[2]
        if local_associated_value - global_associated_value >= 0:
            print("averaging...")
            avg_parameters = average_parameters([local_update[0][0], self.QDB[MDP_pair][0][0]]), np.mean([local_update[0][1], self.QDB[MDP_pair][0][1]])
            avg_associated_value_1 = np.mean([local_update[1], self.QDB[MDP_pair][1]])
            avg_associated_value_2 = np.mean([local_update[2], self.QDB[MDP_pair][2]])
            avg_stats = np.mean([local_update[3], self.QDB[MDP_pair][3]], axis = 0)
            self.QDB[MDP_pair] = copy.deepcopy([avg_parameters, 
                                                avg_associated_value_1, 
                                                avg_associated_value_2, 
                                                avg_stats])
            
    def upload_strategy_1_avg_no_check(self, MDP_pair, local_update):
        """
        Averaging under strategy 1 without performing quality check
        """
        avg_parameters = average_parameters([local_update[0][0], self.QDB[MDP_pair][0][0]]), np.mean([local_update[0][1], self.QDB[MDP_pair][0][1]])
        avg_associated_value_1 = np.mean([local_update[1], self.QDB[MDP_pair][1]])
        avg_associated_value_2 = np.mean([local_update[2], self.QDB[MDP_pair][2]])
        avg_stats = np.mean([local_update[3], self.QDB[MDP_pair][3]], axis = 0)
        self.QDB[MDP_pair] = copy.deepcopy([avg_parameters, 
                                            avg_associated_value_1, 
                                            avg_associated_value_2, 
                                            avg_stats])

    def upload_strategy_2_avg_no_check(self, MDP_pair, local_update):
        """
        Averaging under strategy 1 without performing quality check
        """
        avg_parameters = average_parameters([local_update[0][0], self.QDB[MDP_pair][0][0]]), np.mean([local_update[0][1], self.QDB[MDP_pair][0][1]])
        avg_associated_value_1 = np.mean([local_update[1], self.QDB[MDP_pair][1]])
        avg_associated_value_2 = np.mean([local_update[2], self.QDB[MDP_pair][2]])
        avg_stats = np.mean([local_update[3], self.QDB[MDP_pair][3]], axis = 0)
        self.QDB[MDP_pair] = copy.deepcopy([avg_parameters, 
                                            avg_associated_value_1, 
                                            avg_associated_value_2, 
                                            avg_stats])
        

def simulate_strategy_1(scenario, threshold, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])
    
    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        
        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
        
        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy1(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_1(global_associated_value, threshold):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_1(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_strategy_2(scenario, threshold, omega=0, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])

    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        active_STAs = [sta for sta in STAs if sta.is_active(t)]
        active_APs = [ap for ap in APs if ap.is_active(t)]

        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
            # if subcontrollers_agents[c].upload_instant == t:
            #     global_associated_value = QDBMS_test.request_value_strategy2(subcontrollers_agents[c].MDP_class)

        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy2(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_2(global_associated_value, threshold, omega=omega):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_2(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_raw_collaboration_scheme(scenario, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])
    
    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        
        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
        
        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy1(pair)
            for c in candidate_subcontrollers:
                local_update = subcontrollers_agents[c].get_local_update()
                uploads[pair].append(local_update)
                overhead += 1
                number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_selection_without_checking(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_strategy_1_averaging(scenario, threshold, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])
    
    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        
        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
        
        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy1(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_1(global_associated_value, threshold):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_1_avg(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_strategy_2_averaging(scenario, threshold, omega=0, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])

    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        active_STAs = [sta for sta in STAs if sta.is_active(t)]
        active_APs = [ap for ap in APs if ap.is_active(t)]

        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
            # if subcontrollers_agents[c].upload_instant == t:
            #     global_associated_value = QDBMS_test.request_value_strategy2(subcontrollers_agents[c].MDP_class)

        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy2(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_2(global_associated_value, threshold, omega=omega):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_2_avg(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_strategy_1_averaging_no_check(scenario, threshold, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])
    
    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        
        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
        
        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy1(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_1(global_associated_value, threshold):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_1_avg_no_check(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_strategy_2_averaging_no_check(scenario, threshold, omega=0, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])
    Free_STAs = copy.deepcopy(scenario["Free_STAs"])
    subcontrollers_agents = copy.deepcopy(scenario["subcontrollers_agents"])
    Clusters = copy.deepcopy(scenario["Clusters"])
    controller_capacity = scenario["simulation_params"]["controller_capacity"]
    QDBMS_test = QDBMS(controller_capacity[0], controller_capacity[1])

    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    overhead = 0

    number_transitions = {}
    for h in Clusters:
        number_transitions[h] = {}
        for i in Clusters[h]:
            number_transitions[h][i] = {}
            number_transitions[h][i]["all_transitions"] = len(Clusters[h][i])
            number_transitions[h][i]["manageable_transitions"] = len([j for j in Clusters[h][i] 
                                                        if 2 <= len(Clusters[h][i][j][0]) <= controller_capacity[0]])
            number_transitions[h][i]["tracked_manageable_transitions"] = 0
            number_transitions[h][i]["uploads"] = 0

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        active_STAs = [sta for sta in STAs if sta.is_active(t)]
        active_APs = [ap for ap in APs if ap.is_active(t)]

        for (sta_id, ap_id) in Free_STAs[t]:
            STAs_dict[sta_id].assign_to_ap(APs_dict[ap_id], t)

        Subcontrollers = []

        for dm in decision_times_dict[t]:
            if len(dm) == 3:
                Subcontrollers.append(dm)

        random.shuffle(Subcontrollers)

        # Download
        for c in Subcontrollers:
            if subcontrollers_agents[c].first_decision_time == t:
                global_update = QDBMS_test.request_model(subcontrollers_agents[c].MDP_class)
                subcontrollers_agents[c].initialize(global_update, STAs_dict, APs_dict)
            subcontrollers_agents[c].interact(t)
            # if subcontrollers_agents[c].upload_instant == t:
            #     global_associated_value = QDBMS_test.request_value_strategy2(subcontrollers_agents[c].MDP_class)

        # Upload
        uploading_subcontrollers = [c for c in Subcontrollers if subcontrollers_agents[c].upload_instant == t] ################# that's it
        MDP_classes_upload = [subcontrollers_agents[c].MDP_class for c in uploading_subcontrollers]
        uploads = {}
        for pair in MDP_classes_upload:
            uploads[pair] = []
            candidate_subcontrollers = [c for c in uploading_subcontrollers if subcontrollers_agents[c].MDP_class == pair]
            # the global associated value that the sub-controllers get, because they are asynchronous
            global_associated_value = QDBMS_test.request_value_strategy2(pair)
            for c in candidate_subcontrollers:
                if subcontrollers_agents[c].upload_condition_strategy_2(global_associated_value, threshold, omega=omega):
                    local_update = subcontrollers_agents[c].get_local_update()
                    uploads[pair].append(local_update)
                    overhead += 1
                    number_transitions[c[0]][c[1]]["uploads"] += 1
                number_transitions[c[0]][c[1]]["tracked_manageable_transitions"] += 1
        for pair in MDP_classes_upload:
            for upload in uploads[pair]:
                QDBMS_test.upload_strategy_2_avg_no_check(pair, upload)

    # compute the instability metric
    best_rewards = {}
    worst_rewards = {}
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            if not subcontrollers_agents[a].MDP_class in best_rewards:
                best_rewards[subcontrollers_agents[a].MDP_class] = -np.inf
                worst_rewards[subcontrollers_agents[a].MDP_class] = np.inf
            best_rewards[subcontrollers_agents[a].MDP_class] = max(best_rewards[subcontrollers_agents[a].MDP_class],
                                                            max(subcontrollers_agents[a].cumulative_rewards_history))
            worst_rewards[subcontrollers_agents[a].MDP_class] = min(worst_rewards[subcontrollers_agents[a].MDP_class],
                                                            min(subcontrollers_agents[a].cumulative_rewards_history))
    
    instabilities = []
    for a in subcontrollers_agents:
        if subcontrollers_agents[a].cumulative_rewards_history:
            mx = best_rewards[subcontrollers_agents[a].MDP_class]
            mn = worst_rewards[subcontrollers_agents[a].MDP_class]
            if mx > mn:
                GSCR = (np.array(subcontrollers_agents[a].cumulative_rewards_history) - mn)/(mx - mn)
            else:
                GSCR = np.zeros(len(subcontrollers_agents[a].cumulative_rewards_history))
                # print("Warning")
            instabilities.append(np.mean(np.exp(-.8*GSCR)))

    return overhead, np.mean(instabilities), number_transitions, STAs, APs


def simulate_max_RSSI_association(scenario, horizon=-1):
    STAs = copy.deepcopy(scenario["STAs"])
    APs = copy.deepcopy(scenario["APs"])
    decision_times_dict = copy.deepcopy(scenario["decision_times_dict"])

    ordered_decision_times = sorted(list(decision_times_dict.keys()))[:horizon]
    STAs_dict = dict()
    APs_dict = dict()
    for sta in STAs:
        STAs_dict[sta.sta_id] = sta
    for ap in APs:
        APs_dict[ap.ap_id] = ap

    t = 0
    basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    for k in trange(len(ordered_decision_times)):
        t = ordered_decision_times[k]
        basic_association_decision([sta for sta in STAs if sta.is_active(t)],
                            [ap for ap in APs if ap.is_active(t)], t)

    return STAs, APs