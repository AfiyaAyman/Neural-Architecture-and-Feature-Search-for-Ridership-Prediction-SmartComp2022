import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter


def plot_mse(df, route, direction):
    score = list(df.MAX_Occu_MSE)

    index_min = score.index(min(score))
    index_max = score.index(max(score))
    mark_min_max = [score.index(min(score))]
    mark_min_max.append(score.index(max(score)))
    print(df.Tweaked_HP[index_max])

    plt.plot(df.Iteration, df.MAX_Occu_MSE)
    plt.plot(df.Iteration, df.MAX_Occu_MSE, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
             label="min")
    plt.plot(df.Iteration, df.MAX_Occu_MSE, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
             label="max")
    plt.legend()
    plt.title(
        f'Route {route} - {direction} Trips\nMin MSE {round(min(score),4)} at {index_min} and max {round(max(score),4)} at {index_max} iteration',
        size=25)
    plt.xlabel('Iterations', size=20)
    plt.ylabel('MAX Occupancy MSE', size=20)
    fig = plt.gcf()
    # fig.set_size_inches(20, 10)
    plt.show()

def plot_hyperparameter(df):
    score = list(df.MAX_Occu_MSE)
    print(min(score))
    print(df.MAX_Occu_MSE.describe())

    Tweaked_HP = []
    Diff_Mean = {}
    iter_count = {}
    activation_val_tanh=[]
    activation_val_relu = []
    iter_relu = []
    iter_tanh = []
    for s in range(len(score)):
        # if score[s]>4.25:
        # print(df.Tweaked_HP[s],type(df.Tweaked_HP[s]))
        hp = df.Tweaked_HP[s]
        hp = hp.replace("['", '')
        hp = hp.replace("']", '')
        # print(hp)
        # exit(0)
        Tweaked_HP.append(hp)
        if hp not in Diff_Mean.keys():
            tmp = []
            iter = []
            Diff_Mean.update({hp: tmp})
            iter_count.update({hp: iter})
        else:
            tmp = Diff_Mean[hp]

            tmp.append(score[s] - score[s - 1])
            iter = iter_count[hp]
            iter.append(df.Iteration[s])

            Diff_Mean.update({hp: tmp})
            iter_count.update({hp: iter})
            if hp == 'activation':
                if df.Activation[s]=='relu':
                    # tmp_activ = activation_val_relu[df.Activation[s]]
                    # tmp_activ.append((score[s] - score[s - 1]))
                    # activation_val_relu.update({df.Activation[s]:tmp_activ})
                    iter_relu.append(df.Iteration[s])
                    activation_val_relu.append((score[s] - score[s - 1]))
                if df.Activation[s]=='tanh':
                    # tmp_activ = activation_val_tanh[df.Activation[s]]
                    # tmp_activ.append((score[s] - score[s - 1]))
                    # activation_val_tanh.update({df.Activation[s]:tmp_activ})
                    iter_tanh.append(df.Iteration[s])
                    activation_val_tanh.append((score[s] - score[s - 1]))

    # print(activation_val)
    # print(len(activation_val['activation']),len(Diff_Mean['activation']))
    # print(Counter(Tweaked_HP))
    sorted_counter = dict(Counter(Tweaked_HP))
    # print(type(sorted_counter))
    # print(sorted_counter)
    # print(Counter(Tweaked_HP)[0])
    for k, v in sorted_counter.items():
        print(f'{k} : {v}')
    print(sum(sorted_counter.values()))

    for k, v in Diff_Mean.items():
        print(f'{k}:{v[:5]}')


    print(len(activation_val_tanh),len(activation_val_relu))
    hp = 'FF_units'
    print(sum(Diff_Mean[hp]))
    hp = 'hidden_layers_FF'
    print(sum(Diff_Mean[hp]))
    hp = 'learning_rate'
    print(sum(Diff_Mean[hp]))
    # hp = 'activation'
    # print(sum(Diff_Mean[hp]))

    fig, ax = plt.subplots(7)
    hp = 'FF_units'
    ax[0].plot(iter_count[hp], Diff_Mean[hp])
    # ax[0].set_title(f'{hp}')
    ax[0].set(ylabel=f'{hp}')
    hp = 'hidden_layers_FF'
    ax[1].plot(iter_count[hp], Diff_Mean[hp])
    # ax[1].set_title(f'{hp}')
    ax[1].set(ylabel=f'FF_Layers')
    hp = 'recurrent_units'
    ax[2].plot(iter_count[hp], Diff_Mean[hp])
    # ax[2].set_title(f'{hp}')
    ax[2].set(ylabel=f'{hp}')
    hp = 'hidden_layers_Recurrent'
    ax[3].plot(iter_count[hp], Diff_Mean[hp])
    # ax[3].set_title(f'{hp}')
    ax[3].set(ylabel=f'Recurrent_layers')
    hp = 'combined_layer_units'
    ax[4].plot(iter_count[hp], Diff_Mean[hp])
    # ax[4].set_title(f'{hp}')
    ax[4].set(ylabel=f'{hp}')
    hp = 'combined_layer'
    ax[5].plot(iter_count[hp], Diff_Mean[hp])
    # ax[5].set_title(f'{hp}')
    ax[5].set(ylabel=f'{hp}')
    hp = 'learning_rate'
    ax[6].plot(iter_count[hp], Diff_Mean[hp])
    # ax[4].set_title(f'{hp}')
    ax[6].set(ylabel=f'{hp}')

    # plt.plot(Diff_Mean[hp])
    plt.ylabel(f'{hp}')
    # plt.title(f'{hp}')
    plt.grid()
    plt.show()

    '''
    fig, ax = plt.subplots(1)
    hp = 'learning_rate'
    ax[0].plot(iter_count[hp], Diff_Mean[hp])
    # ax[4].set_title(f'{hp}')
    ax[0].set(ylabel=f'{hp}')
    hp = 'activation'
    ax[1].plot(iter_count[hp], Diff_Mean[hp])
    ax[1].plot(iter_relu,activation_val_relu,'*',label='relu')
    ax[1].plot(iter_tanh,activation_val_tanh, 'o',label='tanh')

    ax[1].set(ylabel=f'{hp}')
    plt.ylabel(f'{hp}')
    plt.legend()
    # plt.title(f'{hp}')
    plt.grid()
    plt.show()
    '''

    # activation = df[df.Tweaked_HP == "['activation']"].reset_index()
    # print(activation)
    # plt.plot(activation.Iteration,activation.MAX_Occu_MSE)
    # plt.title('activation changes')
    # plt.ylabel('MSE for MAX Occupancy')
    # plt.show()
    # exit(0)


def plot_mse_atswitch(df,route,Direction):

    fig, ax = plt.subplots(3)

    hp = 'RMSE - ALL'
    ax[0].plot(df.Iteration, df.NAS_SCORE)
    score = list(df.NAS_SCORE)

    ax[0].plot(df.Iteration, df.NAS_SCORE, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
             label="min")
    ax[0].plot(df.Iteration, df.NAS_SCORE, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
             label="max")
    ax[0].set(ylabel=f'{hp}')
    ax[0].grid()
    hp = 'RMSE - Accepted'
    ax[1].plot(df.Iteration, df.Prev_Solution)
    score = list(df.Prev_Solution)
    ax[1].plot(df.Iteration, df.Prev_Solution, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
             label="min")
    ax[1].plot(df.Iteration, df.Prev_Solution, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
             label="max")
    ax[1].set(ylabel=f'{hp}')
    ax[1].grid()
    hp = 'Model_Complexity'
    ax[2].plot(df.Iteration,df.Total_Trainable_param)
    score = list(df.MAX_Occu_MSE)
    # ax[2].plot(df.Iteration,df.Total_Trainable_param, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
    #          label="min")
    # ax[2].plot(df.Iteration,df.Total_Trainable_param, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
    #          label="max")
    ax[2].set(ylabel=f'{hp}')
    ax[2].set(xlabel=f'{route}-{Direction}')
    ax[2].grid()

    plt.show()

Routes = [4,1,9,2,7]
# Routes = [4,1]
Iterations = {'1-I': 1440,
              '1-O': 1680,
              '2-I': 1000,
              '2-O': 1660,
              '4-I': 860,
              '4-O': 860,
              '7-I': 2260,
              '7-O': 2400,
              '9-I': 580,
              '9-O': 100,}
Directions = ['Inbound', 'Outbound']


'''
USABLE: 9-I => 280, 9-O => 280, 4-I, 4-O
'''
# Routes = [4,4,9,9]
# Directions = ['Inbound','Outbound','Inbound','Outbound']
# Iterations = {'4-I':120,
#               '4-O':200,
#               '9-I':300,
#               '9-O':40}
#               # '33-O':100}
#
# Path = f'Results/NEW/'
# iteration = 340
# df = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv',nrows = 220)
# route = 'NAS'
# Direction = "ALL_TASKS"
# plot_mse_atswitch(df, route, Direction)
# print(min(list(df.NAS_SCORE)))
# RMSE = list(df.NAS_SCORE)
# Best_Index = RMSE.index(min(RMSE))
# print(df.Iteration[Best_Index])
#
# exit(0)

for route in Routes:
    for Direction in Directions:
        i = Routes.index(route)
        iteration = Iterations[f'{route}-{Direction[:1]}']
        Path = f'Results/NEW/'
        # df = pd.read_csv(f'{Path}SCRATCH/SCRATCH_{Direction}_Route_{route}_{iteration}.csv')
        df = pd.read_csv(f'{Path}{Direction}_Route_{route}_{iteration}.csv')
        # df = pd.read_csv(f'{Path}Initial/{Direction}_Route_{route}_{iteration}.csv')

        # iteration = 260
        # df = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv')

        # RMSE = list(df.NAS_SCORE)
        # Best_Index = RMSE.index(min(RMSE))
        # # print(min(RMSE))
        # # print(f'Group = {group_no} - Best at {Best_Index}')
        # arch_loss = df[df.Iteration == Best_Index].reset_index()
        #
        # import ast
        #
        # Neurons_FF = arch_loss.Neurons_FF[0][1:-1]
        # Neurons_FF = ast.literal_eval(Neurons_FF)
        #
        # Neurons_RNN = arch_loss.Neurons_RNN[0][1:-1]
        # Neurons_RNN = ast.literal_eval(Neurons_RNN)
        #
        # Neurons_Combined = arch_loss.Neurons_Combined[0][1:-1]
        # Neurons_Combined = ast.literal_eval(Neurons_Combined)
        #
        # START_ARCHITECTURE = {'FF_units': Neurons_FF,
        #                       'recurrent_units': Neurons_RNN,
        #                       'combined_layer_units': Neurons_Combined,
        #                       'hidden_layers_FF': arch_loss.HiddenLayers_FF[0],
        #                       'hidden_layers_Recurrent': arch_loss.HiddenLayers_RNN[0],
        #                       'combined_layer': arch_loss.HiddenLayers_Combined[0],
        #                       'learning_rate': arch_loss.LearningRate[0]}
        #
        # # print(START_ARCHITECTURE)
        # # print(arch_loss.Total_Trainable_param[0])
        # # CurrentFeatureSet = ast.literal_eval(arch_loss.Total_Features[0])
        # # Number_of_PreceedingTrips = arch_loss.Preceeding_Trips[0]
        # # print(CurrentFeatureSet)
        # # print(Number_of_PreceedingTrips)
        # # exit(0)

        # plot_mse_atswitch(df,route,Direction)
        RMSE = list(df.NAS_SCORE)
        Best_Index = RMSE.index(min(RMSE))
        print(f'Route = {route} Direction = {Direction} Iteration = {iteration}\t SCORE = {min(list(df.NAS_SCORE))} Iteration = {df.Iteration[Best_Index]}')


