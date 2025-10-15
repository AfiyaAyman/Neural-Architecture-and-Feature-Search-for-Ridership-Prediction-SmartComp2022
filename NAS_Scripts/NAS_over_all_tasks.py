import random
import sys
import copy
import multiprocessing as mp
from matplotlib import pyplot as plt
import pandas as pd

import numpy as np
import math
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import time

from sklearn.model_selection import train_test_split
import tensorflow as tf

from sklearn.model_selection import KFold
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import *
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras import Model,backend

'''GLOBAL VARIABLES'''


class NoDaemonProcess(mp.Process):
    # make 'daemon' attribute always return False
    def _get_daemon(self):
        return False

    def _set_daemon(self, value):
        pass

    daemon = property(_get_daemon, _set_daemon)


# sub-class multiprocessing.pool.Pool instead of multiprocessing.Pool
# because the latter is only a wrapper function, not a proper class.
class MyPool(mp.pool.Pool):
    Process = NoDaemonProcess


def Data_Prep(df):
    DataSet = np.array(df, dtype=float)
    Number_of_Records = np.shape(DataSet)[0]
    Number_of_Features = np.shape(DataSet)[1]

    Input_Features = df.columns[:Number_of_Features - 1]
    Target_Features = df.columns[Number_of_Features - 1:]

    Sample_Inputs = np.zeros((Number_of_Records, len(Input_Features)))
    for t in range(Number_of_Records):
        Sample_Inputs[t] = DataSet[t, :len(Input_Features)]
    Sample_Label = np.zeros((Number_of_Records, len(Target_Features)))
    for t in range(Number_of_Records):
        Sample_Label[t] = DataSet[t, Number_of_Features - len(Target_Features):]

    return Sample_Inputs, Sample_Label, len(Input_Features)


def Dataprep_RNN(df_RNN,Current_Number_of_PreceedingTrips):
    DataSet = np.array(df_RNN, dtype=float)
    prev_trip_max = []
    prev_trip_med = []
    time_diff = []
    for row in range(len(DataSet)):
        columns = DataSet[row, :]
        for i in range(len(columns)):
            if i < Current_Number_of_PreceedingTrips*2:
                if i % 2 == 0:
                    prev_trip_max.append(columns[i])
                else:
                    prev_trip_med.append(columns[i])
            else:
                time_diff.append(columns[i])

    df_RNN = pd.DataFrame({"prev_trip_max": prev_trip_max,
                           "prev_trip_med": prev_trip_med,
                           "time_diff": time_diff})
    return df_RNN


def SplitLabels(Target):
    label_data = np.zeros((len(Target), 1))
    for t in range(len(Target)):
        label_data[t] = Target[t][0]
    return label_data


def Splitting_Values(Labels):
    Predicted = []
    for i in Labels:
        for j in i:
            Predicted.append(j)
    return Predicted


def FF_NAS(hyperparameters, FF_inputs_train, FF_inputs_test, FF_targets_train, FF_targets_test, RNN_inputs_train,
           RNN_inputs_test, batch_size,Current_Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN):
    hyperparameters['activation'] = 'sigmoid'
    TOTAL_HIDDEN_LAYERS = hyperparameters['hidden_layers_FF'] + hyperparameters['hidden_layers_Recurrent'] + \
                          hyperparameters['combined_layer']
    TOTAL_NEURONS = sum(hyperparameters['FF_units']) + sum(hyperparameters['recurrent_units']) + sum(
        hyperparameters['combined_layer_units'])


    # number_of_epoch = 100

    y_train_max_O = SplitLabels(FF_targets_train)
    y_test_max_O = SplitLabels(FF_targets_test)

    InputLayer_FF = Input(shape=(Number_of_Features_FF,))

    for h in range(0, hyperparameters['hidden_layers_FF']):
        if h == 0:
            hidden_FF = Dense(hyperparameters['FF_units'][h], activation=hyperparameters['activation'])(InputLayer_FF)
        else:
            hidden_FF = Dense(hyperparameters['FF_units'][h], activation=hyperparameters['activation'])(hidden_FF)

    ff_model = Model(inputs=InputLayer_FF, outputs=hidden_FF)

    input_shape_RNN = (Current_Number_of_PreceedingTrips, Number_of_Features_RNN)

    InputLayer_RNN = tf.keras.layers.Input(shape=input_shape_RNN)

    for h in range(0, hyperparameters['hidden_layers_Recurrent']):
        if hyperparameters['hidden_layers_Recurrent'] == 1:
            hidden_rnn = tf.keras.layers.SimpleRNN(hyperparameters['recurrent_units'][h], activation='relu')(
                InputLayer_RNN)
        else:
            if h == 0:
                hidden_rnn = tf.keras.layers.SimpleRNN(hyperparameters['recurrent_units'][h], activation='relu',
                                                       return_sequences=True)(InputLayer_RNN)
            elif h == len(hyperparameters['recurrent_units']) - 1:
                hidden_rnn = tf.keras.layers.SimpleRNN(hyperparameters['recurrent_units'][h], activation='relu')(
                    hidden_rnn)
            else:
                hidden_rnn = tf.keras.layers.SimpleRNN(hyperparameters['recurrent_units'][h], activation='relu',
                                                       return_sequences=True)(hidden_rnn)

    rnn_model = Model(inputs=InputLayer_RNN, outputs=hidden_rnn)

    combinedInput = concatenate([ff_model.output, rnn_model.output])

    for h in range(0, hyperparameters['combined_layer']):
        if h == 0:
            hidden_combined = Dense(hyperparameters['combined_layer_units'][h],
                                    activation=hyperparameters['activation'])(
                combinedInput)
        else:
            hidden_combined = Dense(hyperparameters['combined_layer_units'][h],
                                    activation=hyperparameters['activation'])(
                hidden_combined)

    out1 = Dense(1, activation='linear', name='MaxOccupancy')(hidden_combined)

    finalModel = Model(inputs=[ff_model.input, rnn_model.input], outputs=out1)

    from keras.utils.layer_utils import count_params

    trainable_count = count_params(finalModel.trainable_weights)
    non_trainable_count = count_params(finalModel.non_trainable_weights)


    # number_of_epoch = int(150 + 0.05 * len(df) + 0.1 * trainable_count)
    # print(f'number_of_epoch = {number_of_epoch}')
    number_of_epoch = 1500


    def rmse(y_true, y_pred):
        return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))
    opt = tf.keras.optimizers.Adam(learning_rate=hyperparameters['learning_rate'])
    finalModel.compile(optimizer=opt, loss=rmse)
    # print(finalModel.summary())
    #
    ModelPath = f'SavedModels/'

    # filepath = f'{ModelPath}Route_{route}_Best_Model.h5'

    # checkpoint = ModelCheckpoint(filepath, verbose=0, monitor='val_loss', save_best_only=True,
    #                              mode='auto')
    earlystopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                                                     mode="min", patience=50,
                                                     restore_best_weights=True,verbose=2)

    history = finalModel.fit(x=[FF_inputs_train, RNN_inputs_train], y=y_train_max_O,
                             shuffle=True,
                             epochs=number_of_epoch,
                             batch_size=batch_size,
                             validation_data=([FF_inputs_test, RNN_inputs_test],
                                              y_test_max_O),
                             callbacks=[earlystopping],
                             verbose=0)

    #
    # plt.plot(history.history['loss'])
    # plt.plot(history.history['val_loss'])
    # plt.title('MaxOccupancy_loss')
    # plt.ylabel('Loss')
    # plt.xlabel('Iteration')
    # plt.legend(['Train', 'Test'], loc='upper left')
    # plt.show()



    scores = finalModel.evaluate((FF_inputs_test, RNN_inputs_test), y_test_max_O, verbose=0)

    return scores,trainable_count


def kFold_validation(data_param_dictionary,best_nn_architecture, random_seed,Number_of_Features_FF,Number_of_Features_RNN,Current_Number_of_PreceedingTrips):
    Final_Avg_Score = []
    for route in ROUTES:
        for d in ['Inbound','Outbound']:
            # print(f'Processing Route = {route} {d}')

            Sample_Inputs = data_param_dictionary[f'route_{route}_{d}_FF_Inputs']
            Sample_Label = data_param_dictionary[f'route_{route}_{d}_Labels']
            RNN_features_reshape = data_param_dictionary[f'route_{route}_{d}_RNN_Inputs']
            # print(f'Sample_Inputs = {np.shape(Sample_Inputs)}')
            # print(f'RNN_features_reshape = {np.shape(RNN_features_reshape)}')

            FF_inputs = Sample_Inputs
            FF_targets = Sample_Label
            RNN_inputs = RNN_features_reshape


            kfold = KFold(n_splits=num_folds, shuffle=True, random_state=random_seed)

            ALL_FOLDS = []
            fold = 0
            for train, test in kfold.split(FF_inputs):
                FF_targets_train = FF_targets[train]
                FF_targets_test = FF_targets[test]
                FF_inputs_train = FF_inputs[train]
                FF_inputs_test = FF_inputs[test]
                RNN_inputs_train = RNN_inputs[train]
                RNN_inputs_test = RNN_inputs[test]
                tmp = (best_nn_architecture, FF_inputs_train, FF_inputs_test, FF_targets_train, FF_targets_test,
                       RNN_inputs_train, RNN_inputs_test, BATCH[route],Current_Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN)
                ALL_FOLDS.append(tmp)
                fold += 1


            number_of_models = 4
            current_idx = random.sample(range(len(ALL_FOLDS)), number_of_models)
            # print(current_idx,sorted(current_idx))
            args = [ALL_FOLDS[index] for index in sorted(current_idx)]
            Max_O_MSE_per_fold = []
            Retrain_Tasks,trainable_param = GET_scores_and_CVs(args,Max_O_MSE_per_fold)
            Retrain.append(Retrain_Tasks)

            # if Retrain_Tasks:
            #     count = 1
            #     while count<=2:
            #         # print(f'Retrain_Tasks = {Retrain_Tasks} Count {count}')
            #         number_of_models = number_of_models-1
            #         current_idx = [i for i in range(len(ALL_FOLDS)) if i not in current_idx]
            #         new_idx = random.sample(current_idx, number_of_models)
            #         args = [ALL_FOLDS[index] for index in sorted(new_idx)]
            #         Retrain_Tasks,trainable_param = GET_scores_and_CVs(args,Max_O_MSE_per_fold)
            #         if Retrain_Tasks:
            #             count+=1
            #         else:
            #             break
            #     # Scores_all_Folds.append(Max_O_MSE_per_fold)
            #     Max_O_MSE_per_fold = sorted(Max_O_MSE_per_fold)
            #     Max_O_MSE_per_fold = Max_O_MSE_per_fold[2:-2]
            # else:
                # Scores_all_Folds.append(Max_O_MSE_per_fold)
            Max_O_MSE_per_fold = sorted(Max_O_MSE_per_fold)
                # Max_O_MSE_per_fold = Max_O_MSE_per_fold[1:-1]



            # == Provide average scores ==
            # print('------------------------------------------------------------------------')
            # print(f'Average occupancy score: {np.mean(Max_O_MSE_per_fold)}')
            # print(f'NAS SCORE: {np.mean(Max_O_MSE_per_fold)+ALPHA*trainable_param}')
            # print('-----------------------------------------------------------')


            TOTAL_HIDDEN_LAYERS = best_nn_architecture['hidden_layers_FF'] + best_nn_architecture['hidden_layers_Recurrent'] + \
                                  best_nn_architecture['combined_layer']
            TOTAL_NEURONS = sum(best_nn_architecture['FF_units']) + sum(best_nn_architecture['recurrent_units']) + sum(
                best_nn_architecture['combined_layer_units'])

            res = np.mean(Max_O_MSE_per_fold)
            Final_Avg_Score.append(res)

    print(f'Final_Avg_Score = {Final_Avg_Score}')
    Total_Hidden_layer.append(TOTAL_HIDDEN_LAYERS)
    Total_Neurons.append(TOTAL_NEURONS)
    Total_Trainable_param.append(trainable_param)
    Scores_all_Folds.append(Final_Avg_Score)
    return Final_Avg_Score,trainable_param


def GET_scores_and_CVs(args,Max_O_MSE_per_fold):

    cv = lambda x: np.std(x, ddof=1) / np.mean(x) * 100

    number_of_pools = len(args)
    pool = mp.Pool(number_of_pools)
    SCORES = pool.starmap(FF_NAS, args)
    pool.close()

    for s in SCORES:
        Max_O_MSE_per_fold.append(s[0])
    trainable_param = SCORES[0][1]

    Retrain_Tasks = False
    CV = cv(Max_O_MSE_per_fold)
    # print(f'Max_O_MSE_per_fold = {Max_O_MSE_per_fold}')
    # print(f'CV = {CV}\t Diff: MAX-MIN = {max(Max_O_MSE_per_fold) - min(Max_O_MSE_per_fold)}')
    if CV > 22:
        Retrain_Tasks = True
    return Retrain_Tasks,trainable_param


def random_localized_search(current_nn_architecture,CurrentFeatureSet,df,Current_Number_of_PreceedingTrips):
    NEURON_CHANGE_PERC = random.randint(-25, 25)
    Neuron_Change_Percentage.append(NEURON_CHANGE_PERC)

    current_layers_FF = current_nn_architecture['hidden_layers_FF']
    current_layers_RNN = current_nn_architecture['hidden_layers_Recurrent']
    current_layers_Combined = current_nn_architecture['combined_layer']

    layers_FF = [item for item in range(0, current_layers_FF)]
    layers_RNN = [item for item in range(0, current_layers_RNN)]
    layers_combined = [item for item in range(0, current_layers_Combined)]

    # pick_module = np.random.choice(['Feature','Architecture'],1, p=[0.3,0.7])
    pick_module = np.random.choice(list(param_grid_NN), 1, p=PROBABILITIES_RANDOM_NEIGHBOUR)
    # pick_module = 'Feature'
    print(f'Picked = {pick_module[0]}')
    data_param_dictionary = {}
    if pick_module[0] == 'Feature':
        Current_FF_FeatureSet = CurrentFeatureSet.copy()
        data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN, Current_Number_of_PreceedingTrips,CurrentFeatureSet = FeatureSelection(Current_FF_FeatureSet,Total_FeatureSet, df,Current_Number_of_PreceedingTrips)

    else:
        data_param_dictionary = {}
        for route in ROUTES:
            for d in ['Inbound', 'Outbound']:
                # print(f'Processing Route = {route} {d}')
                Route_df = pd.read_csv(f'{APC_Path}/{d}_Route_{route}_ALL.csv',
                                       low_memory=False)

                dataframe = Route_df
                Number_of_Features_FF, Number_of_Features_RNN = ReadData(dataframe,route,d, CurrentFeatureSet,Current_Number_of_PreceedingTrips,data_param_dictionary)

        # Choose random hyper-parameter from neighborhood network
        # random_neighbour = np.random.choice(list(param_grid_NN), 1, p=PROBABILITIES_RANDOM_NEIGHBOUR)

        random_neighbour = pick_module
        Tweaked_HP.append(random_neighbour[0])
        # print(f'random_neighbour = {random_neighbour}')

        if random_neighbour == 'FF_units':
            pick_hidden_layer = np.random.choice(layers_FF)
            neurons = current_nn_architecture['FF_units'][pick_hidden_layer]
            current_nn_architecture['FF_units'][pick_hidden_layer] = neurons + math.ceil(neurons * NEURON_CHANGE_PERC / 100)

        elif random_neighbour == 'recurrent_units':
            pick_hidden_layer = np.random.choice(layers_RNN)
            neurons = current_nn_architecture['recurrent_units'][pick_hidden_layer]
            current_nn_architecture['recurrent_units'][pick_hidden_layer] = neurons + math.ceil(
                    neurons * NEURON_CHANGE_PERC / 100)

        elif random_neighbour == 'combined_layer_units':
            pick_hidden_layer = np.random.choice(layers_combined)
            neurons = current_nn_architecture['combined_layer_units'][pick_hidden_layer]
            current_nn_architecture['combined_layer_units'][pick_hidden_layer] = neurons + math.ceil(
                neurons * NEURON_CHANGE_PERC / 100)

        elif random_neighbour == 'hidden_layers_FF':
            Highest_neurons = 2 * math.ceil(np.mean(current_nn_architecture['FF_units']))
            neurons = random.randint(1, Highest_neurons)

            if current_nn_architecture['hidden_layers_FF'] == 1:
                current_nn_architecture['hidden_layers_FF'] = current_layers_FF + 1
                current_nn_architecture['FF_units'].extend([neurons])
            else:
                change_layers = np.random.choice(INCREASE_DECREASE_HP_VALUE)
                # if current_layers_FF > Highest_FF or change_layers == 'DECREASE':
                if change_layers == 'DECREASE':
                    current_nn_architecture['hidden_layers_FF'] = current_layers_FF - 1
                    pick_hidden_layer = np.random.choice(current_layers_FF)
                    neurons_to_remove = current_nn_architecture['FF_units'][pick_hidden_layer]
                    current_nn_architecture['FF_units'].remove(neurons_to_remove)
                else:
                    current_nn_architecture['hidden_layers_FF'] = current_layers_FF + 1
                    current_nn_architecture['FF_units'].extend([neurons])


        elif random_neighbour == 'hidden_layers_Recurrent':
            Highest_neurons = 2 * math.ceil(np.mean(current_nn_architecture['recurrent_units']))
            neurons = random.randint(1, Highest_neurons)
            if current_nn_architecture['hidden_layers_Recurrent'] == 1:
                current_nn_architecture['hidden_layers_Recurrent'] = current_layers_RNN + 1
                current_nn_architecture['recurrent_units'].extend([neurons])
            else:
                change_layers = np.random.choice(INCREASE_DECREASE_HP_VALUE)

                # if current_layers_RNN > Highest_RNN or change_layers == 'DECREASE':
                if change_layers == 'DECREASE':
                    current_nn_architecture['hidden_layers_Recurrent'] = current_layers_RNN - 1
                    pick_hidden_layer = np.random.choice(current_layers_RNN)
                    neurons_to_remove = current_nn_architecture['recurrent_units'][pick_hidden_layer]
                    current_nn_architecture['recurrent_units'].remove(neurons_to_remove)
                else:
                    current_nn_architecture['hidden_layers_Recurrent'] = current_layers_RNN + 1
                    current_nn_architecture['recurrent_units'].extend([neurons])

        elif random_neighbour == 'combined_layer':
            Highest_neurons = 2 * math.ceil(np.mean(current_nn_architecture['combined_layer_units']))
            neurons = random.randint(1, Highest_neurons)

            if current_nn_architecture['combined_layer'] == 1:
                current_nn_architecture['combined_layer'] = current_layers_Combined + 1
                current_nn_architecture['combined_layer_units'].extend([neurons])
            else:
                change_layers = np.random.choice(INCREASE_DECREASE_HP_VALUE)

                # if current_layers_Combined > Highest_Combined or change_layers == 'DECREASE':
                if change_layers == 'DECREASE':
                    current_nn_architecture['combined_layer'] = current_layers_Combined - 1
                    pick_hidden_layer = np.random.choice(current_layers_Combined)
                    neurons_to_remove = current_nn_architecture['combined_layer_units'][pick_hidden_layer]
                    current_nn_architecture['combined_layer_units'].remove(neurons_to_remove)
                else:
                    current_nn_architecture['combined_layer'] = current_layers_Combined + 1
                    current_nn_architecture['combined_layer_units'].extend([neurons])

        else:  # elif random_neighbour == 'learning_rate':
            change = np.random.choice(INCREASE_DECREASE_HP_VALUE)
            if change == 'INCREASE':
                current_nn_architecture['learning_rate'] = current_nn_architecture['learning_rate'] + (
                        current_nn_architecture['learning_rate'] * LEARNING_RATE_CHANGE_PERC)

            else:  # 'DECREASE'
                current_nn_architecture['learning_rate'] = current_nn_architecture['learning_rate'] - (
                        current_nn_architecture['learning_rate'] * LEARNING_RATE_CHANGE_PERC)

        print(f'Proposed Architecture = {current_nn_architecture}')

    Total_FF_Features.append(len(CurrentFeatureSet))
    # print(f'FFFeature = {FFFeature}')
    Total_Features.append(CurrentFeatureSet.copy())
    # print(f'Total_Features = {Total_Features}')
    Preceeding_Trips.append(Current_Number_of_PreceedingTrips)

    return current_nn_architecture,data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN, Current_Number_of_PreceedingTrips,CurrentFeatureSet

def FeatureSelection(Current_FeatureSet,Total_FeatureSet, dataframe,Current_Number_of_PreceedingTrips):

    Change_Features = np.random.choice(['FF_Features', 'PreecedingTrips'])

    if Change_Features=='FF_Features':
        if len(Current_FeatureSet)==Highest_number_of_Features:
            Change = 'Remove'
        elif len(Current_FeatureSet)==0:
            Change = 'ADD'
        else:
            Change = np.random.choice(['ADD', 'Remove'])

        if Change == 'ADD':
            Remaining_Features = list(set(Total_FeatureSet).difference(set(Current_FeatureSet)))
            Feature = np.random.choice(Remaining_Features,1)
            Current_FeatureSet.append(Feature[0])
        else:
            Feature = np.random.choice(Current_FeatureSet, 1)
            Current_FeatureSet.remove(Feature)
        # print(f'Change_Features = {Change_Features}, {Change} {Feature}')
        Tweaked_HP.append(f'{Change_Features} - {Change} - {Feature[0]}')

    else:
        if Current_Number_of_PreceedingTrips == 1:
            Change = 'Increase'
        elif Current_Number_of_PreceedingTrips < Highest_number_of_PrecedingTrips:
            Change = np.random.choice(['Increase','Decrease'])
        else:
            Change = 'Decrease'

        if Change == 'Increase':
            Current_Number_of_PreceedingTrips = Current_Number_of_PreceedingTrips + 1
        else:
            Current_Number_of_PreceedingTrips = Current_Number_of_PreceedingTrips - 1

        # print(f'Change_Features = {Change_Features}, {Change} {Current_Number_of_PreceedingTrips}')
        Tweaked_HP.append(f'{Change_Features} - {Change} - {Current_Number_of_PreceedingTrips}')

    for route in ROUTES:
        for d in ['Inbound','Outbound']:
            # print(f'Processing Route = {route} {d}')
            Route_df = pd.read_csv(f'{APC_Path}/{d}_Route_{route}_ALL.csv',
                                   low_memory=False)

            dataframe = Route_df
            Number_of_Features_FF, Number_of_Features_RNN = ReadData(dataframe,route,d,Current_FeatureSet, Current_Number_of_PreceedingTrips,data_param_dictionary)

    return data_param_dictionary,Number_of_Features_FF,Number_of_Features_RNN,Current_Number_of_PreceedingTrips,Current_FeatureSet

def ReadData(dataframe,route,d,FFFeature,Current_Number_of_PreceedingTrips,data_param_dictionary):

    FF_Features = ['Time_of_Day', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday',
                                        'Saturday', 'Sunday', 'max_occupancy']
    FF_Features = FFFeature + FF_Features
    df_FF = dataframe[FF_Features]

    Sample_Inputs, Sample_Label, Number_of_Features_FF = Data_Prep(df_FF)

    PreceedingTrips = []
    for prevTrips in range(1, Current_Number_of_PreceedingTrips + 1):
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_Max_Occupancy')
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_Median_Occupancy')

    for prevTrips in range(1, Current_Number_of_PreceedingTrips + 1):
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_TimeDifference')

    # print(PreceedingTrips)

    df_RNN = dataframe[PreceedingTrips]
    df_RNN = Dataprep_RNN(df_RNN, Current_Number_of_PreceedingTrips)

    RNN_features = np.array(df_RNN, dtype=float)
    Number_of_Features_RNN = np.shape(RNN_features)[1]
    RNN_features_reshape = np.resize(RNN_features,
                                     (int(RNN_features.shape[0] / Current_Number_of_PreceedingTrips), Current_Number_of_PreceedingTrips,
                                      RNN_features.shape[1]))

    df = dataframe

    data_param_dictionary.update({f'route_{route}_{d}_FF_Inputs': Sample_Inputs})
    data_param_dictionary.update({f'route_{route}_{d}_Labels': Sample_Label})
    data_param_dictionary.update({f'route_{route}_{d}_RNN_Inputs': RNN_features_reshape})

    # data_param_dictionary = copy.deepcopy(data_param_dictionary_ALL)

    return Number_of_Features_FF, Number_of_Features_RNN



def random_search(MAX_EVALS,data_param_dictionary,Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN,FeatureSet):
    current_best_nn_architecture = START_ARCHITECTURE
    TimeStart = time.time()

    random_seed = random.randint(0, 100)

    current_solution_list,trainable_param = kFold_validation(data_param_dictionary,current_best_nn_architecture, random_seed,Number_of_Features_FF,Number_of_Features_RNN,Number_of_PreceedingTrips)
    # current_solution_list = [8.841076374053955, 9.173449993133545, 2.1605787873268127, 4.7020182609558105]
    # trainable_param = 1281
    # print(f'current_solution_list = {current_solution_list}')

    variance = np.var(current_solution_list)
    stddev = np.std(current_solution_list)

    current_solution = np.mean(current_solution_list)
    TestMSEscore.append(current_solution)
    current_solution = current_solution + ALPHA * trainable_param
    NAS_SCORE.append(current_solution)
    best_solution = current_solution

    Iteration.append(0)
    units_new = current_best_nn_architecture['FF_units'].copy()
    hidden_layers_FF.append(current_best_nn_architecture['hidden_layers_FF'])
    tmp_neurons = []
    tmp_neurons.append(units_new)
    Neurons_FF.append(tmp_neurons)

    units_new = current_best_nn_architecture['recurrent_units'].copy()
    hidden_layers_RNN.append(current_best_nn_architecture['hidden_layers_Recurrent'])
    tmp_neurons = []
    tmp_neurons.append(units_new)
    Neurons_RNN.append(tmp_neurons)

    units_new = current_best_nn_architecture['combined_layer_units'].copy()
    hidden_layers_Combined.append(current_best_nn_architecture['combined_layer'])
    tmp_neurons = []
    tmp_neurons.append(units_new)
    Neurons_Combined.append(tmp_neurons)

    learning_rate.append(current_best_nn_architecture['learning_rate'])



    Variance.append(variance)
    # Variance_across_fold.append([variance])
    StdDev.append(stddev)
    prev_solution = current_solution
    Prev_Solution.append(prev_solution)
    Random_Seed_for_Folds.append(random_seed)
    Prev_iter.append(0)

    # Keep searching until reach max evaluations
    for iteration in range(1, MAX_EVALS):
        print(f'Iteration = {iteration} Time elapsed = {round((time.time() - TimeStart) / 60, 4)} minutes')

        current_nn_architecture = copy.deepcopy(current_best_nn_architecture)
        current_nn_architecture,data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN, Current_Number_of_PreceedingTrips,CurrentFeatureSet = random_localized_search(current_nn_architecture,FeatureSet,df,Number_of_PreceedingTrips)
        # print(f'current_nn_architecture = {current_nn_architecture}')

        var = []
        # print(data_param_dictionary.keys())
        # print(len(data_param_dictionary.keys()))

        current_solution_list,trainable_param = kFold_validation(data_param_dictionary,current_nn_architecture, random_seed,Number_of_Features_FF,Number_of_Features_RNN,Current_Number_of_PreceedingTrips)
        # current_solution_list = [22.960493087768555, 18.160961151123047, 26.993602752685547, 19.9538631439209, 27.06208610534668]

        # current_solution_list = sorted(current_solution_list)
        print(f'Trainable Parameter = {trainable_param}')
        random_seed = random.randint(0, 100)
        variance = np.var(current_solution_list)
        stddev = np.std(current_solution_list)
        var.append(variance)

        current_solution = np.mean(current_solution_list)
        TestMSEscore.append(current_solution)
        current_solution = current_solution + ALPHA * trainable_param
        NAS_SCORE.append(current_solution)


        Iteration.append(iteration)

        hidden_layers_FF.append(current_nn_architecture['hidden_layers_FF'])
        tmp_neurons = []
        units_new = current_nn_architecture['FF_units'].copy()
        tmp_neurons.append(units_new)
        Neurons_FF.append(tmp_neurons)

        units_new = current_nn_architecture['recurrent_units'].copy()
        hidden_layers_RNN.append(current_nn_architecture['hidden_layers_Recurrent'])
        tmp_neurons = []
        tmp_neurons.append(units_new)
        Neurons_RNN.append(tmp_neurons)

        units_new = current_nn_architecture['combined_layer_units'].copy()
        hidden_layers_Combined.append(current_nn_architecture['combined_layer'])
        tmp_neurons = []
        tmp_neurons.append(units_new)
        Neurons_Combined.append(tmp_neurons)

        learning_rate.append(current_nn_architecture['learning_rate'])

        Variance.append(variance)
        StdDev.append(stddev)
        Random_Seed_for_Folds.append(random_seed)


        diff = (current_solution-prev_solution)/ prev_solution
        if diff < 0:
            PROBABILITIES_SWITCH = [1, 0]
        elif diff<0.025:
            PROBABILITIES_SWITCH = [0.25, 0.75]
        elif 0.025 < diff < 0.05:
            PROBABILITIES_SWITCH = [0.2, 0.8]
        elif 0.05 < diff < 0.15:
            PROBABILITIES_SWITCH = [0.1, 0.9]
        else:
            PROBABILITIES_SWITCH = [0, 1]  # switch,no_switch

        switch_parameter = np.random.choice(switch_architecture, 1, p=PROBABILITIES_SWITCH)

        if switch_parameter == 'SWITCH':
            if current_solution < best_solution:
                best_solution = current_solution
                current_best_nn_architecture = copy.deepcopy(current_nn_architecture)

            else:
                current_best_nn_architecture = copy.deepcopy(current_nn_architecture)

            Switch.append('yes')
            prev_solution = current_solution
            FeatureSet = CurrentFeatureSet.copy()
            Number_of_PreceedingTrips = Current_Number_of_PreceedingTrips
            Prev_Solution.append(prev_solution)
            Prev_iter.append(iteration)
            print('\n\n******SWITCH******')
            # print(f'Feature Length = {len(FeatureSet)}\tNumber_of_PreceedingTrips = {Number_of_PreceedingTrips}')
            print(f'ARCH = {current_best_nn_architecture}')
        else:
            Switch.append('no')
            Prev_Solution.append(prev_solution)
            Prev_iter.append(Prev_iter[-1])
            print('\n\n******NOT SWITCH******')
            # print(f'Feature Length = {len(FeatureSet)}\tNumber_of_PreceedingTrips = {Number_of_PreceedingTrips}')
            # print(f'ARCH = {current_best_nn_architecture}')

        length = len(TestMSEscore)

        if length % 20 == 0:
            print(len(Switch), len(Iteration), len(Neurons_FF), len(Tweaked_HP), len(Prev_Solution),
                  len(Total_Hidden_layer),len(Total_Trainable_param),len(Total_Neurons),len(Preceeding_Trips),len(Total_Features),len(Neuron_Change_Percentage))
            # NAS_SCORE = TestMSEscore + ALPHA* Total_Trainable_param
            results = pd.DataFrame({'Iteration': Iteration,
                                    'Switch': Switch,
                                    'Tweaked_HP': Tweaked_HP,
                                    'HiddenLayers_FF': hidden_layers_FF,
                                    'Neurons_FF': Neurons_FF,
                                    'HiddenLayers_RNN': hidden_layers_RNN,
                                    'Neurons_RNN': Neurons_RNN,
                                    'HiddenLayers_Combined': hidden_layers_Combined,
                                    'Neurons_Combined': Neurons_Combined,
                                    'LearningRate': learning_rate,
                                    # 'Activation': activation,
                                    'Total_Hidden_layer':Total_Hidden_layer,
                                    'Total_Neurons':Total_Neurons,
                                    'Total_Trainable_param':Total_Trainable_param,
                                    'Total_FF_Features':Total_FF_Features,
                                    'Preceeding_Trips': Preceeding_Trips,
                                    'Total_Features':Total_Features,

                                    'MAX_Occu_MSE': TestMSEscore,
                                    'NAS_SCORE':NAS_SCORE,
                                    'Prev_Solution': Prev_Solution,
                                    "Last_switch_at_iter": Prev_iter,
                                    "Neuron_Change_Percentage":Neuron_Change_Percentage,
                                    # "Retrain": Retrain,
                                    "Scores_all_Tasks": Scores_all_Folds,
                                    'Variance': Variance,
                                    # 'Variance_across_fold': Variance_across_fold,
                                    "Random_Seed_for_Folds": Random_Seed_for_Folds,
                                    'StdDev': StdDev})
            results.to_csv(f'{ResultPath}/NAS_AllTasks_{length}.csv',
                           index=False)

            if length > 20:
                length = length - 20
                os.remove(
                    os.path.join(f'{ResultPath}/NAS_AllTasks_{length}.csv'))

        else:
            continue

    print(len(Switch), len(Iteration), len(Neurons_FF), len(Tweaked_HP), len(Prev_Solution), len(learning_rate),
          len(TestMSEscore), len(Prev_iter), len(Variance))
    # NAS_SCORE = TestMSEscore + ALPHA * Total_Trainable_param
    results = pd.DataFrame({'Iteration': Iteration,
                            'Switch': Switch,
                            'Tweaked_HP': Tweaked_HP,
                            'HiddenLayers_FF': hidden_layers_FF,
                            'Neurons_FF': Neurons_FF,
                            'HiddenLayers_RNN': hidden_layers_RNN,
                            'Neurons_RNN': Neurons_RNN,
                            'HiddenLayers_Combined': hidden_layers_Combined,
                            'Neurons_Combined': Neurons_Combined,
                            'LearningRate': learning_rate,
                            'Total_Hidden_layer': Total_Hidden_layer,
                            'Total_Neurons': Total_Neurons,
                            'Total_Trainable_param': Total_Trainable_param,
                            'Total_FF_Features':Total_FF_Features,
                            'Preceeding_Trips': Preceeding_Trips,
                            'Total_Features':Total_Features,
                            # 'Activation': activation,
                            'MAX_Occu_MSE': TestMSEscore,
                            'NAS_SCORE': NAS_SCORE,
                            'Prev_Solution': Prev_Solution,
                            "Last_switch_at_iter": Prev_iter,

                            "Neuron_Change_Percentage": Neuron_Change_Percentage,
                            # "Retrain":Retrain,
                            "Scores_all_Tasks": Scores_all_Folds,
                            'Variance': Variance,

                            # 'Variance_across_fold': Variance_across_fold,
                            "Random_Seed_for_Folds": Random_Seed_for_Folds,
                            'StdDev': StdDev})

    results.to_csv(f'{ResultPath}/{d}_Route_{route}_NAS.csv',
                   index=False)

    return results


if __name__ == '__main__':

    # set_gpu_memory_limit()

    # print('Number of arguments:', len(sys.argv), 'arguments.')
    print('Argument List:', str(sys.argv))


    APC_Path = '../Dataset/APC_CSV/DATA/'

    # print(f'Processing route {route}')
    # DataPath = '../Dataset/APC_CSV/'
    ResultPath = 'Results'

    num_folds = 10

    MAX_EVALS = 5000

    param_grid_NN = {
        'Feature':[],
        'hidden_layers_FF': list(range(1, 5, 1)),
        'hidden_layers_Recurrent': list(range(1, 5, 1)),
        'FF_units': list(range(10, 150, 5)),
        'recurrent_units': list(range(10, 100, 5)),
        'combined_layer': list(range(1, 5, 1)),
        'combined_layer_units': list(range(5, 150, 2)),
        'learning_rate': list(np.logspace(np.log10(0.005), np.log10(0.5), base=10, num=100))
    }

    PROBABILITIES_RANDOM_NEIGHBOUR = [0.25,0.06, 0.05, 0.17, 0.16, 0.06, 0.17, 0.08]
    INCREASE_DECREASE_HP_VALUE = ['INCREASE', 'DECREASE']
    switch_architecture = ['SWITCH', 'NO-SWITCH']
    NEURON_CHANGE_PERC = random.randint(-25, +25)
    LEARNING_RATE_CHANGE_PERC = 0.20
    ALPHA = 1/1000
    ROUTES = [4, 1, 9 ,7, 2]
    BATCH = {4:2048,
             1:2048,
            9:1024,
             2:512,
             7:512}
    #
    START_ARCHITECTURE = {'FF_units': [25, 10],
                          'recurrent_units': [16, 8],
                          'combined_layer_units': [10, 5],
                          'hidden_layers_FF': 2,
                          'hidden_layers_Recurrent': 2,
                          'combined_layer': 2,
                          'learning_rate': 0.000025}

    # START_ARCHITECTURE = {'FF_units': [7, 4],
    #                       'recurrent_units': [1],
    #                       'combined_layer_units': [24],
    #                       'hidden_layers_FF': 2,
    #                       'hidden_layers_Recurrent': 1,
    #                       'combined_layer': 1,
    #                       'learning_rate': 0.000164341563462255}

    if not os.path.exists(ResultPath):
        os.makedirs(ResultPath)

    data_param_dictionary = {}
    Total_Features = []

    Total_FF_Features = []
    Preceeding_Trips = []

    for route in ROUTES:
        # print(f'Processing Route = {route}')
        for d in ['Inbound','Outbound']:
            Route_df = pd.read_csv(f'{APC_Path}/{d}_Route_{route}_ALL.csv',
                                   low_memory=False)


            CurrentFeatureSet = ['TotalStops', 'Month', 'temperature', 'windspeed', 'visibility', 'precipitation',]
            Total_FeatureSet = ['TotalStops', 'Month', 'temperature', 'windspeed', 'visibility', 'precipitation',]
            Highest_number_of_Features = len(Total_FeatureSet)
            Highest_number_of_PrecedingTrips = 10
            Number_of_PreceedingTrips = 10

            df = Route_df

            Number_of_Features_FF, Number_of_Features_RNN = ReadData(Route_df,route,d,CurrentFeatureSet,Number_of_PreceedingTrips,data_param_dictionary)

    # print(data_param_dictionary.keys())
    # print(len(data_param_dictionary.keys()))

    Total_FF_Features.append(len(CurrentFeatureSet))
    # print(f'FFFeature = {FFFeature}')
    Total_Features.append(CurrentFeatureSet.copy())
    # print(f'Total_Features = {Total_Features}')
    Preceeding_Trips.append(Number_of_PreceedingTrips)


    Iteration = []

    hidden_layers_FF = []
    Neurons_FF = []
    hidden_layers_RNN = []
    Neurons_RNN = []
    hidden_layers_Combined = []
    Neurons_Combined = []
    learning_rate = []
    activation = []
    Switch = ['start']
    Tweaked_HP = ['none']
    Variance = []
    Retrain = []
    Random_Seed_for_Folds = []
    StdDev = []
    NAS_SCORE = []
    TestMSEscore = []
    Prev_Solution = []
    Prev_iter = []
    Scores_all_Folds = []
    Total_Hidden_layer = []
    Total_Neurons = []
    Total_Trainable_param = []
    Neuron_Change_Percentage = ['none']


    current_best_nn_architecture = START_ARCHITECTURE
    TimeStart = time.time()

    results = random_search(MAX_EVALS,data_param_dictionary,Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN,CurrentFeatureSet)


