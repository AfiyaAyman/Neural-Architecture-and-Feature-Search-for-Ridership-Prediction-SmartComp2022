import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
           RNN_inputs_test, fold_no,Current_Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN):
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
        if h==0:
            hidden_combined = Dense(hyperparameters['combined_layer_units'][h], activation=hyperparameters['activation'])(
                combinedInput)
        else:
            hidden_combined = Dense(hyperparameters['combined_layer_units'][h],
                                    activation=hyperparameters['activation'])(
                hidden_combined)

    out1 = Dense(1, activation='linear', name='MaxOccupancy')(hidden_combined)

    finalModel = Model(inputs=[ff_model.input, rnn_model.input], outputs=out1)
    print(finalModel.summary())
    exit(0)
    # from tensorflow import keras
    # keras.utils.plot_model(finalModel, f"route_{route}_fold_{fold_no}.png", show_shapes=True)

    from keras.utils.layer_utils import count_params

    trainable_count = count_params(finalModel.trainable_weights)
    non_trainable_count = count_params(finalModel.non_trainable_weights)


    number_of_epoch = int(150 + 0.05 * len(df) + 0.1 * trainable_count)
    # print(f'number_of_epoch = {number_of_epoch}')
    # number_of_epoch = 200


    def rmse(y_true, y_pred):
        return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))
    opt = tf.keras.optimizers.Adam(learning_rate=hyperparameters['learning_rate'])
    finalModel.compile(optimizer=opt, loss=rmse)
    # print(finalModel.summary())
    #
    ModelPath = f'MODEL/'

    filepath = f'{ModelPath}Route_{route}_{fold_no}_Best_Model.h5'

    checkpoint = ModelCheckpoint(filepath, verbose=0, monitor='val_loss', save_best_only=True,
                                 mode='auto')
    earlystopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                                                     mode="min", patience=50,
                                                     restore_best_weights=True,verbose=2)

    history = finalModel.fit(x=[FF_inputs_train, RNN_inputs_train], y=y_train_max_O,
                             shuffle=True,
                             epochs=number_of_epoch,
                             batch_size=BATCH_SIZE,
                             validation_data=([FF_inputs_test, RNN_inputs_test],
                                              y_test_max_O),
                             callbacks=[earlystopping,checkpoint],
                             verbose=0)

    finalModel = tf.keras.models.load_model(filepath,custom_objects={'rmse':rmse})


    y_pred = finalModel.predict((FF_inputs_test, RNN_inputs_test))

    scores = finalModel.evaluate((FF_inputs_test, RNN_inputs_test), y_test_max_O, verbose=0)
    # print(f'y_pred = {y_pred[:5]}\ny_test={y_test_max_O[:5]}\nRMSE = {scores}')
    # print(f'{np.mean(y_pred)}')
    # print(f'{np.mean(y_test_max_O)}')



    return scores,trainable_count


def kFold_validation(data_param_dictionary,best_nn_architecture, random_seed,Number_of_Features_FF,Number_of_Features_RNN,Current_Number_of_PreceedingTrips):
    Sample_Inputs = data_param_dictionary[f'route_{route}_FF_Inputs']
    Sample_Label = data_param_dictionary[f'route_{route}_Labels']
    RNN_features_reshape = data_param_dictionary[f'route_{route}_RNN_Inputs']
    # print(f'Sample_Inputs = {np.shape(Sample_Inputs)}')
    # print(f'RNN_features_reshape = {np.shape(RNN_features_reshape)}')

    FF_inputs = Sample_Inputs
    FF_targets = Sample_Label
    RNN_inputs = RNN_features_reshape
    num_folds = 10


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
               RNN_inputs_train, RNN_inputs_test, fold,Current_Number_of_PreceedingTrips,Number_of_Features_FF,Number_of_Features_RNN)
        ALL_FOLDS.append(tmp)

        fold += 1

    # print(len(ALL_FOLDS))

    number_of_models = 5
    current_idx = random.sample(range(len(ALL_FOLDS)), number_of_models)
    # print(current_idx,sorted(current_idx))
    args = [ALL_FOLDS[index] for index in sorted(current_idx)]
    Max_O_MSE_per_fold = []
    SCORES = FF_NAS(*args[0])
    ALPHA = 1/1000


    # == Provide average scores ==
    print('------------------------------------------------------------------------')
    print(f'Average occupancy score: {np.mean(Max_O_MSE_per_fold)}')
    print(f'NAS SCORE: {np.mean(Max_O_MSE_per_fold)+ALPHA*trainable_param}')
    print('-----------------------------------------------------------')


    return Max_O_MSE_per_fold,trainable_param



def ReadData(dataframe,FFFeature,Current_Number_of_PreceedingTrips):
    data_param_dictionary_ALL = {}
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

    df_RNN = Route_df[PreceedingTrips]
    df_RNN = Dataprep_RNN(df_RNN, Current_Number_of_PreceedingTrips)

    RNN_features = np.array(df_RNN, dtype=float)
    Number_of_Features_RNN = np.shape(RNN_features)[1]
    # print(f'Number_of_Features_FF = {Number_of_Features_FF}')
    # print(f'Number_of_Features_RNN = {Number_of_Features_RNN}')
    RNN_features_reshape = np.resize(RNN_features,
                                     (int(RNN_features.shape[0] / Current_Number_of_PreceedingTrips), Current_Number_of_PreceedingTrips,
                                      RNN_features.shape[1]))

    df = Route_df

    data_param_dictionary_ALL.update({f'route_{route}_FF_Inputs': Sample_Inputs})
    data_param_dictionary_ALL.update({f'route_{route}_Labels': Sample_Label})
    data_param_dictionary_ALL.update({f'route_{route}_RNN_Inputs': RNN_features_reshape})
    # print('Here at Read-DATA')
    # print(np.shape(Sample_Inputs))
    # print(np.shape(RNN_features_reshape))
    data_param_dictionary = copy.deepcopy(data_param_dictionary_ALL)

    return data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN





Routes = [4, 1, 9, 7, 2, 'NAS']
# Routes = [2]

Iterations = {
# '1-I': 880,
#                 '1-O': 640,
              '1-I': 4120,
              '1-O': 2960,
              '2-I': 2900,
              '2-O': 5100,
              '4-I': 3040,
              '4-O': 3060,
              '7-I': 6000,
              '7-O': 6000,
              '9-I': 1460,
              '9-O': 4160,
              # '9-I': 860,
              # '9-O': 560,
              }

Path = f'Results/NEW/'

DATASIZE = []
TASK = []
Layers_FF = []
Neurons_FF = []

Layers_RNN = []
Neurons_RNN = []

Layers_Combined = []
Neurons_Combined = []
Learning_Rate = []
Trainable_Param = []
Total_FF_Feature = []
Preceding_trips = []

for route in Routes:


    if route != "NAS":
        Directions = ['In', 'Out']
    else:
        Directions = ['ALL']

    for Direction in Directions:
        route = 9
        Direction = 'In'
        if route == "NAS":
            iteration = 340
            RESULT = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv')
            TASK.append(f'ALL')
            DATASIZE.append(np.mean(DATASIZE))

        else:
            i = Routes.index(route)
            iteration = Iterations[f'{route}-{Direction[:1]}']

            RESULT = pd.read_csv(f'{Path}{Direction}bound_Route_{route}_{iteration}.csv')

            Task_info = pd.read_csv(f'../Dataset/APC_CSV/DATA/Task_Information.csv')
            # print(Task_info.columns)
            Data = Task_info[Task_info.Task_Name==f'{route}_{Direction[:1]}'].reset_index()
            Dataset_Size = Data.Dataset_Size[0]
            TASK.append(f'{route}_{Direction}')
            DATASIZE.append(Dataset_Size)



            # exit(0)



        # print(RESULT.columns)
        RMSE = list(RESULT.NAS_SCORE)
        Best_Index = RMSE.index(min(RMSE))
        # print(f'BEST MODEL for route {route}\t{Direction}\t SCORE = {min(RMSE)}')
        # print(f'Group = {group_no} - Best at {Best_Index}')
        arch_loss = RESULT[RESULT.Iteration == Best_Index].reset_index()
        print(f'Route {route}\t{Direction}\tSCORE = {min(RMSE)}\nDataset = {Dataset_Size}\tTrainable Param = {arch_loss.Total_Trainable_param[0]}')

        import ast

        Neurons_FF = arch_loss.Neurons_FF[0][1:-1]
        Neurons_FF = ast.literal_eval(Neurons_FF)

        Neurons_RNN = arch_loss.Neurons_RNN[0][1:-1]
        Neurons_RNN = ast.literal_eval(Neurons_RNN)

        Neurons_Combined = arch_loss.Neurons_Combined[0][1:-1]
        Neurons_Combined = ast.literal_eval(Neurons_Combined)

        START_ARCHITECTURE = {'FF_units': Neurons_FF,
                              'recurrent_units': Neurons_RNN,
                              'combined_layer_units': Neurons_Combined,
                              'hidden_layers_FF': arch_loss.HiddenLayers_FF[0],
                              'hidden_layers_Recurrent': arch_loss.HiddenLayers_RNN[0],
                              'combined_layer': arch_loss.HiddenLayers_Combined[0],
                              'learning_rate': arch_loss.LearningRate[0]}

        print(START_ARCHITECTURE)

        CurrentFeatureSet = ast.literal_eval(arch_loss.Total_Features[0])
        Number_of_PreceedingTrips = arch_loss.Preceeding_Trips[0]
        # print(CurrentFeatureSet)
        # print(Number_of_PreceedingTrips)
        APC_Path = '../Dataset/APC_CSV/DATA/'
        Route_df = pd.read_csv(f'{APC_Path}/{Direction}bound_Route_{route}_ALL.csv',
                               low_memory=False)

        BATCH = {4: 2048,
                 1: 2048,
                 9: 1024,
                 2: 512,
                 7: 512,
                 15: 512}


        data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN = ReadData(Route_df,
                                                                                        CurrentFeatureSet,
                                                                                        Number_of_PreceedingTrips)

        df = Route_df
        current_best_nn_architecture = START_ARCHITECTURE.copy()

        random_seed = random.randint(0, 100)
        current_solution_list, trainable_param = kFold_validation(data_param_dictionary,
                                                                  current_best_nn_architecture, random_seed,
                                                                  Number_of_Features_FF,
                                                                  Number_of_Features_RNN,
                                                                  Number_of_PreceedingTrips)

