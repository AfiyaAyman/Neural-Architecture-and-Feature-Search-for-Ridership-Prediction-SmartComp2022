import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

Routes = [4, 1, 9, 2,7]
# Routes = [4, 1, 9, 7, 2, 'NAS']
# Routes = [2]
Iterations = {
              '1-I': 6000,
              '1-O': 2960,
              '2-I': 6000,
              '2-O': 5100,
              '4-I': 6000,
              '4-O': 6000,
              '7-I': 6000,
              '7-O': 6000,
              '9-I': 5040,
              '9-O': 6000,

              }

Path = f'Results/NEW/Final/'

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
Variance = []

for route in Routes:

    if route != "NAS":
        Directions = ['In', 'Out']
    else:
        Directions = ['ALL']

    for Direction in Directions:
        if route == "NAS":
            iteration = 340
            RESULT = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv')
            TASK.append(f'ALL')
            DATASIZE.append(np.mean(DATASIZE))
            Variance.append(np.mean(Variance))

        else:
            i = Routes.index(route)
            iteration = Iterations[f'{route}-{Direction[:1]}']

            RESULT = pd.read_csv(f'{Path}{Direction}bound_Route_{route}_{iteration}.csv')

            Task_info = pd.read_csv(f'../Dataset/APC_CSV/DATA/Task_Information.csv')
            print(Task_info.columns)
            Data = Task_info[Task_info.Task_Name==f'{route}_{Direction[:1]}'].reset_index()
            Dataset_Size = Data.Dataset_Size[0]
            TASK.append(f'{route}-{Direction}')
            DATASIZE.append(Dataset_Size)
            var = Data.Variance[0]
            Variance.append(var)




        # print(RESULT.columns)
        RMSE = list(RESULT.NAS_SCORE)
        Best_Index = RMSE.index(min(RMSE))
        # print(f'BEST MODEL for route {route}\t{Direction}\t SCORE = {min(RMSE)}')
        # print(f'Group = {group_no} - Best at {Best_Index}')
        arch_loss = RESULT[RESULT.Iteration == Best_Index].reset_index()
        print(f'Route {route}\t{Direction}\tSCORE = {min(RMSE)}\nDataset = {Dataset_Size}\tTrainable Param = {arch_loss.Total_Trainable_param[0]}')

        import ast

        neurons = arch_loss.Neurons_FF[0][1:-1]
        Neurons_FF.append(ast.literal_eval(neurons))

        neurons = arch_loss.Neurons_RNN[0][1:-1]
        Neurons_RNN.append(ast.literal_eval(neurons))

        neurons = arch_loss.Neurons_Combined[0][1:-1]
        Neurons_Combined.append(ast.literal_eval(neurons))

        Layers_FF.append(arch_loss.HiddenLayers_FF[0])

        Layers_RNN.append(arch_loss.HiddenLayers_RNN[0])

        Layers_Combined.append(arch_loss.HiddenLayers_Combined[0])

        Learning_Rate.append(arch_loss.LearningRate[0])
        Trainable_Param.append(arch_loss.Total_Trainable_param[0])

        ff_feature = arch_loss.Total_FF_Features[0]
        Total_FF_Feature.append(ff_feature)
        Preceding_trips.append(arch_loss.Preceeding_Trips[0])

print(TASK)

# plt.plot(TASK,Variance)
# plt.show()
# plt.plot(TASK,Trainable_Param)
# plt.show()

fig, ax = plt.subplots(3)

hp = 'Variance'
ax[0].plot(TASK,Variance)
ax[0].set(ylabel=f'{hp}')
ax[0].grid()
hp = 'Trainable Param'
ax[1].plot(TASK,Trainable_Param)
ax[1].set(ylabel=f'{hp}')
ax[1].grid()
hp = 'Dataset Size'
ax[2].plot(TASK,DATASIZE)
ax[2].set(ylabel=f'{hp}')
ax[2].grid()
plt.show()

Optimized_architecture = pd.DataFrame({'TASK':TASK,
                                       'DATASIZE':DATASIZE,
                                       'Variance':Variance,
                                       'TrainableParam':Trainable_Param,
                                       'Layers_FF':Layers_FF,
                                       'Neurons_FF':Neurons_FF,
                                       'Layers_RNN':Layers_RNN,
                                       'Neurons_RNN':Neurons_RNN,
                                       'Layers_Combined':Layers_Combined,
                                       'Neurons_Combined':Neurons_Combined,
                                       'Learning_Rate':Learning_Rate,
                                       'Total_FF_Feature':Total_FF_Feature,
                                       'Preceding_trips':Preceding_trips})

Optimized_architecture.to_csv(f'Results/LATEX/OptimizedArchitecture.csv',index=False)
