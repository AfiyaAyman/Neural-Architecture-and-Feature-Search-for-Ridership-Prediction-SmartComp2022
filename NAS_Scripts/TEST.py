import math
import pandas as pd
import ast
import numpy as np

def NAS_for_ALL():
    Path = f'Results/NEW/'

    iteration = 340
    df = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv')
    Sample = df[['Iteration', 'Total_Trainable_param', 'NAS_SCORE',
           'Prev_Solution']]

    iteration = 580
    df = pd.read_csv(f'{Path}NAS_AllTasks_{iteration}.csv')
    Iteration = list(Sample.Iteration)
    Total_Trainable_param = list(Sample.Total_Trainable_param)
    NAS_SCORE = list(Sample.NAS_SCORE)
    Prev_Solution = list(Sample.Prev_Solution)

    for i in range(len(df)):
        Iteration.append(340+i)
        Total_Trainable_param.append(df.Total_Trainable_param[i])
        NAS_SCORE.append(df.NAS_SCORE[i])
        Prev_Solution.append(df.Prev_Solution[i])

    Sample = pd.DataFrame({'Iteration':Iteration,
    'Total_Trainable_param':Total_Trainable_param,
    'NAS_SCORE':NAS_SCORE,
    'Prev_Solution':Prev_Solution,})

    print(len(Prev_Solution),len(Iteration))

    RMSE = list(Sample.NAS_SCORE)
    Best_Index = RMSE.index(min(RMSE))
    print(min(RMSE))
    print(Sample.Iteration[Best_Index])
    Sample.to_csv(f'Results/LATEX/NASoverALL.csv',index=False)



def MODEL_COMPARISON():
    df = pd.read_csv('../MODEL_COMPARISON_ALL.csv')
    print(df.columns)

    Optimal_Model = ['4_Inbound', '4_Outbound', '1_Inbound', '1_Outbound', '9_Inbound', '9_Outbound','2_Inbound', '2_Outbound', '7_Inbound', '7_Outbound', 'NAS_ALL']
    Dict = {'4_Inbound':[],
            '4_Outbound':[],
            '1_Inbound':[],
            '1_Outbound':[],
            '9_Inbound':[],
            '9_Outbound':[],
            '2_Inbound':[],
            '2_Outbound':[],
            '7_Inbound': [],
            '7_Outbound': [],
            }
    df['Scores_all_Folds'] = df['Scores_all_Folds'].apply(ast.literal_eval)

    for model in Optimal_Model:
        Optimal_route_dir = df[df.OPTIMAL_Route_DIR==model].reset_index()
        print(len(Optimal_route_dir))
        for i in range(len(Optimal_route_dir)):
            Dict[Optimal_route_dir.TASK[i]].append(round(Optimal_route_dir.SCORE[i],4))
    print(Dict)
    COMPARISON = pd.DataFrame.from_dict(Dict)

    COMPARISON['Optimal_Model'] = Optimal_Model
    print(COMPARISON)
    print(COMPARISON.columns)
    COMPARISON = COMPARISON[['Optimal_Model','4_Inbound', '4_Outbound', '1_Inbound', '1_Outbound', '9_Inbound',
           '9_Outbound',  '2_Inbound', '2_Outbound', '7_Inbound', '7_Outbound']]
    COMPARISON.to_csv("Model_Comparsion_Matrix_ALL.csv",index=False)
    COMPARISON.to_csv("../matrix.csv",index=False)



# NAS_for_ALL()
# MODEL_COMPARISON()






print('\n\n*****\n\n')
K = 32

current_solution = 2.05
prev_solution = 2
if current_solution<prev_solution:
    probability_switching = 1
else:
    probability_switching = math.exp((prev_solution-current_solution) * K)

print(round(probability_switching*100,2))

for i in range(0,100):
    current_solution = prev_solution + prev_solution*(i/100)
    probability_switching = math.exp((prev_solution - current_solution) * K)

    print(f'CurrentSolution = {round(current_solution,2)}\t Percentage = {i}% \tProbabilitySwitching = {round(probability_switching * 100, 2)}')

for i in range(0,100):
    current_solution = prev_solution + prev_solution*(i/100)
    probability_switching = min(1,math.exp((prev_solution - current_solution) * K))

    print(f'CurrentSolution = {round(current_solution,2)}\t Percentage = {i}% \tProbabilitySwitching = {round(probability_switching * 100, 2)}')
    PROBABILITIES_SWITCH = [probability_switching,max(0,1-probability_switching)]
    # print(f'PROBABILITIES_SWITCH = {PROBABILITIES_SWITCH}')
