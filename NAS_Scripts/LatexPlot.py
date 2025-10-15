import pandas as pd
Routes = [4,1,9,2,7]
SCRATCH_Iterations = \
                {'1-I': 6000,
              '1-O': 6000,
              '2-I': 6000,
              '2-O': 6000,
              '4-I': 6000,
              '4-O': 4680,
              '7-I': 6000,
              '7-O': 6000,
              '9-I': 6000,
              '9-O': 6000,}

Initial_Iterations = {'1-I': 6000,
              '1-O': 4520,
              '2-I': 6000,
              '2-O': 6000,
              '4-I': 1080,
              '4-O': 3100,
              '7-I': 5640,
              '7-O': 6000,
              '9-I': 3960,
              '9-O': 6000,}


Iterations = {
              '1-I': 6000,
              '1-O': 2960,
              '2-I': 6000,
              '2-O': 5100,
              '4-I': 6000,
              '4-O': 6000,
              '7-I': 6000,
              '7-O': 6000,
              '9-I': 5960,
              '9-O': 6000,

              }
Second_Iterations = {
# '1-I': 3040,
    '1-I':560,#better
                '1-O': 2820,#better
# '1-O': 2300,
    '4-I':340,
    '2-I':5820,
              '9-I': 3620, #better
              # '9-O': 5600,
                '9-O': 1860#Better
              }
Path = f'Results/NEW/'
Directions = ['In', 'Out']

TASK = []
NASFromScratch = []
NASFromBest = []
Scratch_Iter = []
Final_Iter = []
for route in Routes:
    # if route == 9:
    #     Directions = ['Inbound']
    # else:
    #     Directions = ['Inbound', 'Outbound']
    for Direction in Directions:
        i = Routes.index(route)

        scratch_iteration = SCRATCH_Iterations[f'{route}-{Direction[:1]}']
        SCRATCH = pd.read_csv(f'{Path}SCRATCH/SCRATCH_{Direction}bound_Route_{route}_{scratch_iteration}.csv')

        iteration = Iterations[f'{route}-{Direction[:1]}']
        df = pd.read_csv(f'{Path}Final/{Direction}bound_Route_{route}_{iteration}.csv')

        RMSE = list(SCRATCH.NAS_SCORE)
        Best_Index = RMSE.index(min(RMSE))
        # print(f'From SCRATCH\tRoute = {route} Direction = {Direction} Iteration = {scratch_iteration}\t SCORE = {min(list(SCRATCH.NAS_SCORE))} Iteration = {SCRATCH.Iteration[Best_Index]}')
        RMSE = list(SCRATCH.NAS_SCORE)
        SCRATCH_Best_Index = RMSE.index(min(RMSE))

        RMSE = list(df.NAS_SCORE)
        Best_Index = RMSE.index(min(RMSE))
        # print(f'From Best\t\tRoute = {route} Direction = {Direction} Iteration = {iteration}\t SCORE = {min(list(df.NAS_SCORE))} Iteration = {df.Iteration[Best_Index]}')
        # print('\n')

        TASK.append(f'{route}{Direction}')
        NASFromScratch.append(min(list(SCRATCH.NAS_SCORE)))
        NASFromBest.append(min(list(df.NAS_SCORE)))

        Scratch_Iter.append(min(list(SCRATCH.NAS_SCORE)))
        Final_Iter.append(min(list(df.NAS_SCORE)))
        print(f'{route}-{Direction} & {round(min(list(SCRATCH.NAS_SCORE)),3)} & {round((SCRATCH.Iteration[SCRATCH_Best_Index]/6000)*100,2)}& {round(min(list(df.NAS_SCORE)),3)} & {round((df.Iteration[Best_Index]/6000)*100,2)}\\\\ \hline')
print(TASK)
import numpy as np
print(np.mean(Scratch_Iter))
print(np.mean(Final_Iter))
Score_from_Overall_NAS = []

COMPARISON = pd.read_csv("Model_Comparsion_Matrix_2.csv")

for i in COMPARISON.OVER_ALLTASK_SCORE:
    Score_from_Overall_NAS.append(i)

print(len(Score_from_Overall_NAS))
TASK = ['4 In', '4 Out', '1 In', '1 Out', '9 In', '9 Out', '2 In', '2 Out', '7 In', '7 Out']
Result = pd.DataFrame({'Task':TASK,
                       'NASFromScratch':NASFromScratch,
                       'NASFromBest':NASFromBest,
                       'ScoreOverallNAS':Score_from_Overall_NAS
                       })
Result.to_csv(f'Results/LATEX/Comparison_from_Scratch.csv',index=False)
exit(0)
NASFromScratch = []
Score_from_Overall_NAS = []
NAS_Specific = []

Dict = {'4In': [],
        '4Out': [],
        '1In': [],
        '1Out': [],
        '9In': [],
        '9Out': [],
        '7In': [],
        '7Out': [],
        '2In': [],
        '2Out': []}
for t in Dict.keys():
    data = Result[Result.Task == t].reset_index()


    Dict[t].append(data.ScoreOverallNAS[0])
    Dict[t].append(data.NASFromScratch[0])
    Dict[t].append(data.NASFromBest[0])

    # NASFromScratch.append(data.NASFromScratch[0])
    # Score_from_Overall_NAS.append(data.NASFromBest[0])
    # NAS_Specific.append(data.ScoreOverallNAS[0])
    # t = t.split()

data = pd.DataFrame.from_dict(Dict)
data['Scores'] = ['OptimizedOverall','HandDesigned', 'TaskSpecific']
print(data.columns)
# exit(0)
data = data[['Scores','4In', '4Out', '1In', '1Out', '9In', '9Out', '7In', '7Out', '2In',
       '2Out']]
data.to_csv(f'Results/LATEX/Task_SCORES.csv',index=False)

