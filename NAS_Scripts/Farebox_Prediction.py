import pandas as pd
import ast
import numpy as np
import math
import matplotlib.pyplot as plt

Result_wo_NAS = pd.read_csv(f'../FareBox/Results/SingleTaskPredictionResults.csv')

SCORE = []

for rmse in Result_wo_NAS.RMSE:
    rmse = rmse.replace('[','')
    rmse = rmse.replace(']', '')
    rmse = rmse.split(',')
    rmse_score = []
    for r in rmse:
        r = float(r)
        r = math.sqrt(r)
        rmse_score.append(r)
    SCORE.append(np.mean(rmse_score))

Result_wo_NAS['Score'] = SCORE
# print(SCORE[:5])
# exit(0)
# Result_wo_NAS.to_csv(f'../FareBox/Results/SingleTaskPredictionResults.csv',index=False)

def plot_mse_atSwitch(df,idx):
    fig, ax = plt.subplots(2)

    hp = 'RMSE [all models]'
    ax[0].plot(df.Iteration, df.MAX_Occu_MSE)
    score = list(df.MAX_Occu_MSE)
    ax[0].plot(df.Iteration, df.MAX_Occu_MSE, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
             label="min")
    ax[0].plot(df.Iteration, df.MAX_Occu_MSE, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
             label="max")
    ax[0].plot(SingleScore[idx],marker="*", markersize=15,
               label="wo NAS")
    ax[0].set(ylabel=f'{hp}')
    ax[0].grid()
    hp = 'RMSE [not discarded models]'
    ax[1].plot(df.Iteration, df.Prev_Solution)
    score = list(df.Prev_Solution)
    ax[1].plot(df.Iteration, df.Prev_Solution, markevery=[score.index(min(score))], ls="", marker="o", markersize=10,
             label="min")
    ax[1].plot(df.Iteration, df.Prev_Solution, markevery=[score.index(max(score))], ls="", marker="*", markersize=10,
             label="max")
    ax[1].plot(SingleScore[idx],marker="*", markersize=15,
               label="wo NAS")
    ax[1].set(ylabel=f'{hp}')
    ax[1].grid()

    plt.show()



iterations = [270,120,210,120]
route = [56.0,55.0,52.0,22.0]
# SingleScore = [15.661022865272399, 13.119879665727655, 11.702171271858312, 9.23496121304784]
SingleScore = [23.343204589544214, 22.553710276032586, 16.756423753133816, 13.516565179793819]

min_task_groups = 8
# iterations = [75,50]
for idx,r in enumerate(route):
    iter = iterations[idx]
    df = pd.read_csv(f'../FareBox/Results/Nashville_Route_{r}_{iter}.csv')
    # print(df.columns)
    plot_mse_atSwitch(df, idx)