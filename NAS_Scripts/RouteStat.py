import pandas as pd
import matplotlib.pyplot as plt

Path = '../Dataset/APC_CSV/DATA/'
df=pd.read_csv(f'{Path}Task_Information.csv')
print(df.columns)

fig = plt.figure()
ax = df['Dataset_Size'].plot(kind="bar", color='red', alpha=0.3)

ax2 = ax.twinx()
ax2.plot(ax.get_xticks(), df['Avg_Occupancy'], c='black', linewidth=2)

# ax3 = ax.twinx()
# ax3.plot(ax.get_xticks(), df['Variance'], marker = '*', c='green', linewidth=2)

ax.set_xticklabels(df['Task_Name'], rotation=90)
ax.set_ylim(0,1.05 * df["Dataset_Size"].max())
ax2.set_ylim(0, 1.2 * df["Avg_Occupancy"].max())
ax.set_ylabel('Dataset', color='navy', size=13)
ax2.set_ylabel('Avg_Occupancy', color='b', size=13)
# ax3.set_ylabel('Variance', color='g', size=13)
ax2.grid(False)

ax.legend(['Training Samples '], loc=2)

ax2.legend(['Avg_Occupancy'], loc=0)
# ax3.legend(['Variance'], loc=1)

# ax.set_xlabel("Questions per Month from May 2015 - August 2019", size=13)
# plt.title("Questions Per Month from May 2015 - August 2019")

plt.show()