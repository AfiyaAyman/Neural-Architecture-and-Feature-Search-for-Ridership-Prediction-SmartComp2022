import pandas as pd
import statistics
import tqdm
from ast import literal_eval
import datetime

apc_path = f'../Data_Acquisition/APC_CSV/'


Routes = ['33', '14', '4', '1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']

for r in Routes:

    routePath = f'{apc_path}Route_{r}'
    directions = ['Inbound', 'Outbound']
    for d in directions:
        Route_df= pd.read_csv(f'{routePath}/{d}_Route_{r}_TripBased_Samples.csv',low_memory =False)
        print(Route_df.columns)
        print(Route_df.Trip_Start_Time)


        cols = ['Prev_Trip_Max_Occupancy', 'Prev_Trip_Median_Occupancy',
           'Prev_Time_Diff']
        for col in cols:
            Route_df[col] = Route_df[col].apply(literal_eval)

        Prev_Trip_Max_Occupancy = {1:[],2:[],3:[],4:[],5:[],6:[],7:[],8:[],9:[],10:[]}
        Prev_Trip_Med_Occupancy = {1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: [], 10: []}
        Prev_Trip_TimeDifference = {1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: [], 10: []}
        tmp = []
        for prev_max_occu in Route_df.Prev_Trip_Max_Occupancy:
            for i in range(len(prev_max_occu)):
                Prev_Trip_Max_Occupancy[i+1].append(prev_max_occu[i])
            for j in range(len(prev_max_occu)+1,11):
                Prev_Trip_Max_Occupancy[j].append(0)
        for prev_median_occu in Route_df.Prev_Trip_Median_Occupancy:
            for i in range(len(prev_median_occu)):
                Prev_Trip_Med_Occupancy[i+1].append(prev_median_occu[i])
            for j in range(len(prev_median_occu)+1,11):
                Prev_Trip_Med_Occupancy[j].append(0)

        for prev_time_diff in Route_df.Prev_Time_Diff:
            for i in range(len(prev_time_diff)):
                Prev_Trip_TimeDifference[i+1].append(prev_time_diff[i])
            for j in range(len(prev_time_diff)+1,11):
                Prev_Trip_TimeDifference[j].append(1440)


        print(Prev_Trip_Med_Occupancy)
        print(Prev_Trip_Max_Occupancy)
        max_occu = pd.DataFrame.from_dict(Prev_Trip_Max_Occupancy)
        for i in range(1,11):
            max_occu.rename(columns={i: f'Previous_Trip_{i}_Max_Occupancy'}, inplace=True)

        med_occu = pd.DataFrame.from_dict(Prev_Trip_Med_Occupancy)
        for i in range(1,11):
            med_occu.rename(columns={i: f'Previous_Trip_{i}_Median_Occupancy'}, inplace=True)

        time_diff = pd.DataFrame.from_dict(Prev_Trip_TimeDifference)
        for i in range(1,11):
            time_diff.rename(columns={i: f'Previous_Trip_{i}_TimeDifference'}, inplace=True)


        for col in max_occu.columns:
            Route_df[col] = max_occu[col]
        for col in med_occu.columns:
            Route_df[col] = med_occu[col]
        for col in time_diff.columns:
            Route_df[col] = time_diff[col]


        print(Route_df.columns)

        extra_col = ['max_Date_Time', 'min_Date_Time', 'Prev_Trip_Max_Occupancy', 'Prev_Trip_Median_Occupancy','Prev_Time_Diff' ]
        for col in Route_df.columns:
            if col in extra_col:
                Route_df=Route_df.drop(col,axis=1)

        Route_df.to_csv(f'{routePath}/{d}_Route_{r}_samples_with_prev_trip_data.csv',index=False)





