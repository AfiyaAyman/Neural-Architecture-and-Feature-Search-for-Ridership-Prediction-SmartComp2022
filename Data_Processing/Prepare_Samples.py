import pandas as pd
import statistics
import tqdm
from ast import literal_eval
import datetime


apc_path = f'../Data_Acquisition/APC_CSV/'
Routes = ['33', '14', '4', '1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']

for r in Routes:

    routePath = f'{apc_path}Route_{r}'
    Route_df= pd.read_csv(f'{routePath}/Route_{r}_TripBasedData.csv',low_memory =False)

    print(Route_df.columns)

    Dates = []
    TRIP_ID = []
    Direction_ID = []
    Trip_Start_Time = []
    Trip_End_Time = []
    TotalStops = []
    Stop = []
    Stop_Long = []

    # RemainingStops = []
    max_occupancy = []
    min_occupancy = []
    median_occupancy = []
    max_occupancy_at_Stop = []
    min_occupancy_at_Stop = []
    max_board_count = []
    min_board_count = []
    max_alight_count = []
    min_alight_count = []
    median_board_count = []
    median_alight_count = []
    max_Date_Time = []
    min_Date_Time = []
    Schedule = []

    cols = ['Dates', 'Direction_ID', 'TotalStops','Stop',
           'max_occupancy', 'median_occupancy',
            'max_board_count', 'median_board_count',
            'max_alight_count', 'median_alight_count']


    for col in cols:
        print(col)
        Route_df[col] = Route_df[col].apply(literal_eval)

    time_col = ['Trip_Start_Time', 'Trip_End_Time']

    for i in range(len(Route_df)):
        for col in time_col:
            dt = Route_df[col][i]
            dt = dt.replace('Timestamp(','')
            dt = dt.replace(')', '')

            dt = dt.replace('[', '')
            dt = dt.replace(']', '')
            dt = dt.split(', ')

            for j in dt:
                j = j.replace("'", "")
                if col == 'Trip_Start_Time':
                    Trip_Start_Time.append(j)
                    TRIP_ID.append(Route_df['TRIP_IDs'][i])
                    Stop.append(Route_df['Stop'][i][0])
                if col == 'Trip_End_Time':
                    Trip_End_Time.append(j)


    for i in tqdm.tqdm(range(len(Route_df))):
        for col in cols:
            if col == 'Dates':
                for j in Route_df[col][i]:
                    Dates.append(j)
            if col == 'Direction_ID':
                for j in Route_df[col][i]:
                    Direction_ID.append(j)
            if col == 'TotalStops':
                for j in Route_df[col][i]:
                    TotalStops.append(j)
            if col == 'max_occupancy':
                for j in Route_df[col][i]:
                    max_occupancy.append(j)
            if col == 'median_occupancy':
                for j in Route_df[col][i]:
                    median_occupancy.append(j)
            if col == 'max_board_count':
                for j in Route_df[col][i]:
                    max_board_count.append(j)
            if col == 'median_board_count':
                for j in Route_df[col][i]:
                    median_board_count.append(j)
            if col == 'max_alight_count':
                for j in Route_df[col][i]:
                    max_alight_count.append(j)
            if col == 'median_alight_count':
                for j in Route_df[col][i]:
                    median_alight_count.append(j)


    print(len(min_occupancy_at_Stop),len(max_board_count),len(max_Date_Time),len(Trip_Start_Time),len(Trip_End_Time),len(Dates),len(Stop))

    DF = pd.DataFrame({"Dates": Dates,
                       "TRIP_IDs": TRIP_ID,
                       "Direction_ID": Direction_ID,
                       "Trip_Start_Time": Trip_Start_Time,
                       "Trip_End_Time": Trip_End_Time,
                       "TotalStops": TotalStops,
                       "Stop": Stop,
                       "max_occupancy": max_occupancy,
                       "median_occupancy": median_occupancy,
                       "max_board_count": max_board_count,
                       "median_board_count": median_board_count,
                       "max_alight_count": max_alight_count,
                       "median_alight_count": median_alight_count})

    print(len(DF))
    Inbound = (DF[DF.Direction_ID == 'INBOUND'])
    Route_Path = f'Route_{r}'
    import os

    routePath = f'{apc_path}Route_{r}'
    if not os.path.exists(routePath):
        os.makedirs(routePath)

    Inbound = Inbound.sort_values(['Trip_Start_Time'], ascending=True)
    Inbound.to_csv(f'{apc_path}{Route_Path}/Inbound_Trips.csv',index=False)

    Outbound = (DF[DF.Direction_ID == 'OUTBOUND'])
    Outbound = Outbound.sort_values(['Trip_Start_Time'], ascending=True)
    Outbound.to_csv(f'{apc_path}{Route_Path}/Outbound_Trips.csv',index=False)
    directions = ['Inbound','Outbound']
    for d in directions:
        DF = pd.read_csv(f'{apc_path}{Route_Path}/{d}_Trips.csv',low_memory=False)

        DF['Trip_Start_Time'] = pd.to_datetime(DF['Trip_Start_Time'], dayfirst=False)
        DF['Trip_End_Time'] = pd.to_datetime(DF['Trip_End_Time'], dayfirst=False)

        DF['Month_int'] = DF['Trip_Start_Time'].dt.month
        DF['Day_of_Week'] = DF['Trip_Start_Time'].dt.weekday
        DF['Date_Month']=DF['Trip_Start_Time'].dt.day
        Month = []
        month_31 = [1,3,5,7,8,10,12]
        month_30 = [4,6,9,11]
        for m in range(len(DF.Date_Month)):
            if DF.Month_int[m] in month_30:
                frac = DF.Date_Month[m] / 30
            if DF.Month_int[m] in month_31:
                frac = DF.Date_Month[m] / 31
            else:
                frac = DF.Date_Month[m] / 28
            month = DF.Month_int[m] + frac - 1
            Month.append(month)

        DF['Month'] = Month
        DF['date_only'] = DF['Trip_Start_Time'].dt.date
        DF['Hour'] = DF['Trip_Start_Time'].dt.hour
        DF['Minute'] = DF['Trip_Start_Time'].dt.minute

        Time_of_Day = []
        for m in range(len(DF.Minute)):
            frac = DF.Minute[m] / 60
            tod = DF.Hour[m] + frac
            Time_of_Day.append(tod)
        DF['Time_of_Day'] = Time_of_Day


        Remaining_Stops_till_Destination = []

        Prev_Trip_Max_Occupancy = []
        Prev_Trip_Median_Occupancy = []
        Prev_Time_Diff = []
        UniqueDates = sorted(DF.date_only.unique())

        for date in tqdm.tqdm(UniqueDates):
            temp_DateBased_DF = DF[DF.date_only==date].reset_index()

            import numpy as np
            temp_DateBased_DF['Start_Timestamp'] = temp_DateBased_DF.Trip_Start_Time.values.astype(np.int64) // 10 ** 9

            temp_DateBased_DF['End_Timestamp'] = temp_DateBased_DF.Trip_End_Time.values.astype(np.int64) // 10 ** 9
            temp_DateBased_DF = temp_DateBased_DF.sort_values('Start_Timestamp')

            temp_DateBased_DF.to_csv(f'{apc_path}{Route_Path}/{r}_tempdf.csv')

            for i in range(len(temp_DateBased_DF)):
                starting_hour = temp_DateBased_DF.Hour[0]

                trip_start_time = temp_DateBased_DF.Start_Timestamp[i]
                temp_max_occupancy = []
                temp_median_occupancy = []
                temp_timeDiff = []

                if temp_DateBased_DF.Hour[i] > starting_hour:
                    j = i - 1
                    while j >= 0:
                        prev_trip_end_time= temp_DateBased_DF.End_Timestamp[j]
                        TD = (trip_start_time-prev_trip_end_time)/3600
                        if (TD*3600) / 60 >= 30:
                            temp_max_occupancy.append(temp_DateBased_DF.max_occupancy[j])
                            temp_median_occupancy.append(temp_DateBased_DF.median_occupancy[j])
                            temp_timeDiff.append((TD*3600) / 60)

                        if len(temp_max_occupancy) == 10:
                            break
                        j = j - 1
                    Prev_Trip_Max_Occupancy.append(temp_max_occupancy)
                    Prev_Trip_Median_Occupancy.append(temp_median_occupancy)
                    Prev_Time_Diff.append(temp_timeDiff)

                else:
                    Prev_Trip_Max_Occupancy.append(temp_max_occupancy)
                    Prev_Trip_Median_Occupancy.append(temp_median_occupancy)
                    Prev_Time_Diff.append(temp_timeDiff)


        print(len(Prev_Trip_Median_Occupancy),len(Prev_Trip_Max_Occupancy),len(Prev_Time_Diff))

        DF['Prev_Trip_Max_Occupancy'] = Prev_Trip_Max_Occupancy
        DF['Prev_Trip_Median_Occupancy'] = Prev_Trip_Median_Occupancy
        DF['Prev_Time_Diff'] = Prev_Time_Diff

        DF = DF.sort_values(['Trip_Start_Time'], ascending=True)
        DF.to_csv(f'{apc_path}{Route_Path}/{d}_Route_{r}_TripBased_Samples.csv', index=False)
