import pandas as pd
import statistics
import tqdm
from datetime import datetime, timedelta

# Path = '../Dataset/FinalRouteData/'

apc_path = f'../Data_Acquisition/APC_CSV/'

Routes = ['33','14', '4', '1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']
# Routes= [ '33']
for r in Routes:
    print(f'Processing Route {r}')
    routePath = f'{apc_path}Route_{r}'

    Problematic_trips = 0
    '''
    Route_df = pd.read_csv(f'{routePath}/Route_{r}_bus_occupancy.csv', low_memory=False)

    # Route_df = pd.read_csv(f'{Path}Route_{r}_Chattanooga_bus_occupancy_wo.csv',low_memory=False)
    # trip = Route_df[Route_df['survey_date']=='2019-04-22']
    # trip = Route_df[Route_df.trip_id == 134341]

    # print(Route_df.trip_id.unique())
    # print(len(Route_df.trip_id.unique()))
    # print(len(Route_df))

    # X = Route_df.groupby(['trip_id', 'trip_start_time','time_actual_arrive']).size().reset_index().rename(columns={0: 'count'})
    # X.to_csv(f'{routePath}/TripsCount_w_StartTime.csv',index=False)
    # exit(0)

    Route_df['time_actual_arrive'] = pd.to_datetime(Route_df['time_actual_arrive'])
    Route_df['trip_start_time'] = pd.to_datetime(Route_df['trip_start_time'])
    print(Route_df['time_actual_arrive'])
    print(Route_df['trip_start_time'])


    trip_end_time = []
    ACTUAL_ARRIVAL_Datetime = []
    for s in tqdm.tqdm(range(len(Route_df.first_last_stop))):
        if Route_df.first_last_stop[s] == 3:
            trip_end_time.append(Route_df.time_actual_arrive[s])
            if (Route_df.time_actual_arrive[s] - Route_df.trip_start_time[s]).total_seconds() / 60<0:
                print(f'Here Negative = {Route_df.trip_start_time[s], Route_df.time_actual_arrive[s]}')
                if datetime.strptime(str(Route_df.time_actual_arrive[s]), '%Y-%m-%d %H:%M:%S').time() != datetime.min.time():
                    trip_ET = Route_df.time_actual_arrive[s] + timedelta(days=1)
                    print(trip_ET)
                    exit(0)
                    ACTUAL_ARRIVAL_Datetime.append(trip_ET)
                else:
                    ACTUAL_ARRIVAL_Datetime.append(Route_df.time_actual_arrive[s])
            else:
                ACTUAL_ARRIVAL_Datetime.append(Route_df.time_actual_arrive[s])
        else:
            trip_end_time.append('')
            ACTUAL_ARRIVAL_Datetime.append(Route_df.time_actual_arrive[s])
    print(len(trip_end_time),len(Route_df))

    Route_df['trip_end_time'] = trip_end_time
    print(len(Route_df),len(ACTUAL_ARRIVAL_Datetime))
    # Route_df['ACTUAL_ARRIVAL_Datetime'] = ACTUAL_ARRIVAL_Datetime
    Route_df.to_csv(f'{routePath}/Route_{r}_bus_occupancy_fixed_datetime.csv',index=False)
    # exit(0)
    # Route_df.to_csv(f'{routePath}/Sample.csv', index=False)
    # exit(0)
    '''

    Route_df = pd.read_csv(f'{routePath}/Route_{r}_bus_occupancy.csv',low_memory=False)
    print(Route_df.columns)

    Route_df['time_actual_arrive'] = pd.to_datetime(Route_df['time_actual_arrive'])
    Route_df['trip_start_time'] = pd.to_datetime(Route_df['trip_start_time'])
    Route_df['survey_date'] = pd.to_datetime(Route_df['survey_date']).dt.date

    print(f'passengers_in : {any(Route_df.passengers_in < 0)}')
    Route_df.loc[Route_df['passengers_in'] < 0, 'passengers_in'] = 0
    print(f'passengers_in : {any(Route_df.passengers_in < 0)}')


    TRIP_IDs = []
    Dates = []
    Direction_ID = []
    Trip_Start_Time = []
    Trip_End_Time = []
    TotalStops = []



    UniqueDates = sorted(Route_df.survey_date.unique())

    # Problematic_trips = 0
    Duration = []
    for date in tqdm.tqdm(UniqueDates):
        temp_df = Route_df[Route_df.survey_date == date].reset_index()

        UniqueTrips = temp_df.trip_id.unique()
        # print(len(UniqueTrips))

        tmp_trip_id = []
        tmp_direction = []
        print(date,UniqueTrips)


        for trip in UniqueTrips:
            tmp_trip_id.append(trip)

            date_trip_df = temp_df[temp_df.trip_id == trip].reset_index()
            date_trip_df.to_csv(f'{routePath}/Temp_file.csv')


            d = date_trip_df.direction_name.unique()
            total_stops = len(date_trip_df)


            for timpoint in range(len(date_trip_df)):
                if date_trip_df.first_last_stop[timpoint] == 1:
                    trip_start_time = date_trip_df.trip_start_time[timpoint]
                if date_trip_df.first_last_stop[timpoint] == 3:
                    trip_end_time = date_trip_df.time_actual_arrive[timpoint]

            if str(trip_end_time)=='NaT':
                # print(Duration)
                if len(Duration)==0:
                    avg_trip = 15
                else:
                    avg_trip = int(sum(Duration) / len(Duration))
                trip_end_time = trip_start_time + timedelta(minutes=avg_trip)

            dateTimeDifference = trip_end_time-trip_start_time

            Duration.append(dateTimeDifference.total_seconds() / 60)

            if dateTimeDifference.total_seconds() / 60 <0:
                Problematic_trips+=1

                if trip_end_time<trip_start_time:
                    avg_trip = int(sum(Duration)/len(Duration))
                    trip_end_time = trip_start_time+timedelta(minutes=avg_trip)
                elif datetime.strptime(str(trip_end_time),'%Y-%m-%d %H:%M:%S').time()==datetime.min.time():
                    print(
                        f'Trip Duration = {dateTimeDifference.total_seconds() / 60} minutes \t Trip Start Time = {trip_start_time}\t Trip End Time = {trip_end_time}\t{trip}')

                    trip_end_time = trip_start_time+timedelta(minutes=avg_trip)
                    # exit(0)
                else:
                    # print(f'\n\n{trip_start_time} - {trip_end_time}')
                    print(f'Trip Duration = {dateTimeDifference.total_seconds() / 60} minutes \t Trip Start Time = {trip_start_time}\t Trip End Time = {trip_end_time}\t{trip}')

                    trip_end_time = trip_end_time + timedelta(days=1)
            Dates.append(date)
            TRIP_IDs.append(trip)

            Trip_Start_Time.append(trip_start_time)
            Trip_End_Time.append(trip_end_time)
            TotalStops.append(total_stops)
            Direction_ID.append(d[0])
    print(f'Problematic Trips = {Problematic_trips}')
    print(len(Trip_Start_Time),len(Trip_End_Time),len(Direction_ID),len(Dates),len(TRIP_IDs))

    DF = pd.DataFrame({'Date':Dates,
                       "TRIP_IDs": TRIP_IDs,
                      "Direction_ID": Direction_ID,
                      "Trip_Start_Time": Trip_Start_Time,
                      "Trip_End_Time": Trip_End_Time,
                      "TotalStops": TotalStops
                       })

    DF.to_csv(f'{routePath}/Route_{r}_TripStartEnd.csv', index=False)

