import pandas as pd
import statistics
import tqdm
import random
from datetime import datetime, timedelta

apc_path = f'../Data_Acquisition/APC_CSV/'
Routes = ['33', '14', '4', '1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']

for r in Routes:
    routePath = f'{apc_path}Route_{r}'
    Route_df = pd.read_csv(f'{routePath}/Route_{r}_bus_occupancy.csv',low_memory=False)

    Route_df['Date_Time'] = pd.to_datetime(Route_df['time_actual_arrive'], infer_datetime_format=True)

    UniqueTrips = sorted(Route_df.trip_id.unique())


    print(f'Occupancy : {any(Route_df.passengers_in < 0)}')
    Route_df.loc[Route_df['passengers_in'] < 0, 'passengers_in'] = 0
    print(f'Occupancy : {any(Route_df.passengers_in < 0)}')
    print(f'passengers_on : {any(Route_df.passengers_on < 0)}')
    Route_df.loc[Route_df['passengers_on'] < 0, 'passengers_on'] = 0
    print(f'passengers_on : {any(Route_df.passengers_on < 0)}')
    print(f'passengers_off : {any(Route_df.passengers_off < 0)}')
    Route_df.loc[Route_df['passengers_off'] < 0, 'passengers_off'] = 0
    print(f'passengers_off : {any(Route_df.passengers_off < 0)}')

    Trip_Start_End = pd.read_csv(f'{routePath}/Route_{r}_TripStartEnd.csv',low_memory=False)
    print(Trip_Start_End.columns)
    Trip_Start_End['Trip_Start_Time'] = pd.to_datetime(Trip_Start_End['Trip_Start_Time'], infer_datetime_format=True)
    Trip_Start_End['Trip_End_Time'] = pd.to_datetime(Trip_Start_End['Trip_End_Time'], infer_datetime_format=True)



    Dates = []
    TRIP_IDs = []
    Direction_ID = []
    Trip_Start_Time = []
    Trip_End_Time = []
    TotalStops = []
    Stop_Lat = []
    Stop_Long = []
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
    Stop = []
    Length_Zero = 0
    for trip in tqdm.tqdm(UniqueTrips):

        TRIP_IDs.append(trip)

        temp_df = Route_df[Route_df.trip_id == trip].reset_index()

        tmp_max_occu = []
        tmp_min_occu = []
        tmp_max_stop = []
        tmp_min_stop = []

        tmp_max_bc = []
        tmp_min_bc = []
        tmp_max_ac = []
        tmp_min_ac = []

        tmp_median_occu = []
        tmp_median_bc = []
        tmp_median_ac = []

        tmp_trip_id = []
        tmp_direction = []
        tmp_tripStartTime = []
        tmp_tripEndTime = []
        tmp_totalStops = []
        tmp_stop_lat = []
        tmp_stop_lon = []
        tmp_wkday_sch = []
        tmp_wkend_sch = []
        tmp_max_date_time = []
        tmp_min_date_time = []
        tmp_schedule = []
        UniqueDates = sorted(temp_df.survey_date.unique())
        for date in UniqueDates:
            temp_Trip_Start_End = Trip_Start_End[(Trip_Start_End.TRIP_IDs == trip) & (Trip_Start_End.Date == date)].reset_index()

            if len(temp_Trip_Start_End)==0:
                continue
            date_trip_df = temp_df[(temp_df.Date_Time >= temp_Trip_Start_End.Trip_Start_Time[0]) & (temp_df.Date_Time <= temp_Trip_Start_End.Trip_End_Time[0])].reset_index()

            if len(date_trip_df)==0:
                date_trip_df = temp_df[temp_df.survey_date == date].reset_index()

                Length_Zero+=1

            tmp_occupancy = []
            tmp_stop = []
            tmp_datetime = []
            tmp_board = []
            tmp_alight = []

            stopseq = list(date_trip_df.sort_order)
            min_index = stopseq.index(min(stopseq))
            max_index = stopseq.index(max(stopseq))
            stop = random.choice(list(date_trip_df.stop_id))


            total_stops = temp_Trip_Start_End.TotalStops[0]

            for i in range(len(date_trip_df)):

                dir = temp_df.direction_name[i]
                tmp_occupancy.append(temp_df.passengers_in[i])
                tmp_board.append(temp_df.passengers_on[i])
                tmp_alight.append(temp_df.passengers_off[i])
                tmp_datetime.append(temp_df.Date_Time[i])

            tmp_direction.append(dir)
            tmp_totalStops.append(total_stops)
            tmp_tripStartTime.append(temp_Trip_Start_End.Trip_Start_Time[0])
            tmp_tripEndTime.append(temp_Trip_Start_End.Trip_End_Time[0])
            tmp_stop.append(stop)
            # tmp_stop_lon.append(stop_lon)
            tmp_max_occu.append(max(tmp_occupancy))
            tmp_min_occu.append(min(tmp_occupancy))
            tmp_max_bc.append(max(tmp_board))
            tmp_min_bc.append(min(tmp_board))
            tmp_max_ac.append(max(tmp_alight))
            tmp_min_ac.append(min(tmp_alight))
            tmp_median_occu.append(statistics.median(tmp_occupancy))
            tmp_median_bc.append(statistics.median(tmp_board))
            tmp_median_ac.append(statistics.median(tmp_alight))
            max_index = tmp_occupancy.index(max(tmp_occupancy))
            tmp_max_date_time.append(tmp_datetime[max_index])

        Dates.append(UniqueDates)
        # TRIP_IDs.append(tmp_trip_id)
        max_occupancy.append(tmp_max_occu)
        min_occupancy.append(tmp_min_occu)
        median_occupancy.append(tmp_median_occu)

        max_board_count.append(tmp_max_bc)
        min_board_count.append(tmp_min_bc)
        median_board_count.append(tmp_median_bc)

        max_alight_count.append(tmp_max_ac)
        min_alight_count.append(tmp_min_ac)
        median_alight_count.append(tmp_median_ac)

        max_occupancy_at_Stop.append(tmp_max_stop)
        min_occupancy_at_Stop.append(tmp_min_stop)

        max_Date_Time.append(tmp_max_date_time)
        min_Date_Time.append(tmp_min_date_time)

        Direction_ID.append(tmp_direction)
        Trip_Start_Time.append(tmp_tripStartTime)
        Trip_End_Time.append(tmp_tripEndTime)
        TotalStops.append(tmp_totalStops)
        Stop.append(tmp_stop)
        Stop_Lat.append(tmp_stop_lat)
        Stop_Long.append(tmp_stop_lon)


    print(len(Trip_Start_Time),len(TotalStops),len(max_Date_Time),len(Trip_Start_Time))
    print(len(max_occupancy_at_Stop),len(Dates),len(TRIP_IDs),len(Direction_ID),len(Stop_Lat),len(Stop_Long))
    print(f'Length_Zero = {Length_Zero}')
    DF = pd.DataFrame({"Dates": Dates,
                       "TRIP_IDs": TRIP_IDs,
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


    DF.to_csv(f'{routePath}/Route_{r}_TripBasedData.csv', index=False)

