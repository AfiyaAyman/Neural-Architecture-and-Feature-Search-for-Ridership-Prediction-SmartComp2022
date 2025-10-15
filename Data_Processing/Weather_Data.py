from Header import *
import pickle5 as pickle
import pandas as pd
import tqdm
import geopy.distance
# import
Weather_Filepath = '../Dataset/Weather/'
apc_path = f'../Data_Acquisition/APC_CSV/'
Routes = ['33', '14', '4','1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']

def getting_stop_location():
    stop_df = pd.read_csv(f'{apc_path}carta_gtfs_stops.csv')

    stop_loc = {}
    for s in range(len(stop_df)):
        if stop_df.stop_id[s] not in stop_loc:
            loc = str(stop_df.geometry[s])
            loc = loc.replace('POINT (', '')
            loc = loc.replace(')', '')
            loc = loc.split(' ')

            stop_loc.update({stop_df.stop_id[s]: {'stop_longitude': float(loc[0]), 'stop_latitude': float(loc[1])}})


    length = {}
    for r in Routes:

        routePath = f'{apc_path}Route_{r}'
        directions = ['Inbound', 'Outbound']
        for d in directions:
            Route_df = pd.read_csv(f'{routePath}/{d}_Route_{r}_samples_with_prev_trip_data.csv', low_memory=False)
            length.update({f'{r}_{d}': len(Route_df)})
            stop_lat = []
            stop_long = []
            NF = 0
            t = []

            for s in Route_df.Stop:

                if s in stop_loc.keys():
                    stop_lat.append(stop_loc[s]['stop_latitude'])
                    stop_long.append(stop_loc[s]['stop_longitude'])
                else:
                    NF += 1
                    if len(stop_lat) == 0:
                        stop_lat.append(stop_loc[1351]['stop_latitude'])
                        stop_long.append(stop_loc[1351]['stop_longitude'])
                    else:
                        t.append(s)
                        avglat = min(stop_lat)
                        stop_lat.append(avglat)
                        avglon = min(stop_long)
                        stop_long.append(avglon)

            print(len(stop_long), len(Route_df))
            print(NF)
            print(len(set(t)))
            Route_df['Stop_Lat'] = stop_lat
            Route_df['Stop_Long'] = stop_long
            Route_df.to_csv(f'{routePath}/{d}_Route_{r}_samples_with_stop_loc.csv', index=False)


getting_stop_location()

with open(f'{Weather_Filepath}weather_1_hr_2017-01-01_2021-06-06_2.pk', 'rb') as handle:
    Weather_Data = pickle.load(handle)
Weather_Stations = pd.read_csv(f'{Weather_Filepath}relevant_stations_df.csv')


for r in Routes:

    routePath = f'{apc_path}Route_{r}'
    directions = ['Inbound', 'Outbound']
    for d in directions:
        Route_df = pd.read_csv(f'{routePath}/{d}_Route_{r}_samples_with_stop_loc.csv',low_memory=False)
        print(f'Processing Route {r} {d}')
        Route_df['date_only'] = pd.to_datetime(Route_df['date_only'], dayfirst=False)

        temp = []
        wind_spd = []
        vis = []
        precip = []
        snow = []
        notFound = 0
        stop_loc = {}
        for i in tqdm.tqdm(range(len(Route_df))):

            if Route_df.Stop[i] in stop_loc:
                closest_station_id = stop_loc[Route_df.Stop[i]]
            else:
                stop_location = (Route_df.Stop_Lat[i], Route_df.Stop_Long[i])
            # print(stop_location)
                distance_with_station = []

                for station in range(len(Weather_Stations)):
                    station_location = (Weather_Stations.lat[station], Weather_Stations.lon[station])
                    D = geopy.distance.distance(stop_location, station_location).m
                    distance_with_station.append(D)
                min_pos = np.argmin(distance_with_station)
                closest_station_id = Weather_Stations.station_id[min_pos]

                stop_loc.update({Route_df.Stop[i]:closest_station_id})

            Station_Specific = Weather_Data[Weather_Data.stationID == closest_station_id]
            Station_Specific = Station_Specific[Station_Specific.year >= 2019].reset_index()

            Station_Specific['date_only'] = Station_Specific['timestampUTC'].dt.date
            Station_Specific['hour'] = Station_Specific['timestampUTC'].dt.hour


            month = Route_df.Month_int[i]
            c=0
            Month_Specific = Station_Specific[Station_Specific.month == month].reset_index()
            for j in range(len(Month_Specific)):
                if Route_df.date_only[i]==Month_Specific.date_only[j] and Route_df.Hour[i]==Month_Specific.hour[j]:
                    temp.append(Month_Specific.temp[j])
                    wind_spd.append(Month_Specific.windSpd[j])
                    vis.append(Month_Specific.vis[j])
                    precip.append(Month_Specific.precip[j])
                    snow.append(Month_Specific.snow[j])
                    c = 1
                    break
            if c!=1:
                notFound+=1
                temp.append('')
                wind_spd.append('')
                vis.append('')
                precip.append('')
                snow.append('')

        print(len(temp),len(vis))
        print(notFound)

        Route_df['temperature'] = temp
        Route_df['windspeed'] = wind_spd
        Route_df['visibility'] = vis
        Route_df['precipitation'] = precip
        Route_df['snow'] = snow
        Route_df.to_csv(f'{routePath}/{d}_Route_{r}_TripSamples_with_Weather.csv',index=False)


