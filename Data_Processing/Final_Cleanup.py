from Header import *

apc_path = f'../Data_Acquisition/APC_CSV/'

Routes = ['33', '14', '4', '1', '34', '16', '9', '10A', '10G', '21', '28', '2', '8', '13', '7', '100.0', '10C', '3', '15', '19','38.0', '37.0', '39.0']

for r in Routes:

    routePath = f'{apc_path}Route_{r}'
    directions = ['Inbound', 'Outbound']
    for d in directions:

        Route_df = pd.read_csv(f'{routePath}/{d}_Route_{r}_TripSamples_with_Weather.csv')
        Route_df = Route_df.fillna(Route_df.mean())
        print(f'Processing {r} {d} - {Route_df.temperature.isnull().any()}')

        one_hot = pd.get_dummies(Route_df.Day_of_Week)
        #
        Route_df = Route_df.join(one_hot)

        requiredcols = [0,1,2,3,4,5,6]
        featuresabsent = [elem for elem in requiredcols if elem not in Route_df.columns]
        for feature in featuresabsent:
            Route_df[feature] = 0

        Route_df = Route_df.rename(columns={0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'})


        FinalSamples = Route_df[['TotalStops',
        'Day_of_Week', 'Month','Time_of_Day','Monday', 'Tuesday', 'Wednesday', 'Thursday','Friday', 'Saturday', 'Sunday',
        'Previous_Trip_1_Max_Occupancy','Previous_Trip_2_Max_Occupancy', 'Previous_Trip_3_Max_Occupancy','Previous_Trip_4_Max_Occupancy', 'Previous_Trip_5_Max_Occupancy',
       'Previous_Trip_6_Max_Occupancy', 'Previous_Trip_7_Max_Occupancy','Previous_Trip_8_Max_Occupancy', 'Previous_Trip_9_Max_Occupancy','Previous_Trip_10_Max_Occupancy',
        'Previous_Trip_1_Median_Occupancy','Previous_Trip_2_Median_Occupancy', 'Previous_Trip_3_Median_Occupancy','Previous_Trip_4_Median_Occupancy', 'Previous_Trip_5_Median_Occupancy',
       'Previous_Trip_6_Median_Occupancy', 'Previous_Trip_7_Median_Occupancy','Previous_Trip_8_Median_Occupancy', 'Previous_Trip_9_Median_Occupancy','Previous_Trip_10_Median_Occupancy',
        'Previous_Trip_1_TimeDifference','Previous_Trip_2_TimeDifference', 'Previous_Trip_3_TimeDifference','Previous_Trip_4_TimeDifference', 'Previous_Trip_5_TimeDifference',
       'Previous_Trip_6_TimeDifference', 'Previous_Trip_7_TimeDifference','Previous_Trip_8_TimeDifference', 'Previous_Trip_9_TimeDifference','Previous_Trip_10_TimeDifference',
        'temperature','windspeed','visibility', 'precipitation',
          'max_board_count','median_board_count',
         'max_alight_count', 'median_alight_count',
         'max_occupancy', 'median_occupancy']]

        mean_value = FinalSamples['temperature'].mean()
        FinalSamples['temperature'].fillna(value=mean_value, inplace=True)
        mean_value = FinalSamples['windspeed'].mean()
        FinalSamples['windspeed'].fillna(value=mean_value, inplace=True)
        mean_value = FinalSamples['visibility'].mean()
        FinalSamples['visibility'].fillna(value=mean_value, inplace=True)
        mean_value = FinalSamples['precipitation'].mean()
        FinalSamples['precipitation'].fillna(value=mean_value, inplace=True)
        # mean_value = FinalSamples['snow'].mean()
        # FinalSamples['snow'].fillna(value=mean_value, inplace=True)

        FinalSamples['temperature'] = (FinalSamples.temperature - FinalSamples.temperature.min()) / (FinalSamples.temperature.max() - FinalSamples.temperature.min())
        FinalSamples['windspeed'] = (FinalSamples.windspeed - FinalSamples.windspeed.min()) / (FinalSamples.windspeed.max() - FinalSamples.windspeed.min())
        FinalSamples['visibility'] = (FinalSamples.visibility - FinalSamples.visibility.min()) / (FinalSamples.visibility.max() - FinalSamples.visibility.min())
        FinalSamples['precipitation'] = (FinalSamples.precipitation - FinalSamples.precipitation.min()) / (
                    FinalSamples.precipitation.max() - FinalSamples.precipitation.min())
        # FinalSamples['snow'] = (FinalSamples.snow - FinalSamples.snow.min()) / (FinalSamples.snow.max() - FinalSamples.snow.min())



        FinalSamples.to_csv(f'{routePath}/{d}_Route_{r}_FinalSamples.csv',index=False)

