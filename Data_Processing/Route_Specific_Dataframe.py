import pandas as pd
import tqdm
import os

City = 'Chattanooga'
apc_path = f'../Data_Acquisition/APC_CSV/'

YEARS = [2019, 2020, 2021]
for year in YEARS:
    print(f'Processing Year = {year}')
    csv = f'{year}_Timestamp_APC_data.csv'
    df = pd.read_csv(f'{apc_path}{csv}', low_memory=False)
    print(df.columns)
    print(list(df.route_number.unique()))

    allroute = pd.read_excel(f'{apc_path}allroutes.xls')
    print(allroute.columns)

    route_map_dict = {}
    for i in range(len(allroute.apc_route_number)):
        if allroute.apc_route_number[i] not in route_map_dict:
            route_map_dict.update({str(allroute.apc_route_number[i]): str(allroute.gtfs_route_short_name[i])})

    for k, v in route_map_dict.items():
        print(f'{k, type(k)}\t:\t{v, type(v)}')

    route = []
    NF = []
    for r in tqdm.tqdm(df.route_number):
        if str(r) in route_map_dict.keys():
            route.append(route_map_dict[str(r)])
        else:
            route.append(r)
            NF.append(r)
    print(len(df), len(route))
    df['route'] = route

    print(set(NF))
    print(len(set(NF)))
    df.to_csv(f'{apc_path}{csv}', index=False)

Year = [2019, 2020, 2021]
LIST = []
l = 0
for year in Year:
    csv = f'{year}_Timestamp_APC_data.csv'
    df = pd.read_csv(f'{apc_path}{csv}', low_memory=False)
    print(len(df))
    df = df[df.timepoint != -1]
    LIST.append(df)
    l = l + len(df)
    print(year, len(df))
result = pd.concat(LIST, axis=0, join='outer', ignore_index=True)
print(len(result))

# Sort dataframe by arrival time
Sorted_by_Date = result.sort_values('time_actual_arrive')
Sorted_by_Date.to_csv(f'{apc_path}{City}_bus_occupancy_2019_2021.csv', index=False)
print('sorted')

df = pd.read_csv(f'{apc_path}{City}_bus_occupancy_2019_2021.csv',low_memory=False)
print(df.columns)
routes = df.route.unique()
print(len(routes))
print(routes)
print(df.month)
print(df.survey_date)


for r in routes:
    print(f'Processing route {r}')
    route_specific_df = (df[df.route == r])
    routePath = f'{apc_path}Route_{r}'
    if not os.path.exists(routePath):
        os.makedirs(routePath)
    route_specific_df.to_csv(f'{routePath}/Route_{r}_bus_occupancy.csv',index=False)
