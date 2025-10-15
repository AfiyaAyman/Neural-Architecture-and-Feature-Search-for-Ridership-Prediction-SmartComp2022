import os
import pandas as pd
# os.environ['SPARK_HOME']='/Users/abhishek/spark/spark-3.1.1-bin-hadoop3.2'
import pyspark
from pyspark.sql import SparkSession

number_cores = 8
memory_gb = 6

spark = (
    SparkSession.builder
    .config('spark.driver.memory','{}g'.format(memory_gb)).config("spark.sql.session.timeZone", "UTC").master('local[{}]'.format(number_cores)).appName("apcdata")
    .getOrCreate()
)

# spark = SparkSession.builder.\
#     config('spark.executor.cores', '36').config('spark.driver.extraJavaOptions', '-Duser.timezone=GMT').config('spark.executor.extraJavaOptions', '-Duser.timezone=GMT').config("spark.sql.session.timeZone", "UTC").config('spark.executor.memory', '90g').config('spark.driver.memory', '40g').master("spark://127.0.0.1:7077").appName("trafficinrix").getOrCreate()

apcdf=spark.read.load('apcdata')
apcdf.printSchema()
apcdf.createOrReplaceTempView("apcdf")
# exit(0)

spark.sql('select distinct year, month from apcdf order by year asc, month asc').show(50)

year = 2021
outputpandasframe=apcdf.select('survey_date','route_number','direction_name',
                               'trip_start_time','timepoint','sort_order',
                               'trip_id','vehicle_number','vehicle_seats',
                               'stop_id','passengers_on','passengers_off','passengers_in',
                               'time_actual_arrive','time_actual_depart','first_last_stop',
                               'year','month').filter('year==2021').toPandas()

# outputpandasframe=apcdf.select('survey_date','route_number','direction_name',
#                                'trip_start_time','timepoint','sort_order',
#                                'trip_id','vehicle_number','vehicle_seats',
#                                'stop_id','passengers_on','passengers_off','passengers_in',
#                                'time_actual_arrive','time_actual_depart','first_last_stop',
#                                'year','month').filter('year==2021 and month==10').toPandas()

print('Query Collected')

outputpandasframe.to_csv(f'APC_CSV/{year}_Timestamp_APC_data.csv',index=False)