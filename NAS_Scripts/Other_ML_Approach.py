import pandas as pd
import copy
import numpy as np

# import xgboost as xgb
# print(xgb.__version__)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from tensorflow.keras.losses import sparse_categorical_crossentropy
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

def Data_Prep(df):
    DataSet = np.array(df, dtype=float)
    Number_of_Records = np.shape(DataSet)[0]
    Number_of_Features = np.shape(DataSet)[1]

    Input_Features = df.columns[:Number_of_Features - 1]
    Target_Features = df.columns[Number_of_Features - 1:]

    Sample_Inputs = np.zeros((Number_of_Records, len(Input_Features)))
    for t in range(Number_of_Records):
        Sample_Inputs[t] = DataSet[t, :len(Input_Features)]
    Sample_Label = np.zeros((Number_of_Records, len(Target_Features)))
    for t in range(Number_of_Records):
        Sample_Label[t] = DataSet[t, Number_of_Features - len(Target_Features):]

    return Sample_Inputs, Sample_Label, len(Input_Features)


def Dataprep_RNN(df_RNN,Current_Number_of_PreceedingTrips):
    DataSet = np.array(df_RNN, dtype=float)
    prev_trip_max = []
    prev_trip_med = []
    time_diff = []
    for row in range(len(DataSet)):
        columns = DataSet[row, :]
        for i in range(len(columns)):
            if i < Current_Number_of_PreceedingTrips*2:
                if i % 2 == 0:
                    prev_trip_max.append(columns[i])
                else:
                    prev_trip_med.append(columns[i])
            else:
                time_diff.append(columns[i])

    df_RNN = pd.DataFrame({"prev_trip_max": prev_trip_max,
                           "prev_trip_med": prev_trip_med,
                           "time_diff": time_diff})
    return df_RNN
def ReadData(dataframe,FFFeature,Current_Number_of_PreceedingTrips):
    data_param_dictionary_ALL = {}
    FF_Features = ['Time_of_Day', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday',
                                        'Saturday', 'Sunday', 'max_occupancy']
    FF_Features = FFFeature + FF_Features
    df_FF = dataframe[FF_Features]

    Sample_Inputs, Sample_Label, Number_of_Features_FF = Data_Prep(df_FF)

    PreceedingTrips = []
    for prevTrips in range(1, Current_Number_of_PreceedingTrips + 1):
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_Max_Occupancy')
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_Median_Occupancy')

    for prevTrips in range(1, Current_Number_of_PreceedingTrips + 1):
        PreceedingTrips.append(f'Previous_Trip_{prevTrips}_TimeDifference')

    # print(PreceedingTrips)

    df_RNN = Route_df[PreceedingTrips]
    df_RNN = Dataprep_RNN(df_RNN, Current_Number_of_PreceedingTrips)

    RNN_features = np.array(df_RNN, dtype=float)
    Number_of_Features_RNN = np.shape(RNN_features)[1]
    # print(f'Number_of_Features_FF = {Number_of_Features_FF}')
    # print(f'Number_of_Features_RNN = {Number_of_Features_RNN}')
    RNN_features_reshape = np.resize(RNN_features,
                                     (int(RNN_features.shape[0] / Current_Number_of_PreceedingTrips), Current_Number_of_PreceedingTrips,
                                      RNN_features.shape[1]))

    df = Route_df

    data_param_dictionary_ALL.update({f'route_{route}_FF_Inputs': Sample_Inputs})
    data_param_dictionary_ALL.update({f'route_{route}_Labels': Sample_Label})
    data_param_dictionary_ALL.update({f'route_{route}_RNN_Inputs': RNN_features_reshape})
    # print('Here at Read-DATA')
    # print(np.shape(Sample_Inputs))
    # print(np.shape(RNN_features_reshape))


    Total_FF_Features.append(len(FFFeature))
    # print(f'FFFeature = {FFFeature}')
    Total_Features.append(FFFeature.copy())
    # print(f'Total_Features = {Total_Features}')
    Preceeding_Trips.append(Current_Number_of_PreceedingTrips)
    data_param_dictionary = copy.deepcopy(data_param_dictionary_ALL)

    return data_param_dictionary, Number_of_Features_FF, Number_of_Features_RNN


def LinearRegression_Model():
    # filename = 'PredictionModel/Finalized_LR_model.sav'

    regression_model = LinearRegression(fit_intercept=True, normalize=True)
    regression_model.fit(X_train, y_train)

    # regression coefficients

    # print('Coefficients for each feature:')
    # print(regression_model.coef_)

    R_Square = regression_model.score(X_test, y_test)  # Explained variance score: 1 is perfect prediction
    print(f'R_Square = {R_Square}')

    y_pred = regression_model.predict(X_train)

    regression_model_mse = mean_squared_error(y_train, y_pred)
    regression_model_mae = mean_absolute_error(y_train, y_pred)

    print(f'regression_model_mse on Train = {regression_model_mse}')
    # print(f'regression_model_mae on Train = {regression_model_mae}')

    y_pred = regression_model.predict(X_test)

    regression_model_mse = mean_squared_error(y_test,y_pred)
    regression_model_mae = mean_absolute_error(y_test,y_pred)

    print(f'regression_model_mse on Test = {regression_model_mse}')
    # print(f'regression_model_mae on test = {regression_model_mae}')


    # filename = 'ValidationModelsElectric/finalized_LR_model.sav'
    # pickle.dump(filename, open(filename, 'wb'))
# else:
    ###load the model from disk
    # loaded_model = pickle.load(open(filename, 'rb'))
    # y_pred = loaded_model.predict(X_test)
    # score = loaded_model.score(X_test, y_test)
    # print(f'R^2 Score = {score}')


    return y_pred


def DecisionTree_Model():

    DT_regressor = DecisionTreeRegressor()

    DT_regressor.fit(X_train, y_train)

    y_pred = DT_regressor.predict(X_train)

    MSE = np.sum(((y_train - y_pred) ** 2) / len(y_train))
    print(f'MSE on Train = {MSE}')

    y_pred = DT_regressor.predict(X_test)

    MSE = np.sum(((y_test - y_pred) ** 2) / len(y_test))
    print(f'MSE on Test = {MSE}')

    RMSE = np.sqrt(np.sum(((y_test - y_pred) ** 2) / len(y_test)))
    print(f'RMSE = {RMSE}')

    MAE = np.sum(abs(y_test - y_pred) / len(y_test))
    print(f'MAE = {MAE}')
    score = DT_regressor.score(X_test, y_test)
    print(f'R^2 Score = {score}')



    # filename = 'ValidationModelsElectric/finalized_DT_model.sav'
    # pickle.dump(DT_regressor, open(filename, 'wb'))
    # else:
    #     ###load the model from disk
    #     loaded_model = pickle.load(open(filename, 'rb'))
    #     y_pred = loaded_model.predict(X_test)
    #     score = loaded_model.score(X_test, y_test)
    #     print(f'R^2 Score = {score}')



    return y_pred

def RandomForest(number_of_estimators):
    # Import the model we are using
    from sklearn.ensemble import RandomForestRegressor
    regressor = RandomForestRegressor(n_estimators=number_of_estimators, random_state=0)
    regressor.fit(X_train, y_train)
    # Predicting the Test set results
    y_pred = regressor.predict(X_test)
    print(f'y_pred = {y_pred[:5]}\ny_test = {y_test[:5]}')
    from sklearn import metrics
    print(f'Results for n_estimators = {number_of_estimators}')
    # print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))
    print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))
    print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))

def XGB_model():

    from sklearn.model_selection import cross_val_score
    xg_reg = xgb.XGBRegressor(objective='reg:linear', colsample_bytree=0.3, learning_rate=0.1,
                              max_depth=5, alpha=10, n_estimators=10)

    xg_reg.fit(X_train, y_train)

    preds = xg_reg.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f'RMSE = {rmse}')


R = [9,14,7,4]
ROUTES = [4, 1, 9 ,7, 2]
BATCH = {4:2048,
         1:2048,
        9:1024,
         2:512,
         7:512,
         15:512}
DIR = ['Inbound','Outbound']
APC_Path = '../Dataset/APC_CSV/DATA/'
for r in R:
    for d in DIR:
        route = r

        data_param_dictionary_All = {}
        print(f'Processing Route = {r} {d}')
        Route_df = pd.read_csv(f'{APC_Path}/{d}_Route_{r}_ALL.csv',
                               low_memory=False)

        mean_value = Route_df['temperature'].mean()
        Route_df['temperature'].fillna(value=mean_value, inplace=True)
        mean_value = Route_df['windspeed'].mean()
        Route_df['windspeed'].fillna(value=mean_value, inplace=True)
        mean_value = Route_df['visibility'].mean()
        Route_df['visibility'].fillna(value=mean_value, inplace=True)
        mean_value = Route_df['precipitation'].mean()
        Route_df['precipitation'].fillna(value=mean_value, inplace=True)
        mean_value = Route_df['snow'].mean()
        Route_df['snow'].fillna(value=mean_value, inplace=True)
        # print(Route_df.columns)
        Sample_Inputs, Sample_Label, Number_of_Features_FF = Data_Prep(Route_df)

        print(f'Input = {np.shape(Sample_Inputs)}')
        print(f'Labels = {np.shape(Sample_Label)}')

        X_train, X_test, y_train, y_test = train_test_split(Sample_Inputs, Sample_Label, test_size=0.15, random_state=1)

        df = Route_df

        print(f'Training_Input = {np.shape(X_train)}')
        print(f'Training_Labels = {np.shape(y_train)}')

        # print(f'Validation_Input = {np.shape(X_val)}')
        # print(f'Validation_Labels = {np.shape(y_val)}')

        print(f'Testing_inputs = {np.shape(X_test)}')
        print(f'Testing_Labels = {np.shape(y_test)}')

        # print(y_test)

        Number_of_Features = np.shape(X_test)[1]

        # XGB_model()

        RandomForest(number_of_estimators = 10)

        RandomForest(number_of_estimators=50)

        RandomForest(number_of_estimators=500)

        # DecisionTree_Model()

        # LinearRegression_Model()



        exit(0)


