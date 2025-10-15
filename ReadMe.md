# 🚌 Neural Architecture and Feature Search for Predicting the Ridership of Public Transportation Routes

This repository contains the data-processing and modeling scripts accompanying the paper:

> **“Neural Architecture and Feature Search for Predicting the Ridership of Public Transportation Routes.”**  
> *(Afiya Ayman; Juan Martinez; Philip Pugliese; Abhishek Dubey; Aron Laszka)*
---

The project investigates automated neural architecture and feature selection methods to improve ridership prediction for public transportation routes, using real Automatic Passenger Counter (APC) data from the CARTA bus system.


**ABSTRACT**

Accurately predicting the ridership of public-transit routes provides substantial benefits to both transit agencies, who can dispatch additional vehicles proactively before the vehicles that serve a route become crowded, and to passengers, who can avoid crowded vehicles based on publicly available predictions. The spread of the coronavirus disease has further elevated the importance of ridership prediction as crowded vehicles now present not only an inconvenience but also a public-health risk. At the same time, accurately predicting ridership has become more challenging due to evolving ridership patterns, which may make all data except for the most recent records stale. One promising approach for improving prediction accuracy is to fine-tune the hyper-parameters of machine-learning models for each transit route based on the characteristics of the particular route, such as the number of records. However, manually designing a machine-learning model for each route is a labor-intensive process, which may require experts to spend a significant amount of their valuable time. To help experts with designing machine-learning models, we propose a neural-architecture and feature search approach, which optimizes the architecture and features of a deep neural network for predicting the ridership of a public-transit route. Our approach is based on a randomized local hyper-parameter search, which minimizes both prediction error as well as the complexity of the model. We evaluate our approach on real-world ridership data provided by the public transit agency of Chattanooga, TN, and we demonstrate that training neural networks whose architectures and features are optimized for each route provides significantly better performance than training neural networks whose architectures and features are generic.


## 📁 Repository Structure

**Data_Processing/ –**

Contains all scripts used to clean, preprocess, and merge raw APC (Automatic Passenger Counter) data with trip-level and weather information.
It includes steps for generating route-specific dataframes, extracting trip start–end times, computing trip statistics, and preparing final samples for modeling.

**Dataset/ –**

Directory reserved for reference datasets such as bus stop locations (carta_stops.csv) and weather data folders used during preprocessing.

**NAS_Scripts/ –**

Includes all modeling and experiment scripts for the study, such as neural architecture search (NAS), task-specific model comparison, and performance evaluation.
Also contains helper scripts for result visualization and LaTeX table generation.

**NAS_Scripts/MODEL/ –**

Directory reserved for trained model checkpoints and architecture configurations.

**NAS_Scripts/Results/ –**

Stores output results from model runs — route-level predictions, performance summaries, and experiment comparison tables (both raw CSVs and LaTeX-ready files).


---

## ⚙️ Data Requirements

| Required Input | Description                                                     | Location                        |
|----------------|-----------------------------------------------------------------|---------------------------------|
| **`apcdata/`** | Raw Automatic Passenger Counter data from CARTA                 | Ommitted due to file-size       |
| **`carta_stops.csv`** | Stop location metadata from gtfs for weather feature extraction | Ommitted due to file-size     |
| **`Weather data`** | Collected from Here API                                         | Ommitted due to file-size    |


---

## 🧩 Data-Processing Pipeline

Execution order (see `Order_of_scripts`):

1. `Route_Specific_Dataframe.py`  
2. `Get_trip_ST_ET.py`  
3. `Get_Trip_Stats.py`  
4. `Prepare_Samples.py`  
5. `Previous_Trip_Data.py`  
6. `Weather_Data.py` → *requires `carta_gtfs_stops.csv`*  
7. `Final_Cleanup.py`

Each step progressively merges operational, spatial, and weather data into a unified dataset.

---

## 🤖 Modeling and Experiments

Under NAS_Scripts/, the scripts explore multiple modeling strategies:

| Script | Purpose |
|--------|----------|
| `Single_Task_NAS_APC.py` | NAS per individual route |
| `NAS_over_all_tasks.py` | Global NAS across all routes |
| `Task_Specific_NAS.py` | Fine-tuned route-specific architectures |
| `Task_Sepcific_vs_Generic.py` | Compare specialized vs shared models |
| `Result_Analysis.py`, `LatexPlot.py` | Aggregate and visualize metrics |
| `Other_ML_Approach.py` | Baseline ML models (RF, SVM, etc.) |
---

## 📊 Outputs

- Route-wise CSV results (NAS Score, prediction loss in RMSE).  
- LaTeX tables and plots (`SmartComp/Results/LATEX/`).  
- Final NAS-optimized architectures (`SmartComp/Results/NEW/Final/`).

---

## 🧠 Requirements

**Ensure the following core packages are installed:**
* Python ≥ 3.8
* numpy, pandas, scikit-learn
* tensorflow / keras (for ML models)
* matplotlib, seaborn



## 📜 Citation

If you use these scripts or data preprocessing methodology, please cite:

Ayman, A., Martinez, J., Pugliese, P., Dubey, A., & Laszka, A. (2022, June). Neural architecture and feature search for predicting the ridership of public transportation routes. In _2022 IEEE International Conference on Smart Computing (SMARTCOMP)_ (pp. 56-61). IEEE.