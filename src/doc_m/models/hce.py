import pandas as pd
import numpy as np

def calc_hce(data: pd.DataFrame, params: pd.Series = None) -> pd.Series:
    """
    Predicts health care expenditure (HCE) among the non-institutionalized US population.
    Refactored from 2b - HCE estimator for US general population.R
    """
    df = data.copy()
    
    # Default parameters if not provided
    if params is None:
        # Values from HCE Estimation Parameters.csv
        params = pd.Series({
            'Age': 94.24279,
            'Female': 1993.288,
            'BMI': 39.64879,
            'Male': 0,
            'White': 0,
            'Black': -1612.232,
            'Hispanic': -2298.897,
            'Diabetes': 3859.002,
            'HBP': 2116.013,
            'CVD_history': 5720.351
        })
        
    # Gender
    df['Male'] = (df['Female'] == 0).astype(int)
    
    # Race
    df['White'] = (df['Race'] == 1).astype(int)
    df['Black'] = (df['Race'] == 2).astype(int)
    df['Hispanic'] = (df['Race'] == 3).astype(int)
    
    # HBP
    if 'HBP' not in df.columns:
        df['HBP'] = ((df['SBP'] >= 130) | (df.get('HPT_Txt', 0) == 1) | (df['DBP'] >= 85)).astype(int)
        
    # Age adjustment as in R script: HCE_input$Age <- HCE_input$Age-40
    # Note: R script modifies the temporary dataframe HCE_input
    hce_input = df.copy()
    hce_input['Age'] = hce_input['Age'] - 40
    
    # Baseline mean
    hce_baseline_mean = 2878.84
    
    # Select columns matching params index
    cols_to_use = params.index.tolist()
    # Fill missing with 0 as in R script
    input_data = hce_input[cols_to_use].fillna(0)
    
    hce_predict = hce_baseline_mean + input_data.dot(params)
    
    return hce_predict
