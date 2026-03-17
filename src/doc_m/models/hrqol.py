import pandas as pd
import numpy as np

def calc_hrqol(data: pd.DataFrame, params: pd.Series = None) -> pd.Series:
    """
    Predicts HRQOL among the non-institutionalized US population based on Lubetkin et al (2005).
    Refactored from 2a - HrQOL estimator for US general population.R
    """
    df = data.copy()
    
    # Default parameters if not provided
    if params is None:
        # Values from HrQOL Estimation Parameters.csv
        params = pd.Series({
            'Age_18_39': 0,
            'Age_40_59': -0.033,
            'Age_60_69': -0.04,
            'Age_over70': -0.06,
            'Female': 0,
            'Male': 0.023,
            'White': 0,
            'Black': -0.001,
            'Hispanic': -0.008,
            'Diabetes': -0.047,
            'HBP': -0.05,
            'CVD_history': -0.064
        })
        
    # Age Categories
    df['Age_18_39'] = ((df['Age'] >= 18) & (df['Age'] < 40)).astype(int)
    df['Age_40_59'] = ((df['Age'] >= 40) & (df['Age'] < 60)).astype(int)
    df['Age_60_69'] = ((df['Age'] >= 60) & (df['Age'] < 70)).astype(int)
    df['Age_over70'] = (df['Age'] >= 70).astype(int)
    
    # Gender
    df['Male'] = (df['Female'] == 0).astype(int)
    
    # Race
    df['White'] = (df['Race'] == 1).astype(int)
    df['Black'] = (df['Race'] == 2).astype(int)
    df['Hispanic'] = (df['Race'] == 3).astype(int)
    
    # HBP
    if 'HBP' not in df.columns:
        df['HBP'] = ((df['SBP'] >= 130) | (df.get('HPT_Txt', 0) == 1) | (df['DBP'] >= 85)).astype(int)
        
    # Baseline mean
    hrqol_baseline_mean = 0.901
    
    # Select columns matching params index
    cols_to_use = params.index.tolist()
    # Fill missing with 0 as in R script
    hrqol_input = df[cols_to_use].fillna(0)
    
    hrqol_scores = hrqol_baseline_mean + hrqol_input.dot(params)
    
    return hrqol_scores
