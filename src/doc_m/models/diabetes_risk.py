import pandas as pd
import numpy as np

def calc_dm_risk(data: pd.DataFrame) -> pd.Series:
    """
    Calculates 8-year Diabetes Incidence Score based on Wilson et al (2007).
    Refactored from 1a - Diabetes_risk_prediction_FHS (categorical points).R
    """
    df = data.copy()
    
    # Predictor 1: glucose level
    df['Glucose_cat'] = 0
    df.loc[(df['Glucose'] >= 100) & (df['Glucose'] < 126), 'Glucose_cat'] = 1
    
    # Predictor 2: BMI
    df['BMI_cat1'] = 0
    df.loc[(df['BMI'] >= 25) & (df['BMI'] < 30), 'BMI_cat1'] = 1
    
    df['BMI_cat2'] = 0
    df.loc[df['BMI'] >= 30, 'BMI_cat2'] = 1
    
    # Predictor 3: HDL
    df['HDL_cat'] = 0
    df.loc[(df['HDL'] < 40) & (df['Female'] == 0), 'HDL_cat'] = 1
    df.loc[(df['HDL'] < 50) & (df['Female'] == 1), 'HDL_cat'] = 1
    
    # Predictor 4: DM Parent
    # Assuming the column name is 'DM_parent' as in the parameters file
    # If not present, we assume 0 or check for family history
    if 'DM_parent' not in df.columns:
        if 'DM_family' in df.columns:
            df['DM_parent'] = df['DM_family']
        else:
            df['DM_parent'] = 0
            
    # Predictor 5: Trig_level
    df['Trig_cat'] = 0
    df.loc[df['Trig'] >= 150, 'Trig_cat'] = 1
    
    # Predictor 6: HBP
    df['HBP_cat'] = 0
    # From R: SBP>=130 | HPT_Txt == 1 | DBP>=85
    df.loc[(df['SBP'] >= 130) | (df.get('HPT_Txt', 0) == 1) | (df['DBP'] >= 85), 'HBP_cat'] = 1
    
    # Score calculation
    # Parameters from FHS Diabetes Risk Model Parameters.csv
    points = {
        'Glucose_cat': 10,
        'BMI_cat1': 2,
        'BMI_cat2': 5,
        'HDL_cat': 5,
        'DM_parent': 3,
        'Trig_cat': 3,
        'HBP_cat': 2
    }
    
    dm_scores = sum(df[col].fillna(0) * weight for col, weight in points.items())
    
    # Risk lookup table
    conditions = [
        (dm_scores <= 10),
        (dm_scores == 11) | (dm_scores == 12),
        (dm_scores == 13),
        (dm_scores == 14),
        (dm_scores == 15),
        (dm_scores == 16),
        (dm_scores == 17),
        (dm_scores == 18),
        (dm_scores == 19),
        (dm_scores == 20),
        (dm_scores == 21),
        (dm_scores == 22),
        (dm_scores == 23),
        (dm_scores == 24),
        (dm_scores >= 25)
    ]
    choices = [3, 4, 5, 6, 7, 9, 11, 13, 15, 18, 21, 25, 29, 33, 35]
    
    dm_risk = np.select(conditions, choices, default=0)
    
    return pd.Series(dm_risk / 100.0, index=data.index)
