import pandas as pd
import numpy as np

def calc_ascvd_risk(data: pd.DataFrame) -> pd.Series:
    """
    Calculates 10-year ASCVD Risk based on Goff et al. (Circulation, 2014).
    Refactored from 1b - ASCVD_risk_calculator.R
    """
    df = data.copy()
    
    # Pre-calculate log terms
    ln_age = np.log(df['Age'])
    ln_total_chol = np.log(df['Total_Chol'])
    ln_hdl = np.log(df['HDL'])
    ln_sbp = np.log(df['SBP'])
    
    # Coefficients from ASCVD Risk Equation Parameters.csv
    # Rows: Ln_Age, Ln_Age_Sq, Ln_Total_Chol, Ln_Age*Ln_Total_Chol, Ln_HDL, Ln_Age*Ln_HDL, 
    #       Ln_SBP_TXT, Ln_Age*Ln_SBP_TXT, Ln_SBP_NOTXT, Ln_Age*Ln_SBP_NOTXT, 
    #       Current_Smoker, Ln_Age*Current_Smoker, Diabetes
    
    params = {
        'F_White': {
            'coeffs': [-29.799, 4.884, 13.54, -3.114, -13.578, 3.149, 2.019, 0, 1.957, 0, 7.574, -1.665, 0.661],
            'mean': -29.18,
            'survival': 0.9665
        },
        'M_White': {
            'coeffs': [12.344, 0, 11.853, -2.664, -7.99, 1.769, 1.797, 0, 1.764, 0, 7.837, -1.795, 0.658],
            'mean': 61.18,
            'survival': 0.9144
        },
        'F_Black': {
            'coeffs': [17.114, 0, 0.9396, 0, -18.9196, 4.475, 29.291, -6.432, 27.82, -6.087, 0.691, 0, 0.874],
            'mean': 86.61,
            'survival': 0.9533
        },
        'M_Black': {
            'coeffs': [2.469, 0, 0.302, 0, -0.307, 0, 1.916, 0, 1.809, 0, 0.549, 0, 0.645],
            'mean': 19.54,
            'survival': 0.8954
        }
    }
    
    def calculate_individual_sum(row, coeffs):
        inputs = [
            np.log(row['Age']), # Ln_Age
            (np.log(row['Age']))**2, # Ln_Age_Sq
            np.log(row['Total_Chol']), # Ln_Total_Chol
            np.log(row['Age']) * np.log(row['Total_Chol']), # Ln_Age*Ln_Total_Chol
            np.log(row['HDL']), # Ln_HDL
            np.log(row['Age']) * np.log(row['HDL']), # Ln_Age*Ln_HDL
            np.log(row['SBP']) * row['HPT_Txt'], # Ln_SBP_TXT
            np.log(row['Age']) * np.log(row['SBP']) * row['HPT_Txt'], # Ln_Age*Ln_SBP_TXT
            np.log(row['SBP']) * (1 - row['HPT_Txt']), # Ln_SBP_NOTXT
            np.log(row['Age']) * np.log(row['SBP']) * (1 - row['HPT_Txt']), # Ln_Age*Ln_SBP_NOTXT
            row['Smoking'], # Current_Smoker
            np.log(row['Age']) * row['Smoking'], # Ln_Age*Current_Smoker
            row['Diabetes'] # Diabetes
        ]
        return np.dot(inputs, coeffs)

    # Initialize output series
    ascvd_risk = pd.Series(index=df.index, dtype=float)
    
    # Group by Sex and Race to apply coefficients efficiently
    # Race 2 is Black (from NHANES processing R script)
    # Female 1 is Female, 0 is Male
    
    # We can use np.select or just loop through the 4 groups if the dataset is not massive, 
    # but for performance let's vectorize where possible.
    
    groups = [
        ((df['Female'] == 1) & (df['Race'] != 2), 'F_White'),
        ((df['Female'] == 1) & (df['Race'] == 2), 'F_Black'),
        ((df['Female'] == 0) & (df['Race'] != 2), 'M_White'),
        ((df['Female'] == 0) & (df['Race'] == 2), 'M_Black')
    ]
    
    for condition, group_name in groups:
        mask = condition
        if not mask.any():
            continue
            
        group_params = params[group_name]
        group_df = df[mask]
        
        # Vectorized input matrix for the group
        group_ln_age = np.log(group_df['Age'])
        group_ln_total_chol = np.log(group_df['Total_Chol'])
        group_ln_hdl = np.log(group_df['HDL'])
        group_ln_sbp = np.log(group_df['SBP'])
        group_hpt_txt = group_df['HPT_Txt']
        group_smoking = group_df['Smoking']
        group_diabetes = group_df['Diabetes']
        
        inputs = np.column_stack([
            group_ln_age,
            group_ln_age**2,
            group_ln_total_chol,
            group_ln_age * group_ln_total_chol,
            group_ln_hdl,
            group_ln_age * group_ln_hdl,
            group_ln_sbp * group_hpt_txt,
            group_ln_age * group_ln_sbp * group_hpt_txt,
            group_ln_sbp * (1 - group_hpt_txt),
            group_ln_age * group_ln_sbp * (1 - group_hpt_txt),
            group_smoking,
            group_ln_age * group_smoking,
            group_diabetes
        ])
        
        individual_sum = np.dot(inputs, group_params['coeffs'])
        risk = 1 - (group_params['survival'] ** np.exp(individual_sum - group_params['mean']))
        ascvd_risk.loc[mask] = risk
        
    return ascvd_risk
