import pandas as pd
import numpy as np

def calc_recur_cvd_risk(data: pd.DataFrame) -> pd.Series:
    """
    Calculates 2-year Subsequent CHD Risk based on D'Agostino et al. (Am Heart J, 2000).
    Refactored from 1c - FHS Subsequent_CVD_risk_calculator.R
    """
    df = data.copy()
    
    # Parameters from FHS Recurrent CVD Risk Equation Parameters.csv
    params = {
        'Men': {
            'coeffs': [4.995, -0.0145, -0.6738, 0, -0.3042, 0],
            'extreme_value': 0.9994
        },
        'Women': {
            'coeffs': [13.537, -0.0225, -0.834, -1.3713, -0.7829, -0.3669],
            'extreme_value': 1.0313
        }
    }
    
    recur_risk = pd.Series(index=df.index, dtype=float)
    
    # Process for Men and Women
    for sex, group_name in [(0, 'Men'), (1, 'Women')]:
        mask = (df['Female'] == sex)
        if not mask.any():
            continue
            
        group_df = df[mask]
        group_params = params[group_name]
        
        # Prepare inputs
        inputs = np.column_stack([
            np.ones(len(group_df)), # Intercept
            group_df['Age'], # Age
            np.log(group_df['Total_Chol'] / group_df['HDL']), # Ln(total chol/HDL)
            np.log(group_df['SBP']), # Ln(SBP)
            group_df['Diabetes'], # Diabetes
            group_df['Smoking'] # Smoker
        ])
        
        # Handle NAs (R code treats as 0)
        inputs[np.isnan(inputs)] = 0
        
        m_parameter = np.dot(inputs, group_params['coeffs'])
        extreme_value = group_params['extreme_value']
        
        u_parameter = (np.log(2) - m_parameter) / extreme_value
        risk = 1 - np.exp(-np.exp(u_parameter))
        
        recur_risk.loc[mask] = risk
        
    return recur_risk
