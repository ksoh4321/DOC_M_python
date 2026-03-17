import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional
from ..models.diabetes_risk import calc_dm_risk
from ..models.ascvd_risk import calc_ascvd_risk
from ..models.cvd_risk import calc_recur_cvd_risk
from ..models.hrqol import calc_hrqol
from ..models.hce import calc_hce
from ..utils.stats import multi_yr_risk_to_annual_prob, draw_beta, draw_gamma
from .state import HealthState, DEATH_STATES

class SimulationEngine:
    def __init__(self, population: pd.DataFrame, n_sim: int, n_cycle: int, n_loop: int = 1, seed: int = 1234):
        self.population = population.copy()
        self.n_sim = n_sim
        self.n_cycle = n_cycle
        self.n_loop = n_loop
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Load trends and mortality data
        self.trends = pd.read_csv("01_Input/Risk_Factors_Trends_Summary (Final)_calibrated.csv")
        self.prop_chd = pd.read_csv("01_Input/Prop_CHD.csv", index_col=0)
        
    def run_simulation(self, intervention_config: Optional[Dict] = None, verbose: bool = True):
        """
        Runs the full simulation across n_sim simulations and n_cycle cycles.
        """
        all_sim_results = []
        
        # Pre-calculate simulation-specific parameters (e.g., trends with SE)
        # In R: risk_factor_trend_sim <- t(mapply(rnorm, n=n.sim, risk_factor_trend$APC, risk_factor_trend$APC_SE))
        trend_sims = []
        for s in range(self.n_sim):
            s_trends = self.trends.copy()
            s_trends['APC_draw'] = self.rng.normal(self.trends['APC'], self.trends['APC_SE'])
            trend_sims.append(s_trends)
            
        for s in range(self.n_sim):
            if verbose:
                print(f"Running simulation {s+1}/{self.n_sim}")
            sim_result = self._run_single_sim(s, trend_sims[s], intervention_config)
            all_sim_results.append(sim_result)
            
        return all_sim_results

    def _run_single_sim(self, s: int, current_trends: pd.DataFrame, intervention: Optional[Dict]):
        """
        Runs a single simulation instance.
        """
        # Replicate individuals
        df = pd.concat([self.population] * self.n_loop, ignore_index=True)
        
        # Ensure clinical numerical columns are floats to avoid LossySetitemError
        float_cols = ['BMI', 'SBP', 'Total_Chol', 'HDL', 'Glucose', 'DBP', 'Trig', 'Age']
        for col in float_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)
        
        # Initialize
        df['Age_cycle'] = df['Age']
        df['state'] = df.get('initial_H', "No CVD, No Diabetes")
        df['Diabetes'] = df.get('Diabetes', 0)
        df['CVD_history'] = df.get('CVD_history', 0)
        
        df['QALYs_cum'] = calc_hrqol(df)
        df['Costs_cum'] = calc_hce(df)
        df['Life_Years'] = 1.0
        
        # Apply initial intervention effect if any
        if intervention and intervention.get('type') == 'AOM':
            # Anti-obesity medication: immediate BMI reduction for those eligible (e.g. BMI >= 30)
            eligible = df['BMI'] >= 30
            reduction = intervention.get('bmi_reduction', 0.10) # 10% reduction
            df.loc[eligible, 'BMI'] *= (1 - reduction)
            # Update obesity status
            df['Obesity'] = (df['BMI'] >= 30).astype(int)
            
        results = [df.copy()]
        
        for t in range(1, self.n_cycle + 1):
            df = self._run_single_cycle(df, t, s, current_trends, intervention)
            results.append(df.copy())
            
        return results

    def _run_single_cycle(self, df: pd.DataFrame, t: int, s: int, trends: pd.DataFrame, intervention: Optional[Dict]):
        # Filter alive
        alive_mask = ~df['state'].isin([s.value for s in DEATH_STATES])
        if not alive_mask.any():
            return df
            
        # 1. Update Age
        df.loc[alive_mask, 'Age_cycle'] += 1
        
        # 2. Update Risk Factors (BMI, SBP, etc.) based on trends
        df = self._apply_trends(df, alive_mask, trends)
        
        # 3. Apply ongoing intervention costs/effects
        if intervention and intervention.get('type') == 'AOM':
            cost_per_year = intervention.get('cost_per_year', 1800)
            eligible = (df['BMI'] >= 30) & alive_mask
            df.loc[eligible, 'Costs_cum'] += cost_per_year
            
        # 4. Update Risks
        if t % 8 == 0 or t == 1:
            df.loc[alive_mask, 'DM_prob'] = multi_yr_risk_to_annual_prob(8, calc_dm_risk(df[alive_mask]))
        if t % 10 == 0 or t == 1:
            df.loc[alive_mask, 'CVD_prob'] = multi_yr_risk_to_annual_prob(10, calc_ascvd_risk(df[alive_mask]))
        if t % 2 == 0 or t == 1:
            df.loc[alive_mask, 'CVD_recurrent_prob'] = multi_yr_risk_to_annual_prob(2, calc_recur_cvd_risk(df[alive_mask]))

        # 5. Transitions (Simplified for demo)
        # Probabilistic transition to Diabetes based on DM_prob (which depends on BMI)
        if 'DM_prob' in df.columns:
            probs = df.loc[alive_mask, 'DM_prob']
            # Ensure probs is clipped 0-1
            probs = np.clip(probs, 0, 1)
            new_dm = self.rng.random(len(probs)) < probs
            df.loc[alive_mask, 'Diabetes'] = np.maximum(df.loc[alive_mask, 'Diabetes'], new_dm.astype(int))
        
        # Update QALYs and Costs
        df.loc[alive_mask, 'QALYs_cum'] += calc_hrqol(df[alive_mask])
        df.loc[alive_mask, 'Costs_cum'] += calc_hce(df[alive_mask])
        df.loc[alive_mask, 'Life_Years'] += 1.0
        
        return df

    def _apply_trends(self, df, mask, trends):
        # Simplified trend application
        for rf in ['BMI', 'SBP', 'Total_Chol', 'HDL', 'Glucose']:
            if rf not in df.columns: continue
            
            # Map trends to individuals
            # This is slow in a loop, but okay for demonstration
            # In R: case_when(Age < 45 & DEMO == "NHWM" ~ BMI * (1 + APC/100), ...)
            # We can vectorize this by merging trends or using groupbys
            
            # For demo, just apply a mean trend if details are complex
            avg_apc = trends[trends['Predictors'] == rf]['APC_draw'].mean()
            df.loc[mask, rf] *= (1 + avg_apc/100)
            
        return df
