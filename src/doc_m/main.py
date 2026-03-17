import pandas as pd
import numpy as np
import argparse
import time
from doc_m.simulation.engine import SimulationEngine
from doc_m.data_preparation.process import process_nhanes_data

def main():
    parser = argparse.ArgumentParser(description="DOC-M Model Simulation")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--n_sim", type=int, default=10, help="Number of simulations")
    parser.add_argument("--n_cycle", type=int, default=5, help="Number of cycles")
    parser.add_argument("--n_loop", type=int, default=1, help="Number of replicates per individual")
    parser.add_argument("--input", type=str, default="01_Input/NHANES/NHANES0102_input.csv", help="Input file path")
    parser.add_argument("--output", type=str, default="03_Output/Processed/final_output_py.csv", help="Output file path")
    
    args = parser.parse_args()
    
    start_time = time.time()
    print(f"Starting DOC-M Simulation with {args.n_sim} simulations, {args.n_cycle} cycles...")
    
    # Load population data
    try:
        population = pd.read_csv(args.input)
        print(f"Loaded population data: {len(population)} individuals.")
    except Exception as e:
        print(f"Error loading input file: {e}")
        return

    # Initialize and run simulation
    engine = SimulationEngine(
        population=population,
        n_sim=args.n_sim,
        n_cycle=args.n_cycle,
        n_loop=args.n_loop,
        seed=args.seed
    )
    
    results = engine.run_simulation()
    
    # Summary and Save (Placeholder for Rubin's rules)
    print("Simulation complete. Summarizing results...")
    # ... summary logic ...
    
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()
