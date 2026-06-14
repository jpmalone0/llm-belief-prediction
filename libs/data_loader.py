import pandas as pd
import ast

def load_model_csv(csv_path):
    df = pd.read_csv(csv_path)
    # Safely parse lists from CSV
    if 'context_beliefs' in df.columns:
        df["num_context_beliefs"] = df["context_beliefs"].fillna("[]").apply(
            lambda x: len(ast.literal_eval(x)) if isinstance(x, str) else 0
        )
    return df
