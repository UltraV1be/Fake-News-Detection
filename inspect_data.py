import pandas as pd
import json

try:
    fake_df = pd.read_csv('Fake.csv')
    true_df = pd.read_csv('True.csv')
    
    out = {
        'fake_cols': fake_df.columns.tolist(),
        'true_cols': true_df.columns.tolist(),
        'fake_head': fake_df.head(1).to_dict('records'),
        'true_head': true_df.head(1).to_dict('records')
    }
    
    with open('out.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=4)
        
except Exception as e:
    with open('out.json', 'w', encoding='utf-8') as f:
        json.dump({'error': str(e)}, f)
