import pandas as pd
import os
import matplotlib.pyplot as plt
from upsetplot import UpSet

# Load Debates JSON
debates_json = '/data3/jpmalone/DDO_Dataset/01_rawdata/debates.json'
debates_pkl = '/data3/jpmalone/DDO_Dataset/01_rawdata/debates.pkl'

# If the pickle exists, load from it; otherwise, load the JSON and save as pickle.
if os.path.exists(debates_pkl):
    debates = pd.read_pickle(debates_pkl)
else:
    debates = pd.read_json(debates_json)
    debates.to_pickle(debates_pkl)

# Load Users JSON
users_json = '/data3/jpmalone/DDO_Dataset/01_rawdata/users.json'
users_pkl = '/data3/jpmalone/DDO_Dataset/01_rawdata/users.pkl'

# Same process for users
if os.path.exists(users_pkl):
    users = pd.read_pickle(users_pkl)
else:
    users = pd.read_json(users_json)
    users.to_pickle(users_pkl)


df = pd.read_pickle('~/llm-belief-prediction/data/raw/df_ddo_including_only_truebeliefs_nodup(N192307).p')

keys_and_special_responses = {
    # 'birthday': ['- Private -'],
    'description': ['year old'],  # Any description containing "year old" is considered NOT empty
    'education': ['Not Saying'],
    'gender': ['Prefer not to say'],
    'income': ['Not Saying'],
    # 'party': ['Not Saying'],
    'political_ideology': ['Not Saying'],
    # 'president': ['Not Saying'],
    'relationship': ['Not Saying'],
    'religious_ideology': ['Not Saying']
}

filled_answers_dict = {
    # 'birthday': 0,
    'description': 0,  # Any description containing "year old" is considered NOT empty
    'education': 0,
    'gender': 0,
    'income': 0,
    # 'party': 0,
    'political_ideology': 0,
    # 'president': 0,
    'relationship': 0,
    'religious_ideology': 0
}

for key in keys_and_special_responses.keys():
    for user in users.columns:
        value = users[user][key] 
        
        if key == 'description':
            if "".join(keys_and_special_responses[key]) in value:
                filled_answers_dict[key]+=1  
        elif value not in keys_and_special_responses[key]:
            filled_answers_dict[key]+=1

print(filled_answers_dict)


info = list(keys_and_special_responses.keys())
binary_data = []

for user in users.columns:
    user_answers = []
    for key in info:
        value = users[user][key]
        
        # Check if answer is considered "filled"
        if key == 'description':
            filled = "".join(keys_and_special_responses[key]) in value
        else:
            filled = value not in keys_and_special_responses[key]
            
        user_answers.append(filled)
    
    binary_data.append(user_answers)

import numpy as np


# Create DataFrame with boolean values
df_upset = pd.DataFrame(binary_data, columns=info)

df_upset_filtered = df_upset[df_upset.drop('description', axis=1).sum(axis=1) > 0]

# Convert to UpSet-compatible format
upset_data = df_upset.groupby(info).size()

# Generate the UpSet plot
upset = UpSet(upset_data)#, min_subset_size=200)
upset.plot()

plt.ylim(0,2000)
plt.show()