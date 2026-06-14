import yaml
import pandas as pd
import sys
from sentence_transformers import SentenceTransformer, util

def split_beliefs(group):
    """80/20 split"""
    if len(group) < 5:
        return {}    
    split_idx = int(len(group) * 0.8)
    return {"context_beliefs": group[:split_idx], "test_beliefs": group[split_idx:]}

def build_dataframe(split_dict, type_mapping, user_df, title_to_category):
    """Helper func to build df from split dictionary"""
    rows = []
    for username, items in split_dict.items():
        if username not in user_df.index:
            continue
        for split_key, beliefs in items.items():
            belief_type = type_mapping.get(split_key, 'test')
            for belief in beliefs:
                title = belief['debate_title']
                category = title_to_category.get(title, 'N/a')
                rows.append({
                    'username': username,
                    'belief_type': belief_type,
                    'debate_title': title,
                    'belief_statement': belief['belief_statement'],
                    'category': category,
                    'description': user_df.loc[username]['description'],
                    'gender': user_df.loc[username]['gender'],
                    'education': user_df.loc[username]['education'],
                    'ethnicity': user_df.loc[username]['ethnicity'],
                    'income': user_df.loc[username]['income'],
                    'political_ideology': user_df.loc[username]['political_ideology'],
                    'relationship': user_df.loc[username]['relationship'],
                    'religious_ideology': user_df.loc[username]['religious_ideology'],
                    'date': belief['debate_date'],
                })
    return pd.DataFrame(rows)

model = SentenceTransformer('all-MiniLM-L6-v2')
def drop_semantically_similar_contexts(df, threshold=0.8):
    keep_idx = []
    for user, g in df.groupby('username'):
        test_rows = g['belief_type'] == 'test'
        context_rows = g['belief_type'] == 'context'

        test_texts = g.loc[test_rows, 'belief_statement'].tolist()
        if not test_texts:
            # no test beliefs to compare against: keep everything
            keep_idx.extend(g.index)
            continue

        # encode once per group
        test_emb = model.encode(test_texts, batch_size=64, convert_to_tensor=True)

        context_texts = g.loc[context_rows, 'belief_statement'].tolist()
        if context_texts:
            ctx_emb = model.encode(context_texts, batch_size=64, convert_to_tensor=True)

            # cosine similarity matrix: [n_context, n_test]
            sims = util.cos_sim(ctx_emb, test_emb)

            # max similarity for each context row
            max_sim_per_context = sims.max(dim=1).values

            # indices of context beliefs that are NOT too similar
            context_keep_mask = max_sim_per_context < threshold
            keep_idx.extend(g.loc[context_rows].index[context_keep_mask.cpu()])

        # always keep the test rows themselves
        keep_idx.extend(g.loc[test_rows].index)

    return df.loc[keep_idx].copy()

def main():
    if 'snakemake' in globals():
        processed_ddo_df_path = snakemake.input.processed_ddo_df
        users_df_path = snakemake.input.users_df
        debates_df_path = snakemake.input.debates_df
        output_path = snakemake.output
    else:
        config_path = "workflow/config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        processed_ddo_df_path = config['processed_ddo_df']
        users_df_path = config['users_pkl']
        debates_df_path = config['debates_pkl']
        output_path = [config['ablation_split']]

    processed_ddo_df = pd.read_pickle(processed_ddo_df_path)
    columns_to_use = processed_ddo_df.columns.difference(['username','position','is_belief', 'debate_key'])

    #group the df by username and sort by date
    user_dict = (
        processed_ddo_df.groupby("username")[columns_to_use]
        .apply(lambda x: sorted(x.to_dict(orient='records'), key = lambda item: item['debate_date']))
        .to_dict()
    )

    # make a dict of some context beliefs and some test beliefs for each user with an 80/20 split
    split_beliefs_dict = {user: split_beliefs(beliefs) for user, beliefs in user_dict.items()}
    
    user_df = pd.read_pickle(users_df_path).T
    debate_df = pd.read_pickle(debates_df_path).T

    title_to_category = debate_df.set_index('title')['category'].to_dict()

    df_ablation = build_dataframe(
        split_beliefs_dict,
        {'context_beliefs': 'context', 'test_beliefs': 'test'},
        user_df,
        title_to_category
    )

    df_ablation['date'] = pd.to_datetime(df_ablation['date'])
    df_ablation = drop_semantically_similar_contexts(df_ablation, threshold=0.8)
    
    # drop any users who now have ≤2 context beliefs
    ctx_counts = (df_ablation[df_ablation["belief_type"] == "context"]
                  .groupby("username").size())

    # keep only users with more than 2 context rows
    good_users = ctx_counts[ctx_counts > 2].index
    df_ablation = df_ablation[df_ablation["username"].isin(good_users)]

    df_ablation.to_pickle(output_path[0])
    
    print(f"Dataset split created:\n- {output_path[0]}\n")

if __name__ == "__main__":
    main()