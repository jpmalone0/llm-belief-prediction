from pathlib import Path
import pandas as pd

def parse_stance_labels(df):
    """Parses belief_statement to get ground truth label (agree/disagree)"""
    return (
        df['belief_statement']
          .astype(str)  # ensure string
          .str.partition(':')[0]
          .str.lstrip('I ')
          .str.lower()
          .str.split()
          .str[0]
    )

def tally_responses(data):
    if isinstance(data, (str, Path)):
        df = pd.read_csv(data)
    else:
        df = data.copy()

    # Extract stance label ("agree"/"disagree")
    df['label'] = parse_stance_labels(df)

    # Normalize predictions
    pred_map = {"true": True, "false": False}
    df['pred_bool'] = df['prediction'].astype(str).str.lower().map(pred_map)

    agree     = df['label'] == 'agree'
    disagree  = df['label'] == 'disagree'
    pred_true = df['pred_bool'] == True
    pred_false= df['pred_bool'] == False
    invalid   = df['pred_bool'].isna()

    tp   = (agree & pred_true).sum()
    fp   = (disagree & pred_true).sum()
    fn   = (agree & pred_false).sum()
    tn   = (disagree & pred_false).sum()
    fp_i = (disagree & invalid).sum()
    fn_i = (agree & invalid).sum()

    return int(tp), int(fp), int(fn), int(tn), int(fp_i), int(fn_i)



def accuracy(tp, tn, fp, fn):
    return (tp + tn) / (tp + tn + fp + fn + 1e-7)


def adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i):
    return (tp + tn) / (tp + tn + fp + fn + fp_i + fn_i + 1e-7)


def macro_f1(tp, tn, fp, fn):
    prec_pos = tp / (tp + fp + 1e-7)
    rec_pos  = tp / (tp + fn + 1e-7)
    f1_pos   = 2 * prec_pos * rec_pos / (prec_pos + rec_pos + 1e-7)

    prec_neg = tn / (tn + fp + 1e-7)
    rec_neg  = tn / (tn + fn + 1e-7)
    f1_neg   = 2 * prec_neg * rec_neg / (prec_neg + rec_neg + 1e-7)

    return (f1_pos + f1_neg) / 2


def adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i):
    prec_pos = tp / (tp + fp + fp_i + 1e-7)
    rec_pos  = tp / (tp + fn + fn_i + 1e-7)
    f1_pos   = 2 * prec_pos * rec_pos / (prec_pos + rec_pos + 1e-7)

    prec_neg = tn / (tn + fp + fp_i + 1e-7)
    rec_neg  = tn / (tn + fn + fn_i + 1e-7)
    f1_neg   = 2 * prec_neg * rec_neg / (prec_neg + rec_neg + 1e-7)

    return (f1_pos + f1_neg) / 2


def error_rate(tp, fn, fp, tn, fp_i, fn_i):
    return (fp_i + fn_i) / (tp + tn + fp + fn + fp_i + fn_i + 1e-7)
