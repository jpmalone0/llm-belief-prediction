import os
import yaml
import dspy
script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, '../workflow/config.yaml')
with open(config_path, 'r') as file:
            config = yaml.safe_load(file)

model = config['llm']
api_key = config['api_key']
# openai_api_key = config['openai_api_key']
experiment_type = config['experiment_type']

lm = dspy.LM(model, api_base="http://localhost:8000/v1", api_key= api_key, temperature = 0, seed = 42, cache = False, max_tokens = 1000)
dspy.configure(lm=lm)


# openai = dspy.LM('openai/gpt-4.1-2025-04-14',api_key=openai_api_key, temperature = 0.7, seed = 42)
# dspy.configure(lm= openai)

if experiment_type == 'beliefs_demographics':
    class BeliefPredictor(dspy.Signature):
        """Predict the user's attitude toward the proposition"""
        background = dspy.InputField(desc = "Demographic information about the user")
        known_beliefs = dspy.InputField(desc = "Known beliefs of the user")
        proposition=dspy.InputField(desc = "A proposition we don't know a user's attitude toward")
        prediction: bool = dspy.OutputField(desc = "True if a user is likely to agree with the proposition")

elif experiment_type == 'demographics':
    class BeliefPredictor(dspy.Signature):
        """Predict the user's attitude toward the proposition"""
        background = dspy.InputField(desc = "Demographic information about the user")
        proposition=dspy.InputField(desc = "A proposition we don't know a user's attitude toward")
        prediction: bool = dspy.OutputField(desc = "True if a user is likely to agree with the proposition")

elif experiment_type == 'context_beliefs':
    class BeliefPredictor(dspy.Signature):
        """Predict the user's attitude toward the proposition"""

        known_beliefs = dspy.InputField(desc = "Known beliefs of the user")
        proposition=dspy.InputField(desc = "A proposition we don't know a user's attitude toward")
        prediction: bool = dspy.OutputField(desc = "True if a user is likely to agree with the proposition")

else: # default to experiment_type == 'blind'
    class BeliefPredictor(dspy.Signature):
        """Predict the user's attitude toward the proposition"""
        proposition=dspy.InputField(desc = "A proposition we don't know a user's attitude toward")
        prediction: bool = dspy.OutputField(desc = "True if a user is likely to agree with the proposition")


_predictor = None
def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = dspy.ChainOfThought(BeliefPredictor)
    return _predictor