import submission
import pandas as pd

sample = pd.read_csv("data/sample_test_input.csv")
model = submission.fit(train.drop(columns=["is_canceled"]), target)
preds = submission.predict(model,sample)
len(preds) == len(sample)