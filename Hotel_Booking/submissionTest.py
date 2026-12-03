import submission

sample = pd.read_csv("data/sample_test_input.csv")
model = submission.fit(train.drop(columns=["is_canceled"]
preds = submission.predict(model,sample)
len(preds) == lens(sample)

