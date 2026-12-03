
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline

def fit(X_train, y_train):
    excluded = [
        "reservation_status","reservation_status_date","assigned_room_type","name","email","phone-number","credit_card","is_canceled"
    ]
    X_train = X_train.drop(columns=excluded, errors = "ignore")    

    X_train['has_previous_cancellations'] = (X_train.previous_cancellations > 0).astype(str)
    X_train['was_on_waiting_list'] = (X_train.days_in_waiting_list > 0).astype(str)
    X_train['has_special_request'] = (X_train.total_of_special_requests >0).astype(str)
    
    number = X_train.select_dtypes(["int64","float64"]).columns.tolist()
    string = X_train.select_dtypes("str").columns.tolist()
    
    #making my preprocessor and model 
    preprocessor = ColumnTransformer([("Standard Scalar", StandardScaler(), number),
                                    ("OneHotEncoder", OneHotEncoder(handle_unknown="ignore"), string)])
    model = Pipeline([
    ("pre", preprocessor),
    ("clf", RandomForestClassifier(
        n_estimators=104, class_weight="balanced", min_samples_split = 2, max_depth=29,)),
    ]).fit(X_train, y_train)
    return model

def predict(model, X_test):
    X_test['has_previous_cancellations'] = (X_test.previous_cancellations > 0).astype(str)
    X_test['was_on_waiting_list'] = (X_test.days_in_waiting_list > 0).astype(str)
    X_test['has_special_request'] = (X_test.total_of_special_requests >0).astype(str)
     
    predictions = model.predict(X_test)
    return predictions 









