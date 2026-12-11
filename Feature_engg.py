import pandas as pd 
import joblib 
from sklearn.preprocessing import StandardScaler , LabelEncoder , OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


df = pd.read_csv("data/StudentPerformanceFactors.csv")
# print(df.head())

# print(df.columns)

# Missing values
# print(df.isnull().sum())

# Teacher_Quality(str) , Parental_Education_Level(str) , Distance_from_Home(str)    

# Fill the missing values 
df["Distance_from_Home"] = df["Distance_from_Home"].fillna(df["Distance_from_Home"].mode()[0])
df["Parental_Education_Level"] = df["Parental_Education_Level"].fillna(df["Parental_Education_Level"].mode()[0])
df["Teacher_Quality"] = df["Teacher_Quality"].fillna(df["Teacher_Quality"].mode()[0])

# Divide the dataset into the dependent and independent features
X = df.drop(columns = ["Exam_Score"])
y = df["Exam_Score"]

# Train - Test split 
X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=
0.25 , random_state=42 )

# Convert the categorical values to numerical values 
labelenc = LabelEncoder()

cat_cols = X_train.select_dtypes(include="str").columns
encoders = {}

for col in cat_cols:
    le = LabelEncoder()

    X_train[col] = le.fit_transform(X_train[col])

    mapping = {category: i for i, category in enumerate(le.classes_)}

    X_test[col] = X_test[col].map(mapping).fillna(-1).astype(int)

    encoders[col] = le

# Standardization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save encoders
joblib.dump(encoders , "models/label_encoders.pkl")

# Save scaler
joblib.dump(scaler , "models/scaler.pkl")

joblib.dump(X.columns.tolist() , "models/feature_columns.pkl")

joblib.dump(X_train , "models/X_train.pkl")
joblib.dump(y_train , "models/y_train.pkl")
joblib.dump(X_test , "models/X_test.pkl")
joblib.dump(y_test , "models/y_test.pkl")

print("Models saved successfully.💕")