import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

df_train = pd.read_csv('/Users/aarnasharma/Downloads/atlantis_citizens_final.csv')
df_test = pd.read_csv('/Users/aarnasharma/Downloads/iitg-ai-recruitment-2025-beyond-the-box/test_atlantis_hidden.csv')

occupation_codes = {
    'Warrior':0,
    'Merchant':1,
    'Fisher':2,
    'Miner':3,
    'Scribe':4
}

df_train['Occupation'] = df_train['Occupation'].map(occupation_codes)

obj_cols = ['Diet_Type', 'District_Name', 'Vehicle_Owned', 'Work_District']
for col in obj_cols:
    le = LabelEncoder()
    df_train[col] = le.fit_transform(df_train[col].astype(str))
    df_test[col] = le.transform(df_test[col].astype(str))

median_wealth = df_train['Wealth_Index'].median()
df_train['Wealth_Index'] = df_train['Wealth_Index'].fillna(median_wealth)
df_test['Wealth_Index'] = df_test['Wealth_Index'].fillna(median_wealth)

median_house_size = df_train['House_Size_sq_ft'].median()
df_train['House_Size_sq_ft'] = df_train['House_Size_sq_ft'].fillna(median_house_size)
df_test['House_Size_sq_ft'] = df_test['House_Size_sq_ft'].fillna(median_house_size)

median_life = df_train['Life_Expectancy'].median()
df_train['Life_Expectancy'] = df_train['Life_Expectancy'].fillna(median_life)
df_test['Life_Expectancy'] = df_test['Life_Expectancy'].fillna(median_life)

df_train['Wealth_per_sq_ft'] = df_train['Wealth_Index']/(df_train['House_Size_sq_ft']+1)
df_test['Wealth_per_sq_ft'] = df_test['Wealth_Index']/(df_test['House_Size_sq_ft']+1)

df_train['Is_Local'] = (df_train['District_Name'] == df_train['Work_District']).astype(int)
df_test['Is_Local'] = (df_test['District_Name'] == df_test['Work_District']).astype(int)

df_train['Life_per_sq_ft'] = df_train['Life_Expectancy']/(df_train['House_Size_sq_ft']+1)
df_test['Life_per_sq_ft'] = df_test['Life_Expectancy']/(df_test['House_Size_sq_ft']+1)

district_health_map = df_train.groupby('District_Name')['Life_Expectancy'].median().to_dict()

df_train['District_Health'] = df_train['District_Name'].map(district_health_map)
df_test['District_Health'] = df_test['District_Name'].map(district_health_map)

work_dist_counts = df_train['Work_District'].value_counts().to_dict()

df_train['Work_District_Popularity'] = df_train['Work_District'].map(work_dist_counts)
df_test['Work_District_Popularity'] = df_test['Work_District'].map(work_dist_counts)

df_train['Wealth_and_Health'] = df_train['Wealth_Index'] / (df_train['District_Health'] + 1)
df_test['Wealth_and_Health'] = df_test['Wealth_Index'] / (df_test['District_Health'] + 1)

X_train = df_train.drop(['Citizen_ID', 'Occupation', 'Bio_Hash'], axis=1)
y_train =  df_train['Occupation']

X_test = df_test.drop(['Citizen_ID', 'Bio_Hash'], axis=1)

model = RandomForestClassifier(
    n_estimators = 200,
    max_depth = 15,
    min_samples_leaf = 5,
    random_state = 42,
    n_jobs = -1
)

model.fit(X_train, y_train)

model_predictions = model.predict(X_test)

submission = pd.DataFrame({
    'Citizen_ID':df_test['Citizen_ID'],
    'Occupation':model_predictions
})

submission.to_csv('answer_file.csv', index=False)