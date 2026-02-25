import pandas as pd
import numpy as np
import pymysql


# --- MySQL connector for reading data
conn = pymysql.connect(
    host='localhost',
    user='root',
    password='1234',
    database='machine_learning'
)

quary = "select * from covid"

df = pd.read_sql(quary,conn)

print(df)
conn.close()

# print(df.isnull().sum())

from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()
df['gender']=lb.fit_transform(df['gender'])
df['cough']=lb.fit_transform(df['cough'])
df['city']=lb.fit_transform(df['city'])
df['has_covid']=lb.fit_transform(df['has_covid'])


from sklearn.model_selection import train_test_split
x=df.drop(columns=['has_covid'])
y=df['has_covid']


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.linear_model import LogisticRegression

ls = LogisticRegression()

ls.fit(x_train , y_train)

import joblib
joblib.dump(ls , 'ls_model.pkl')