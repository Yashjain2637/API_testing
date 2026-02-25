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

quary = "select * from insurance"

df = pd.read_sql(quary,conn)

print(df)
conn.close()

# print(df.isnull().sum())



x=df.drop(columns=['charges'])
y=df['charges']

from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()
x['sex']=lb.fit_transform(x['sex'])
x['smoker']=lb.fit_transform(x['smoker'])
x['region']=lb.fit_transform(x['region'])


from sklearn.model_selection import train_test_split
x_train ,x_test , y_train , y_test = train_test_split(x,y,test_size=0.2,random_state=42)


from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(x_train,y_train)

import joblib
joblib.dump(lr , 'lr_model.pkl')