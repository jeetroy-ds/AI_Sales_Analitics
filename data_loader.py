import pandas as pd

#load dataset
def load_dataset(file_path):
    df=pd.read_csv(file_path,encoding="latin1") # new encoding as csv file contains special charater 
    return df

if __name__=="__main__":       #it ensures that the full code runs inside this
    df=load_dataset("data/sales.csv")
    print(df.head())
    print("Shape : ",df.shape)
    print("column_names : " , df.columns)
    print("data types : ",df.dtypes)

    #EDA
    df["Order Date"]=pd.to_datetime(df["Order Date"])
    print(df.dtypes)
    print("Missing Value : " , df.isnull().sum())
    print("Dataset info : ", df.info())
    print("Statistical Summary : ", df.describe())
    print("Duplicated : " , df.duplicated().sum())

    #Data Cleaning
    print("Remove Duplicated :",df.drop_duplicates(inplace=True))

    #Sales
    print("Total Sales :" ,df["Sales"].sum())
    print("Avg Sales :" ,df["Sales"].mean())
    print("Max Sales :" ,df["Sales"].max())
    print("Min Sales :" ,df["Sales"].min())

    #Profit
    total_profit=df["Profit"].sum()
    print("Total profit :", total_profit)
    print("Avg Profit :",df["Profit"].mean())
    print("Max Profit :",df["Profit"].max())
    print("Min Profit :",df["Profit"].min())

    #Groupby
    sale_by_category=df.groupby("Category")["Sales"].sum()
    print("Sales by Category :",sale_by_category)

    #Total Profit by Category
    pro_by_cat=df.groupby("Category")["Profit"].sum()
    print("Total Profit by Category :" ,pro_by_cat)
    





    







                   

                   