# Install Prophet if not available:
# pip install prophet pandas matplotlib

import pandas as pd
import numpy as np
from prophet import Prophet
import os

# -----------------------
# 1. Load or Simulate Dataset
# -----------------------
file_path = "your_dataset.csv"  # Change to your CSV file path

if os.path.exists(file_path):
    print(f"📂 Loading dataset from {file_path}")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])
else:
    print("⚠ No CSV found. Generating simulated dataset...")
    np.random.seed(42)

    dates = pd.date_range(start="2023-01-01", periods=52, freq="W")
    products = ["A100", "B200"]
    data = []

    for product in products:
        base_demand = 100 if product == "A100" else 200
        unit_price = 15 if product == "A100" else 25
        inventory = 500 if product == "A100" else 800
        lead_time = 2 if product == "A100" else 3
        carrying_cost_rate = 0.20 if product == "A100" else 0.18

        for date in dates:
            units_sold = base_demand + np.random.randint(-15, 15)
            inflation_rate = 6.5 + np.sin((date.month / 12) * np.pi)
            data.append([date, product, units_sold, unit_price, inventory, lead_time, inflation_rate, carrying_cost_rate])

    df = pd.DataFrame(data, columns=[
        "Date", "Product", "Units_Sold", "Unit_Price", "Inventory_On_Hand",
        "Lead_Time_Weeks", "Inflation_Rate", "Carrying_Cost_Per_Unit"
    ])

# -----------------------
# 2. Forecast for each product
# -----------------------
output = []

for product in df["Product"].unique():
    prod_df = df[df["Product"] == product].copy()
    
    # Prepare for Prophet
    prophet_df = prod_df.rename(columns={"Date": "ds", "Units_Sold": "y"})
    m = Prophet()
    m.add_regressor("Inflation_Rate")
    m.fit(prophet_df[["ds", "y", "Inflation_Rate"]])
    
    # Future dataframe
    future = m.make_future_dataframe(periods=8, freq="W")
    future["Inflation_Rate"] = np.tile(prod_df["Inflation_Rate"].values, int(len(future)/len(prod_df["Inflation_Rate"])) + 1)[:len(future)]
    
    forecast = m.predict(future)
    
    # Merge forecast with original data
    merged = future.copy()
    merged["Forecast_Units"] = forecast["yhat"]
    merged["Product"] = product
    merged["Unit_Price"] = prod_df["Unit_Price"].iloc[0]
    merged["Inventory_On_Hand"] = prod_df["Inventory_On_Hand"].iloc[0]
    merged["Lead_Time_Weeks"] = prod_df["Lead_Time_Weeks"].iloc[0]
    merged["Carrying_Cost_Per_Unit"] = prod_df["Carrying_Cost_Per_Unit"].iloc[0]
    merged["Inflation_Rate"] = future["Inflation_Rate"]
    
    # Safety Stock & Reorder Point
    demand_std = prod_df["Units_Sold"].tail(4).std()
    avg_demand = prod_df["Units_Sold"].tail(4).mean()
    Z = 1.65  # 95% service level
    
    merged["Safety_Stock"] = Z * demand_std
    merged["Reorder_Point"] = avg_demand * merged["Lead_Time_Weeks"] + merged["Safety_Stock"]
    
    # Financials
    merged["Revenue"] = merged["Forecast_Units"] * merged["Unit_Price"]
    merged["Weekly_Carrying_Cost"] = merged["Inventory_On_Hand"] * merged["Unit_Price"] * merged["Carrying_Cost_Per_Unit"] / 52
    
    output.append(merged)

final_df = pd.concat(output)
final_df.rename(columns={"ds": "Date"}, inplace=True)

# -----------------------
# 3. Save Tableau-ready CSV
# -----------------------
output_path = r"C:\Users\mouleeshwar karthi\.vscode\tabealu"
forecast_df.to_csv(output_path, index=False)
print(f"✅ Model run complete! File saved for Tableau at: {output_path}")

