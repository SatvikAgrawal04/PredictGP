import pandas as pd

events = pd.read_parquet(r"data\processed\training\events_2025_2025.parquet")
results = pd.read_parquet(r"data\processed\training\results_2025_2025.parquet")
race_context = pd.read_parquet(r"data\processed\training\race_context_2025_2025.parquet")



# print(events.columns.to_list())
print(results.columns.to_list())
# print(race_context.columns.to_list())

print(results.head())

# Save to CSV and open in Excel/VS Code
results.to_csv("results_preview.csv", index=False)