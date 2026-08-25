import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("REAL-WORLD RETAIL SALES DATA PROJECT")
print("=" * 60)

# ============================================================
# 1. CREATE REALISTIC RETAIL DATASET
# ============================================================

np.random.seed(42)

n = 500

products = [
    "Laptop", "Smartphone", "Headphones", "Keyboard",
    "Mouse", "Monitor", "Tablet", "Smartwatch",
    "Printer", "Camera"
]

categories = {
    "Laptop": "Electronics",
    "Smartphone": "Electronics",
    "Headphones": "Accessories",
    "Keyboard": "Accessories",
    "Mouse": "Accessories",
    "Monitor": "Electronics",
    "Tablet": "Electronics",
    "Smartwatch": "Wearables",
    "Printer": "Electronics",
    "Camera": "Electronics"
}

prices = {
    "Laptop": 65000,
    "Smartphone": 35000,
    "Headphones": 3000,
    "Keyboard": 1800,
    "Mouse": 900,
    "Monitor": 15000,
    "Tablet": 22000,
    "Smartwatch": 8000,
    "Printer": 12000,
    "Camera": 45000
}

product = np.random.choice(products, n)
category = [categories[p] for p in product]

quantity = np.random.randint(1, 8, n)
unit_price = np.array([prices[p] for p in product])

# Add realistic price variation
unit_price = unit_price * np.random.uniform(0.90, 1.10, n)
unit_price = unit_price.round(2)

discount = np.random.randint(0, 21, n)

customer_type = np.random.choice(
    ["Regular", "New", "Premium"],
    n,
    p=[0.50, 0.30, 0.20]
)

payment_method = np.random.choice(
    ["UPI", "Credit Card", "Debit Card", "Cash"],
    n,
    p=[0.40, 0.25, 0.20, 0.15]
)

dates = pd.date_range(
    start="2025-01-01",
    end="2025-12-31",
    periods=n
)

revenue = quantity * unit_price * (1 - discount / 100)

df = pd.DataFrame({
    "Date": dates,
    "Product": product,
    "Category": category,
    "Quantity_Sold": quantity,
    "Unit_Price": unit_price,
    "Discount": discount,
    "Customer_Type": customer_type,
    "Payment_Method": payment_method,
    "Revenue": revenue.round(2)
})

# ============================================================
# 2. SAVE RAW DATASET
# ============================================================

df.to_csv("retail_sales_dataset.csv", index=False)

print("\nDataset created successfully!")
print("Total records:", len(df))

# ============================================================
# 3. DISPLAY DATASET
# ============================================================

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

print("\n===== DATASET INFORMATION =====")
print(df.info())

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# ============================================================
# 4. DATA QUALITY CHECK
# ============================================================

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

# ============================================================
# 5. BASIC BUSINESS METRICS
# ============================================================

total_revenue = df["Revenue"].sum()
average_revenue = df["Revenue"].mean()
total_quantity = df["Quantity_Sold"].sum()
average_discount = df["Discount"].mean()

print("\n===== BUSINESS METRICS =====")
print(f"Total Revenue: ₹{total_revenue:,.2f}")
print(f"Average Revenue per Transaction: ₹{average_revenue:,.2f}")
print(f"Total Quantity Sold: {total_quantity}")
print(f"Average Discount: {average_discount:.2f}%")

# ============================================================
# 6. CATEGORY ANALYSIS
# ============================================================

category_sales = (
    df.groupby("Category")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\n===== CATEGORY-WISE SALES =====")
print(category_sales)

# ============================================================
# 7. PRODUCT ANALYSIS
# ============================================================

product_sales = (
    df.groupby("Product")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\n===== TOP PRODUCTS =====")
print(product_sales.head(5))

# ============================================================
# 8. PAYMENT METHOD ANALYSIS
# ============================================================

payment_sales = (
    df.groupby("Payment_Method")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\n===== PAYMENT METHOD ANALYSIS =====")
print(payment_sales)

# ============================================================
# 9. CUSTOMER TYPE ANALYSIS
# ============================================================

customer_sales = (
    df.groupby("Customer_Type")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\n===== CUSTOMER TYPE ANALYSIS =====")
print(customer_sales)

# ============================================================
# 10. MONTHLY SALES
# ============================================================

df["Month"] = df["Date"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\n===== MONTHLY SALES =====")
print(monthly_sales)

# ============================================================
# 11. CORRELATION ANALYSIS
# ============================================================

numeric_columns = [
    "Quantity_Sold",
    "Unit_Price",
    "Discount",
    "Revenue"
]

correlation = df[numeric_columns].corr()

print("\n===== CORRELATION MATRIX =====")
print(correlation.round(2))

revenue_correlation = (
    correlation["Revenue"]
    .drop("Revenue")
    .sort_values(ascending=False)
)

print("\n===== FACTORS ASSOCIATED WITH REVENUE =====")
print(revenue_correlation.round(2))

# ============================================================
# 12. VISUALIZATION 1 - MONTHLY SALES
# ============================================================

plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Retail Sales")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_sales.png")
plt.close()

print("\nCreated: monthly_sales.png")

# ============================================================
# 13. VISUALIZATION 2 - CATEGORY SALES
# ============================================================

plt.figure(figsize=(8, 6))
category_sales.plot(kind="bar")
plt.title("Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Revenue")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("category_sales.png")
plt.close()

print("Created: category_sales.png")

# ============================================================
# 14. VISUALIZATION 3 - TOP PRODUCTS
# ============================================================

plt.figure(figsize=(10, 6))
product_sales.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 Products by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("top_products.png")
plt.close()

print("Created: top_products.png")

# ============================================================
# 15. VISUALIZATION 4 - REVENUE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))
plt.hist(df["Revenue"], bins=25, edgecolor="black")
plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("sales_distribution.png")
plt.close()

print("Created: sales_distribution.png")

# ============================================================
# 16. VISUALIZATION 5 - CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Retail Sales Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

print("Created: correlation_heatmap.png")

# ============================================================
# 17. MACHINE LEARNING - REVENUE PREDICTION
# ============================================================

features = [
    "Quantity_Sold",
    "Unit_Price",
    "Discount"
]

X = df[features]
y = df["Revenue"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ============================================================
# 18. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== MACHINE LEARNING MODEL =====")
print("Model: Random Forest Regressor")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\n===== MODEL EVALUATION =====")
print(f"MAE: ₹{mae:,.2f}")
print(f"RMSE: ₹{rmse:,.2f}")
print(f"R² Score: {r2:.4f}")

# ============================================================
# 19. ACTUAL VS PREDICTED VISUALIZATION
# ============================================================

plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Revenue")
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

print("Created: actual_vs_predicted.png")

# ============================================================
# 20. FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(feature_importance)

plt.figure(figsize=(8, 6))
plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)
plt.title("Feature Importance for Revenue Prediction")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("Created: feature_importance.png")

# ============================================================
# 21. KEY FINDINGS
# ============================================================

best_category = category_sales.idxmax()
best_product = product_sales.idxmax()
best_payment = payment_sales.idxmax()
best_customer = customer_sales.idxmax()
best_month = monthly_sales.idxmax()

print("\n===== KEY FINDINGS =====")

print(
    f"1. Total revenue generated: ₹{total_revenue:,.2f}"
)

print(
    f"2. Highest revenue category: {best_category}"
)

print(
    f"3. Highest revenue product: {best_product}"
)

print(
    f"4. Most used/highest revenue payment method: {best_payment}"
)

print(
    f"5. Highest revenue customer type: {best_customer}"
)

print(
    f"6. Highest revenue month: {best_month}"
)

print(
    f"7. Strongest numerical factor associated with revenue: "
    f"{revenue_correlation.index[0]}"
)

print(
    f"8. Random Forest R² Score: {r2:.4f}"
)

# ============================================================
# 22. PROJECT SUMMARY
# ============================================================

print("\n===== PROJECT SUMMARY =====")
print("Dataset size:", df.shape)
print(f"Total Revenue: ₹{total_revenue:,.2f}")
print(f"Average Transaction Revenue: ₹{average_revenue:,.2f}")
print(f"Best Category: {best_category}")
print(f"Best Product: {best_product}")
print(f"Best Month: {best_month}")
print(f"Prediction Model R² Score: {r2:.4f}")

print("\n===== PROJECT COMPLETED =====")

print("Dataset                : retail_sales_dataset.csv")
print("Visualization 1        : monthly_sales.png")
print("Visualization 2        : category_sales.png")
print("Visualization 3        : top_products.png")
print("Visualization 4        : sales_distribution.png")
print("Visualization 5        : correlation_heatmap.png")
print("Visualization 6        : actual_vs_predicted.png")
print("Visualization 7        : feature_importance.png")
print("Model                  : Random Forest Regressor")

print("\n" + "=" * 60)
print("REAL-WORLD RETAIL SALES PROJECT COMPLETED")
print("=" * 60)