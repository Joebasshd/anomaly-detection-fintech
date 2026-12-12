# **Anomaly Detection System for Transaction Monitoring**

This project implements an **anomaly detection system** designed to identify unusual or potentially fraudulent transactions in a dataset of user activity. The system uses machine learning models, including **Isolation Forest** and **DBSCAN**, to detect anomalies in transaction data. The project also includes a simple CLI deployment.


## **Project Overview**

The anomaly detection system is designed to analyze user transaction data and flag transactions that exhibit **unusual behavior**. This is achieved through a series of steps:

1. **Data Parsing**: The raw transaction data is parsed and cleaned, extracting key features like timestamps, transaction amounts, locations, and devices.
2. **Feature Engineering**: Various features are engineered based on transaction behavior, such as the number of transactions per user, the average transaction amount, and time-based features (e.g., is it a weekend?).
3. **Modeling**: The **Isolation Forest** and **DBSCAN** models are trained on the engineered features to detect anomalies. The Isolation Forest model is the primary model used for predicting anomalies in deployment, with DBSCAN serving for additional insight into the data.
4. **Explainability**: The **SHAP** method is used to generate human-readable explanations for the flagged anomalies, providing transparency into the model’s decisions.
5. **Deployment**: The model is deployed using CLI.


### **Parsing Logic Explanation**

The parsing logic is designed to process and clean raw transaction logs, converting them into structured data suitable for feature engineering and model training. Here’s a detailed breakdown of the key steps involved in the parsing process:

1. **Raw Log Parsing**:

   * The system is capable of handling **two different log formats**:

     * **Strict format**: The first format is a `::`-delimited log format (e.g., `timestamp::user::txn_type::amount::location::device`), which is parsed by splitting the log line into its components.
     * **Fallback format**: The second format is a more flexible one, where the log could have different delimiters or structures. In this case, we attempt to extract relevant fields (timestamp, user, transaction type, amount, location, device) using **regular expressions**.

2. **Feature Extraction**:

   * **Timestamp**: The timestamp is extracted and converted into a standard ISO format using a list of predefined date formats. This step ensures that the timestamps are consistent across the dataset.
   * **User ID**: The user identifier is extracted by matching patterns like `usr:userXXXX` or `userXXXX` where `XXXX` is the user number.
   * **Transaction Type**: The system identifies the transaction type (e.g., withdrawal, deposit, purchase, etc.) by searching for specific keywords using regular expressions.
   * **Transaction Amount**: The amount of the transaction is extracted by matching numeric patterns with floating point values.
   * **Location**: Locations are extracted using a regular expression that identifies and captures location names. A list of stopwords (like "at", "in", etc.) is also handled to improve accuracy.
   * **Device**: The device used for the transaction is extracted from the part of the string that comes after the location. A special function `extract_device_after_location` helps to parse the device information. It also handles cases where the device information might be preceded by certain keywords like `device=`, `dev:`, etc.

3. **Handling Missing Data**:

   * If any of the fields (location or device) cannot be parsed, they are explicitly set to the string `"None"`, rather than the Python `None` object. This helps avoid any confusion during downstream processes and keeps the data consistent, especially when dealing with missing or malformed entries.

4. **General Fallback Parsing**:

   * If the strict parsing format doesn't work or the log line is malformed, the function falls back to using the general pattern-matching approach. This allows the system to handle **various irregular log formats** while still extracting key fields.

5. **Final Output**:

   * After parsing, the function returns a dictionary containing the structured fields (`timestamp`, `user_id`, `txn_type`, `txn_amount`, `location`, `device`), which are then added to a DataFrame for further processing.

6. **Cleaning and Imputing Missing Data**:

   * The parser also filters out empty logs and rows titled **malformed logs** based on certain predefined markers (e.g., `MALFORMED_LOG`, `""`, `"`, etc.). Any logs that are incomplete or not matching the expected format are skipped, ensuring that the dataset only contains valid entries for further analysis.

The parser’s design makes it robust to handle a variety of transaction log formats, correctly extract the necessary features, and clean up any missing or malformed entries before they are used for machine learning and analysis.


## **Modeling Approach**

The system uses two machine learning models for anomaly detection:

### **1. Isolation Forest**

* **Isolation Forest** is used to detect anomalies based on the assumption that anomalies are fewer and different from the rest of the data. This model is trained on the features extracted from the transaction data and assigns each transaction a score indicating its likelihood of being anomalous.
* **Hyperparameter Tuning**: The model’s hyperparameters (number of estimators, max samples, contamination) were tuned using a grid search approach to optimize for precision and ensure accurate anomaly detection.

### **2. DBSCAN**

* **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) is used for clustering the data. Transactions that are outliers, according to the density criterion, are flagged as anomalies.
* **Limitations**: DBSCAN was less effective for this task and flagged a kot of transactions. As a result, DBSCAN was used for **insights** and **outlier exploration** rather than as the primary model for deployment.

### **Intersection of Predictions**

* The **Intersection of Anomalies** is derived by selecting transactions flagged as anomalous by both **Isolation Forest** and **DBSCAN**. This set of transactions is considered the most suspicious and likely requires further investigation.

### **Model Explainability**

* **SHAP (SHapley Additive exPlanations)** was used to explain the model’s decisions. SHAP values provide an interpretable explanation of the model’s predictions by attributing each feature’s contribution to the anomaly score.
* **Natural Language Explanations**: The SHAP values are converted into human-readable explanations, such as "This transaction was flagged as anomalous because: the transaction occurred in Glasgow, which decreased the anomaly score."


## **Findings**

### **User Behavior**

* A small subset of users (user1001, user1015, user1088) account for a significant portion of anomalies. These users exhibit **repetitive and unusual transaction behavior**, suggesting that they may be involved in **fraudulent activities** or system errors.
* **Debit transactions** were flagged most frequently, especially **withdrawals and transfers**, indicating that **financial transactions** are the most likely to trigger anomalies.

### **Location and Device**

* Transactions from certain locations (e.g., Glasgow, Cardiff) and devices (e.g., Huawei P30, Samsung Galaxy S10) are more likely to be flagged as anomalous, especially if **location or device data is missing**.
* The model detects **geo-device mismatches**, where both location and device change simultaneously, as a strong indicator of anomalies.

### **Time-Based Features**

* Anomalies are more likely to occur on **weekends** (with a higher occurrence of flagged transactions) and shortly after the **previous transaction** (e.g., within 24 hours).
* **Time gaps** and **transaction frequency** are important features, with anomalies occurring more frequently shortly after previous transactions.

### **Feature Importance**

* **Location** and **device one-hot encoded features** are the most influential in detecting anomalies, followed by **transaction type**.
* **Geo-device mismatch** (a simultaneous change in location and device) is a strong indicator of anomalies.
* **Weekend transactions** are more likely to be flagged, with anomalies primarily occurring during the weekend.


## **Business Impact**

1. **Fraud Detection**:

   * **Debit transactions**, particularly **withdrawals and transfers**, should be closely monitored, as they are more likely to be flagged as anomalies.
   * **Location and device changes** should be flagged, especially for **high-value transactions**.
   * **Weekend transactions** should receive additional scrutiny as they are more likely to be anomalies.

2. **Improving Data Quality**:

   * **Missing location or device data** leads to a higher number of flagged anomalies. Ensuring complete and accurate data collection for these fields will improve the model’s performance.

3. **Regular Model Retraining**:

   * The model’s reliance on location and device features means that it may be prone to **false positives** when deployed in new regions or with new devices. **Retraining the model regularly** and improving the feature engineering pipeline will ensure it remains adaptable to new user behavior.

4. **Operational Efficiency**:

   * The intersection of anomalies detected by both **Isolation Forest** and **DBSCAN** identifies the most suspicious transactions. This approach allows for more **efficient investigation** by focusing on the transactions that are most likely to represent fraudulent activity.



## **Real-Time System**

Alongside the batch script, `app/` runs the same idea as a live service: transactions arrive in a database as raw log lines and are parsed and scored within a fraction of a second.

```
simulator ─┐
           ├─> raw_logs ──> worker: parse → features → score ──> transactions ──> FastAPI
POST /logs ┘   (pending)        (background thread)            (score + reason)
```

| File | Responsibility |
| --- | --- |
| `app/simulator.py` | Writes messy log lines in the seven source formats, including labelled, planted anomalies |
| `app/database.py` | Tables: `raw_logs` (inbox and processing status) and `transactions` (parsed and scored) |
| `app/worker.py` | Picks up pending logs, oldest first, and processes each in its own database transaction |
| `app/features.py` | Computes features from a transaction and that user's *earlier* transactions only |
| `app/scoring.py` | Isolation Forest, detection rules and SHAP-based explanations |
| `app/bootstrap.py` | On first start, loads the CSV as user history and trains the model |
| `app/api.py` | HTTP endpoints; also starts the worker and simulator |

### **Run it**

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m uvicorn app.api:app
```

Open http://127.0.0.1:8000/docs to try every endpoint. The first start takes longer because it trains the model. Run the tests with `.venv\Scripts\python -m pytest`.

| Endpoint | Purpose |
| --- | --- |
| `POST /logs` | Submit a raw log line; returns immediately with an id |
| `GET /logs/{id}` | See its status and the resulting transaction |
| `GET /logs?status=rejected` | Inspect lines that could not be parsed |
| `GET /transactions?is_anomaly=true` | Flagged transactions with explanations; also filters by `user_id` |
| `GET /stats` | Throughput, latency, planted anomalies caught and false alarms |
| `POST /simulator/start?logs_per_second=5`, `POST /simulator/stop` | Control simulated traffic |
| `GET /health` | Worker state and backlog |

Settings are environment variables: `DATABASE_URL`, `MODEL_PATH`, `HISTORY_CSV`, `SIMULATOR_AUTOSTART` and `SIMULATOR_RATE`. To start from scratch, stop the server and delete the `data/` folder.

### **How a transaction gets flagged**

* **Rules** flag amounts at least 4 standard deviations above, and at least double, the user's average, and any fifth transaction within an hour.
* **The model** flags unusual combinations, such as a new location together with a new device.

Both are needed. An Isolation Forest cannot extrapolate beyond its training range, so on its own it missed over 90% of planted amount spikes.

### **Limitations**

* There is no authentication, so keep the server on your own machine.
* Run a single server process: scoring relies on each user's transactions being processed in order.
* The parser discards currency symbols, so €100, £100 and $100 are treated as the same amount.
* The historical data is synthetic and the anomalies are planted, so detection rates here do not predict real-world performance.


## **How to Run the Batch Script**

   ```bash
 python main.py synthetic_dirty_transaction_logs.csv --output output.csv
   ```



