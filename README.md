# **Anomaly Detection System for Transaction Monitoring**

### **[Open the live demo](https://anomaly-detection-fintech.netlify.app)**

[![The dashboard, showing live transactions, alerts to review and a form for sending your own transaction](docs/dashboard.png)](https://anomaly-detection-fintech.netlify.app)

Watch simulated transactions being scored as they arrive, review the alerts, or try to get a suspicious transaction past the system. No login is needed and all the data is synthetic. The free server sleeps when nobody is using it, so the first visit can take a minute or two to load.

This project implements an **anomaly detection system** designed to identify unusual or potentially fraudulent transactions in a dataset of user activity. The system uses machine learning models, including **Isolation Forest** and **DBSCAN**, to detect anomalies in transaction data. It runs as a live web service with a public dashboard.


## **Project Overview**

The anomaly detection system is designed to analyze user transaction data and flag transactions that exhibit **unusual behavior**. This is achieved through a series of steps:

1. **Data Parsing**: The raw transaction data is parsed and cleaned, extracting key features like timestamps, transaction amounts, locations, and devices.
2. **Feature Engineering**: Various features are engineered based on transaction behavior, such as the number of transactions per user, the average transaction amount, and time-based features (e.g., is it a weekend?).
3. **Modeling**: The **Isolation Forest** and **DBSCAN** models are trained on the engineered features to detect anomalies. The Isolation Forest model is the primary model used for predicting anomalies in deployment, with DBSCAN serving for additional insight into the data.
4. **Explainability**: The **SHAP** method is used to generate human-readable explanations for the flagged anomalies, providing transparency into the model’s decisions.
5. **Deployment**: A FastAPI service parses and scores transactions in real time, and a web dashboard shows the results. See [Real-Time System](#real-time-system).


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

`app/` is the live service: transactions arrive in a database as raw log lines and are parsed and scored within a fraction of a second. `frontend/` is a public dashboard where anyone can watch the traffic, review alerts and try to get a transaction past the detectors.

```
simulator ─┐
           ├─> raw_logs ──> worker: parse → features → score ──> transactions ──> FastAPI ──> dashboard
POST /logs ┘   (pending)        (background thread)            (score + reason)
```

| File | Responsibility |
| --- | --- |
| `app/simulator.py` | Writes messy log lines in the seven source formats, including labelled, planted anomalies |
| `app/database.py` | Tables: `raw_logs` (inbox and processing status) and `transactions` (parsed and scored) |
| `app/worker.py` | Picks up pending logs, oldest first, and deletes the oldest live data |
| `app/features.py` | Computes features from a transaction and that user's *earlier* transactions only |
| `app/scoring.py` | Isolation Forest, detection rules and SHAP-based explanations |
| `app/bootstrap.py`, `app/retraining.py` | Load the CSV as user history; train and retrain the model |
| `app/api.py`, `app/reports.py` | HTTP endpoints and the shared dashboard snapshot |
| `common/` | The log parser and currency conversion, shared by the live service and the original analysis |
| `datasets/` | The historical transaction logs |
| `batch/` | The original offline analysis: scripts, saved model and notebook |
| `frontend/` | Static dashboard: plain HTML, CSS and JavaScript with no build step |

### **Run it**

With Docker, which includes PostgreSQL:

```
docker compose up --build
```

Or without Docker, using a local SQLite file (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m uvicorn app.api:app
```

The dashboard is at http://127.0.0.1:8000 and the interactive API documentation at http://127.0.0.1:8000/docs. The first start takes longer because it trains the model. Run the tests with `.venv\Scripts\python -m pytest`.

| Endpoint | Purpose |
| --- | --- |
| `GET /feed` | Everything the dashboard shows, in one request |
| `POST /logs` | Submit a raw log line; returns immediately with an id |
| `GET /logs/{id}` | See its status and the resulting transaction |
| `GET /logs?status=rejected` | Inspect lines that could not be parsed |
| `GET /transactions?is_anomaly=true` | Flagged transactions with explanations; also filters by `user_id` |
| `PUT /transactions/{id}/review` | Mark a transaction as `fraud` or `legitimate` |
| `POST /model/retrain` | Retrain in the background, at most once a minute |
| `GET /stats` | Throughput, latency, planted anomalies caught and false alarms |
| `POST /simulator/start?logs_per_second=5`, `POST /simulator/stop` | Control simulated traffic |
| `GET /health` | Worker state and backlog |

### **Deploy it**

Netlify only hosts static files, so the dashboard and the Python backend are deployed separately.

1. **Backend:** on [Render](https://render.com), create a Blueprint from this repository and `render.yaml` sets everything up on the free plan. That plan sleeps when idle and takes a minute or two to wake. Any other host that runs containers also works with the `Dockerfile`: set `ALLOW_SIMULATOR_CONTROL=false` so that visitors cannot stop the traffic for everyone, and use `/health` as the health check. `PORT` is respected if the host sets it.
2. **Database (optional):** set `DATABASE_URL` to a PostgreSQL URL. Without one, the container uses SQLite and starts afresh whenever it is replaced or wakes from sleep.
3. **Dashboard:** import this repository in Netlify and add an environment variable `API_URL` with the backend's public `https://` address. `netlify.toml` covers the rest. Redeploy after changing `API_URL`.

Run exactly one backend instance. The worker and simulator live inside it, and scoring relies on each user's transactions being processed in order.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | SQLite file in `data/` | Where everything is stored |
| `SIMULATOR_RATE` | `2` | Simulated logs per second |
| `SIMULATOR_AUTOSTART` | `true` | Start simulated traffic with the server |
| `ALLOW_SIMULATOR_CONTROL` | `true` | Whether the start and stop endpoints work |
| `LIVE_LOGS_KEPT` | `20000` | Older live logs are deleted, so storage stays bounded |
| `MAX_PENDING_LOGS` | `1000` | Submissions are refused while this many are waiting |
| `MODEL_PATH`, `HISTORY_CSV` | | Locations of the saved model and the historical data |

To start from scratch, run `docker compose down -v`, or delete the `data/` folder if you are not using Docker.

### **How a transaction gets flagged**

* **Rules** flag amounts at least 4 standard deviations above, and at least double, the user's average, and any fifth transaction within an hour.
* **The model** flags unusual combinations, such as a new location together with a new device.

Both are needed. An Isolation Forest cannot extrapolate beyond its training range, so on its own it missed over 90% of planted amount spikes.

Reviews feed back in two ways. A verdict changes that user's baseline immediately: after "false alarm", the same place and device are no longer new. Retraining then leaves out confirmed fraud and includes false alarms.

### **Limitations**

* There is no login. Anyone with the link can submit logs, review alerts and retrain the model, which suits a demo with synthetic data and nothing else. The dashboard never shows one visitor's text to another, but the `/logs` and `/transactions` endpoints do.
* Exchange rates are fixed, and amounts without a currency symbol are assumed to be pounds.
* There are no database migrations. After changing the tables, start from scratch.
* The historical data is synthetic and the anomalies are planted, so detection rates here do not predict real-world performance.


## **Reproducing the Original Analysis**

The findings above come from the offline analysis in `batch/`, which is separate from the live service. To run it on the historical data:

```
python -m batch.main datasets/synthetic_dirty_transaction_logs.csv --output output.csv
```
