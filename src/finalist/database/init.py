"""Database initialization and data loading."""

import sqlite3
import json
import pandas as pd
from pathlib import Path
from finalist.config import config


def init_database():
    """Initialize SQLite database with schema and load data."""

    db_path = config.DATABASE_PATH
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create transactions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            txId TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            merchant TEXT NOT NULL,
            method TEXT NOT NULL,
            geo TEXT NOT NULL,
            currency TEXT NOT NULL,
            amount REAL NOT NULL,
            sellRate REAL NOT NULL,
            finalStatus TEXT NOT NULL,
            margin REAL NOT NULL,
            cascadeLength INTEGER NOT NULL,
            step1_mid TEXT,
            step1_buyRate REAL,
            step1_approved INTEGER,
            step2_mid TEXT,
            step2_buyRate REAL,
            step2_approved INTEGER,
            step3_mid TEXT,
            step3_buyRate REAL,
            step3_approved INTEGER
        )
    """)

    # Create MIDs configuration table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS mids_config (
            id TEXT PRIMARY KEY,
            buyRate REAL NOT NULL,
            baseConvRate REAL NOT NULL,
            max_limit INTEGER NOT NULL,
            geoStrength TEXT NOT NULL
        )
    """)

    # Create merchant rates table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS merchant_rates (
            merchant_id TEXT PRIMARY KEY,
            sellRate REAL NOT NULL
        )
    """)

    conn.commit()

    # Load data
    print("Loading transactions...")
    transactions_df = pd.read_csv(config.TRANSACTIONS_CSV)

    # Convert boolean columns
    bool_cols = ['step1_approved', 'step2_approved', 'step3_approved']
    for col in bool_cols:
        if col in transactions_df.columns:
            transactions_df[col] = transactions_df[col].map({True: 1, False: 0, 'true': 1, 'false': 0})

    transactions_df.to_sql('transactions', conn, if_exists='replace', index=False)
    print(f"Loaded {len(transactions_df)} transactions")

    # Load MIDs config
    print("Loading MIDs configuration...")
    with open(config.MIDS_CONFIG_JSON, 'r') as f:
        mids_data = json.load(f)

    mids_df = pd.DataFrame(mids_data)
    mids_df.to_sql('mids_config', conn, if_exists='replace', index=False)
    print(f"Loaded {len(mids_df)} MIDs")

    # Load merchant rates
    print("Loading merchant rates...")
    with open(config.MERCHANT_RATES_JSON, 'r') as f:
        merchant_rates = json.load(f)

    merchant_rates_df = pd.DataFrame([
        {'merchant_id': k, 'sellRate': float(v)}
        for k, v in merchant_rates.items()
    ])
    merchant_rates_df.to_sql('merchant_rates', conn, if_exists='replace', index=False)
    print(f"Loaded {len(merchant_rates_df)} merchant rates")

    # Create indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_merchant ON transactions(merchant)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_geo ON transactions(geo)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_method ON transactions(method)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON transactions(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_finalStatus ON transactions(finalStatus)")

    conn.commit()
    conn.close()

    print(f"Database initialized successfully at {db_path}")


def get_connection():
    """Get database connection."""
    return sqlite3.connect(config.DATABASE_PATH)


if __name__ == "__main__":
    init_database()
