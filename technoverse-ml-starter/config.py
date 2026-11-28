# ===== THE ONLY FILE YOU NEED TO EDIT FOR A NEW DATASET =====

RAW_DATA = "data/raw/data.csv"   # put the competition CSV here
TARGET = "churn"                 # name of the column you want to predict
TASK = "classification"          # "classification" or "regression"
DROP_COLS = ["customer_id"]      # ID / name columns to drop (E2)
LOG_TARGET = False               # regression only: True for skewed targets like prices (E5)
SEED = 42                        # CC5: never change this
