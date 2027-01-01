import numpy as np

# Feature Engineering Module
def engineer_features(customer_data):

    customer_data = customer_data.copy()

    # Define monthly financial features
    bill_columns = [f"BILL_AMT{i}" for i in range(1, 7)]
    payment_columns = [f"PAY_AMT{i}" for i in range(1, 7)]

    repayment_columns = [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]

    # Calculate average bill amount
    customer_data["AVG_BILL_AMT"] = (
        customer_data[bill_columns].mean(axis=1)
    )

    # Calculate average payment amount
    customer_data["AVG_PAY_AMT"] = (
        customer_data[payment_columns].mean(axis=1)
    )
    # Calculate credit utilization
    customer_data["CREDIT_UTILIZATION"] = (
    customer_data["AVG_BILL_AMT"] /
    customer_data["LIMIT_BAL"].replace(0, np.nan)
    )


    # Calculate number of delayed months
    customer_data["DELAY_COUNT"] = (
        customer_data[repayment_columns] > 0
    ).sum(axis=1)

    return customer_data