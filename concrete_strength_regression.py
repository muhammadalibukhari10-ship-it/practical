import csv
import json
import math
import random
import sys
from pathlib import Path


FEATURES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_agg",
    "fine_agg",
]
TARGET = "strength_mpa"
AGE_DAYS = "28"
TEST_FRACTION = 0.2
RANDOM_SEED = 42


def solve_least_squares(features, targets):
    row_count = len(features)
    column_count = len(features[0])
    if row_count < column_count:
        raise ValueError("Not enough training rows to fit the regression model")

    matrix = [list(row) for row in features]
    values = list(targets)

    for column in range(column_count):
        norm = math.sqrt(
            sum(matrix[row][column] ** 2 for row in range(column, row_count))
        )
        if norm == 0:
            raise ValueError("A model feature has no independent variation")

        alpha = -math.copysign(norm, matrix[column][column])
        reflector = [
            matrix[row][column] for row in range(column, row_count)
        ]
        reflector[0] -= alpha
        reflector_norm = sum(value * value for value in reflector)

        for target_column in range(column, column_count):
            projection = 2 * sum(
                reflector[offset] * matrix[column + offset][target_column]
                for offset in range(len(reflector))
            ) / reflector_norm
            for offset, value in enumerate(reflector):
                matrix[column + offset][target_column] -= projection * value

        projection = 2 * sum(
            reflector[offset] * values[column + offset]
            for offset in range(len(reflector))
        ) / reflector_norm
        for offset, value in enumerate(reflector):
            values[column + offset] -= projection * value

        for row in range(column + 1, row_count):
            matrix[row][column] = 0.0

    coefficients = [0.0] * column_count
    for row in range(column_count - 1, -1, -1):
        remainder = values[row] - sum(
            matrix[row][column] * coefficients[column]
            for column in range(row + 1, column_count)
        )
        coefficients[row] = remainder / matrix[row][row]
    return coefficients


def fit_model(rows):
    means = [
        sum(row[index] for row in rows) / len(rows)
        for index in range(len(FEATURES))
    ]
    scales = [
        math.sqrt(
            sum((row[index] - means[index]) ** 2 for row in rows) / len(rows)
        )
        for index in range(len(FEATURES))
    ]
    scales = [scale if scale else 1.0 for scale in scales]
    design = [
        [1.0]
        + [
            (row[index] - means[index]) / scales[index]
            for index in range(len(FEATURES))
        ]
        for row in rows
    ]
    standardized = solve_least_squares(design, [row[-1] for row in rows])
    coefficients = [
        standardized[index + 1] / scales[index]
        for index in range(len(FEATURES))
    ]
    intercept = standardized[0] - sum(
        coefficients[index] * means[index] for index in range(len(FEATURES))
    )
    return intercept, coefficients


def predict(row, intercept, coefficients):
    return intercept + sum(
        value * coefficient for value, coefficient in zip(row, coefficients)
    )


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("concrete.csv")
    output_path = Path("concrete_strength_regression_model.json")
    required = set(FEATURES + [TARGET, "age_days"])

    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} is missing required model columns")

        rows = []
        for row in reader:
            if row["age_days"].strip() != AGE_DAYS:
                continue
            values = [float(row[name]) for name in FEATURES + [TARGET]]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("A 28-day model row contains a non-finite value")
            rows.append(values)

    if len(rows) < len(FEATURES) + 2:
        raise ValueError("Not enough complete 28-day rows to train and test")

    shuffled = list(rows)
    random.Random(RANDOM_SEED).shuffle(shuffled)
    test_count = math.ceil(len(shuffled) * TEST_FRACTION)
    test_rows = shuffled[:test_count]
    train_rows = shuffled[test_count:]

    test_intercept, test_coefficients = fit_model(train_rows)
    actual = [row[-1] for row in test_rows]
    predicted = [
        predict(row[:-1], test_intercept, test_coefficients)
        for row in test_rows
    ]
    errors = [prediction - observed for prediction, observed in zip(predicted, actual)]
    mean_actual = sum(actual) / len(actual)
    total_sum_squares = sum((value - mean_actual) ** 2 for value in actual)
    metrics = {
        "test_rows": len(test_rows),
        "mae_mpa": sum(abs(error) for error in errors) / len(errors),
        "rmse_mpa": math.sqrt(sum(error * error for error in errors) / len(errors)),
        "r2": 1
        - sum(error * error for error in errors) / total_sum_squares,
    }

    intercept, coefficients = fit_model(rows)
    model = {
        "target": "28-day concrete strength (MPa)",
        "age_days": 28,
        "features": FEATURES,
        "intercept": intercept,
        "coefficients": dict(zip(FEATURES, coefficients)),
        "holdout_test": {
            "method": "80/20 random split",
            "random_seed": RANDOM_SEED,
            "train_rows": len(train_rows),
            **metrics,
        },
        "training_rows_full_fit": len(rows),
    }
    output_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")

    print(f"Rows: {len(rows)}  (train={len(train_rows)}, test={len(test_rows)})")
    print("Equation (strength in MPa):")
    print(f"  strength = {intercept:.6f}")
    for name, coefficient in zip(FEATURES, coefficients):
        print(f"    {coefficient:+.6f} * {name}")
    print("Held-out test metrics:")
    print(f"  MAE:  {metrics['mae_mpa']:.3f} MPa")
    print(f"  RMSE: {metrics['rmse_mpa']:.3f} MPa")
    print(f"  R²:   {metrics['r2']:.4f}")
    print(f"Saved full-data coefficients to {output_path}")


if __name__ == "__main__":
    main()
