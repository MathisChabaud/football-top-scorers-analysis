from src.pipeline.predict import predict_next_match


PLAYER_ID = 3423 # replace with the actual player ID you want to predict for
MODEL_NAME = "logistic_regression"  # or "random_forest", "xgboost"


def main():
    predict_next_match(player_id=PLAYER_ID, model_name=MODEL_NAME)


if __name__ == "__main__":
    main()
