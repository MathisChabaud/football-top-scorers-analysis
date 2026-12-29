from src.pipeline.predict import predict_next_match


PLAYER_ID = 3423 # replace with the actual player ID you want to predict for
MODEL_NAME = "logistic_regression"  # or "random_forest", "xgboost"
STARTING = True  # from the announced lineup of the next match; False for a substitute who comes on


def main():
    predict_next_match(player_id=PLAYER_ID, model_name=MODEL_NAME, starting=STARTING)


if __name__ == "__main__":
    main()
