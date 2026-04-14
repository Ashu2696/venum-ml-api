import logging

model = None

def load_model():
    global model
    if model is None:
        logging.info("Loading model...")

        from venum_1 import compare_venum_products

        model = compare_venum_products

        logging.info("Model loaded successfully")

    return model