"""Configuration of the direct extraction strategy."""

MODEL_NAME = "UBC-NLP/ARBERT"  # default model, can be changed with --model_name

TRAIN_FILE = "ANERCorp_CamelLab_train.txt"
TEST_FILE = "PADI_Location_AR_328_test.txt"

MAX_LENGTH = 256
LEARNING_RATE = 5e-5
BATCH_SIZE = 16
NUM_EPOCHS = 6
WEIGHT_DECAY = 0.01
ADAM_EPSILON = 1e-8
GRADIENT_ACCUMULATION_STEPS = 2
WARMUP_RATIO = 0.1
LOGGING_STEPS = 200
SEED = 42
