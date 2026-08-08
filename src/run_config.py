import os
import numpy as np

import warnings
import numpy as np
import torch

# Suppress specific NumPy warnings
#warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy.core")
# Or more specifically:
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide")

# problem with tf.keras on WSL ubuntu, have to choose gpu
# TODO: not used in all files? currently im setting this env in multiple files
#os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
LOG_DIR  = os.path.join(BASE_DIR, "logs")
RES_DIR  = os.path.join(BASE_DIR, "res")

TETRIS_COMMAND = os.path.join(SRC_DIR, "cpp", "tetris")
FIFO_STATES = "fifo_states"
FIFO_CONTROLS = "fifo_controls"


LOGGING = False

EPSILON_DECAY = 0.995
EPSILON = 1.0
DISCOUNT = 0.95
EPSILON_COUNTER_EPOCH = 50
MIN_EPSILON = 0.001

LEARNING_RATE = 1e-5
MIN_LEARNING_RATE = 5e-6
WARMUP_STEPS  = 700      # for LR scheduling
MAX_STEPS     = 3000     # for lr scheduling
BATCH_SIZE    =  128
COUNTER       = 40000     #when to perform batch training, in running really large
EPOCHS        = 3   # how often to iterate over samples
NUM_BATCHES   = 50  # when counter is reached, how many random batches are chosen from memory

# training cadence - unused when only running a trained model, but q_agent
# reads them unconditionally, so they have to be defined here too.
TRAIN_EVERY         = 4
UPDATES_PER_TRAIN   = 1
MIN_MEMORY_TO_TRAIN = 5000
TARGET_UPDATE_EVERY = 1000
LOG_EVERY_N_UPDATES = 200

# checkpointing / resume. RESUME is off here: running a trained model goes
# through LOAD_MODEL + LOAD_EPSILON below, which forces the configured epsilon.
CHECKPOINT_EVERY = 20000
BUFFER_EVERY     = 0
RESUME           = False
RESUME_BUFFER    = False
RESUME_EPSILON   = None


ACTIONS = list(range(-20, 24))   # represents left and rotate, left, nothing, right, right and rotate;

PLOT_COUNTER = 50      # after 100 epochs save the plot
MOVING_AVG_WINDOW_SIZE = 50        # for plots, what is moving avg?


COUNTER_TETRIS_EXPERT = 2
NUMBER_OF_PIECES      = 7       # how many pieces, default is 7 different (I, O, L, J, ...)
                                # must be the same as  AMOUNT_OF_PIECES in `tetris.hpp``

# how long to wait in receive_from_pipe.
COMMUNICATION_TIME_OUT = 45.0


# from main file:
# throttle between comm steps with c++. Was 0.2s - unnecessary, since both sides talk over
# BLOCKING pipe reads (see communication.py/communication.cpp), so nothing needs artificial
# pacing to stay in sync. At ~40 steps/episode, 0.2s/step was ~8s of pure idle time per episode.
SLEEPTIME = 0.0
# sleeptime between multiple epochs
INTER_ROUND_SLEEP_TIME = 0.0
ITERATIONS = 100000   # temp
POSSIBLE_NUMBER_STEPS = 4

LOAD_MODEL = True          # load model?
LOAD_EPSILON = 0.001         # what initial epsilon to use when loading

RENDER = True               # draw the ncurses board while playing. Set to False during
                             # training runs - rendering every tick is the main throughput
                             # bottleneck, disabling it lets far more games run per hour.


# files ideosyncratic to the neural network
# currently this is a CNN, maybe architecture is changed in the future
FC_HIDDEN_UNIT_SIZE = 150
BOARD_HEIGHT = 28
BOARD_WIDTH  = 10
SIMPLE_CNN = True       # want to use the simple cnn => True
                        # more sophisticated with pooling etc => False


#q agent stuff
# ---------------------------------
ONLY_TRAINING = False           # only training, no pretraining with expert
IMITATION_COLLECTOR = False

USE_LR_SCHEDULER =True

# memory objs
# max length for the memory objects
MEMORY_MAXLEN        = 75000
MEMORY_EXPERT_MAXLEN = 6000
# biases for sampling from memory
USE_REWARD_BIAS  = True    # favor best reward-samples in memory
USE_RECENCY_BIAS = False    # favor recently collected samplses (partially unifromly)
REWARD_TEMPERATURE = 0.5    # if 0 - uniform, if 1 strong bias

# pretraining / imitation learning at the start of learning to nudge model in right direction
IMITATION_LEARNING_LR         = 0.002       # learning rate only used in pretraining
IMITATIO_LEARNING_BATCHES     = 130     # currently not used
IMITATION_LEARNING_BATCH_SIZE = 64
IMITATION_LEARNING_EPOCHS = 5

# NOTE: in modelname remove .pt form model.pt - is automatically inserted.
MODEL_NAME = "../models/trained_7_pieces_80-avg"  # where are models saved? (for e.g. checkpointing )
MEMORY_PATH = "../res/precollected-memory/memory.pkl"   # where to collect mem

# placeholder for the pretraining. currently not used, as it would require real examles.
PLACEHOLDER_GAME_BOARD = np.array([
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 2., 2., 2., 2., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    [0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0.],
    [0., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 0., 1., 0.],
    [0., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 0., 1., 0.],
    [1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 1., 1., 1.]
])
