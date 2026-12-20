"""Single-session, read-only context collection."""

import os

from loguru import logger

# Configure before loading tau2. Its default debug logs include entire tool responses.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
logger.disable("tau2")
